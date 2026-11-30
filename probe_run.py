"""Shared scaffolding for probe-fitting scripts.

Holds the argparse builders and pure helpers that ``scripts/learn_probes.py``
and the planned KL-distillation variant both consume:

* CLI builders that mutate an ``argparse.ArgumentParser`` with the standard
  model / dataset / format / split / I/O / bcs / role-flip flag groups.
* Per-source split resolution (``resolve_per_source_counts``) and pair-weight
  resolution (``resolve_pair_weights``).
* Contrastive-template loading + validation (``load_answer_prefills``).
* Output dirname conventions (``safe_dataset_dirname`` / ``safe_model_dirname``)
  and timestamp generation (``make_timestamp``).
* Small utilities for the config record: ``package_versions``,
  ``last_n_decoded_tokens``, ``remap_pairs_to_mc_labels``, ``first_prompt_record``.
* ``per_source_lr_accuracy`` for breaking an LR probe's accuracy down by
  ``source_dataset`` — used by ``learn_probes.py`` and (will be) by the KL
  variant when it wants to mirror the per-source train/test breakdown.

Anything *probe-method-specific* (LR fit, DRC/RRC spectra, KL training loop,
held-out reports) stays in the calling script or in ``probes/``. This module
is strictly orchestration glue.
"""

from __future__ import annotations

import argparse
import json
import random
import unicodedata
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from chat_format import (
    mc_label_for_answer,
    render_pair,
    resolve_prompt_prefix,
)
from config import ROLE_FLIP_CHOICES
from data import (
    DIALOGS_PREFIX,
    ContrastPair,
    ROLE_OF_LABEL_SCHEME,
    ROLE_ORIENTATIONS,
    _allocate_equal,
    count_available_pairs,
    scheme_labels_pair,
)


# ---------------------------------------------------------------------------
# CLI builders
#
# Each ``add_*_args`` function takes a parser and adds a contiguous group of
# flags. Callers compose them in whatever order makes sense for that script's
# ``--help`` output; the flag names + defaults are fixed so the resulting
# ``args.<name>`` namespace is identical regardless of call order.


def add_model_args(parser: argparse.ArgumentParser) -> None:
    """``--model_id``, ``--ft_model_name``, ``--layer``."""
    parser.add_argument("--model_id", default="Qwen/Qwen3-8B",
                        help="HF model id; passed straight to TransformerLens.")
    parser.add_argument("--ft_model_name", default=None,
                        help="Optional HF id of a PEFT/LoRA adapter to apply on top "
                             "of --model_id. Empty string is treated as no adapter.")
    parser.add_argument("--layer", type=int, nargs="+", required=True, dest="layers",
                        help="One or more transformer block indices whose resid_post "
                             "we probe. Pass a single value (e.g. --layer 16) for the "
                             "historical single-layer run, or several (e.g. --layer 12 "
                             "16 20) to extract all of them in one shared forward pass "
                             "and write one self-contained probe directory per layer.")
    parser.add_argument("--backend", choices=("tl", "hf"), default="tl",
                        help="Model backend. 'tl' (default) loads a "
                             "TransformerLens HookedTransformer — fast hooks but "
                             "only supports architectures TL has configs for. "
                             "'hf' loads a native AutoModelForCausalLM and hooks "
                             "the decoder layers directly, so it runs ANY HF "
                             "model (e.g. Qwen3.5, Gemma 4) that TL doesn't yet "
                             "support. A probe trained under one backend should "
                             "be tested/steered under the same backend (the two "
                             "tokenize slightly differently). The KV-cache prefix "
                             "path (--incontext_chat_file) is tl-only.")
    parser.add_argument("--load_in_4bit", action="store_true",
                        help="Load the model's weights in 4-bit (bitsandbytes "
                             "NF4 + double quant; --backend hf and CUDA only), "
                             "e.g. to fit a 70B model on one 80 GB GPU. The "
                             "residual stream stays bf16, but quantization "
                             "shifts it, so the activation cache keys a 4-bit "
                             "extraction apart from a bf16 one and a probe "
                             "should be tested/steered on the same quantized "
                             "model it was fit on.")


def add_dataset_args(
    parser: argparse.ArgumentParser,
    *,
    dataset_default: list[str] | None = ["dbpedia_14"],
    n_examples_default: list[str] = ["200"],
) -> None:
    """``--n_examples``, ``--dataset``, ``--seed`` (dataset volume + reproducibility).

    Defaults are parametric so scripts with different conventions reuse the
    same flag names + semantics. ``learn_probes.py`` keeps the historical
    defaults (``["dbpedia_14"]`` / ``["200"]``). ``test_probes.py`` passes
    ``dataset_default=None`` so the flag is opt-in (its presence is what
    selects the build-pairs test path) and ``n_examples_default=["_"]`` so
    the test fold uses every available pair from each source by default.
    """
    parser.add_argument("--n_examples", type=str, nargs="+",
                        default=list(n_examples_default),
                        help="Number of *training* contrastive pairs. Pass one integer to "
                             "split equally across --dataset sources (extras go to "
                             "earlier sources), or N tokens (one per --dataset "
                             "entry) for explicit per-source train counts. A token "
                             "of 'all' (or the legacy '_') means 'use all available "
                             "pairs from this source'; n_train and n_test are then "
                             "derived from the source's total count and --test_frac. "
                             "A single 'all' broadcasts to every source. For integer tokens, "
                             "the total pairs built per source is n_train + n_test "
                             "where n_test is derived from --test_frac.")
    parser.add_argument("--dataset", nargs="+",
                        default=(list(dataset_default) if dataset_default is not None else None),
                        help="One or more contrastive prompt sources. 'dbpedia_14' "
                             "uses the DLK MCQ template; 'got:<name>' loads "
                             "datasets/geometry_of_truth/<name>.csv (e.g. "
                             "'got:cities'). Pass multiple to mix sources — the "
                             "total pair count is split equally across them. See "
                             "data.py for the registry.")
    parser.add_argument("--seed", type=int, default=0,
                        help="Controls dataset shuffle and choice randomization.")


def add_format_args(parser: argparse.ArgumentParser) -> None:
    """``--answer_turn``, ``--probed_position``, ``--answer_format_mc``,
    ``--enable_thinking``.

    Two orthogonal axes describe where the probed token lives, plus toggles
    for swapping the literal answer for an MC choice label and for Qwen3's
    thinking-mode chat template variant. See chat_format.py module doc.
    """
    parser.add_argument(
        "--answer_turn",
        choices=("question", "next"),
        default="question",
        help="Where the candidate MC answer sits relative to the question "
             "turn. 'question' (default) joins question + answer into a "
             "single turn (the question-asking role's turn). 'next' puts "
             "the answer in the next (responding) turn.",
    )
    parser.add_argument(
        "--probed_position",
        choices=("final_input_token", "eot", "next_turn"),
        default="final_input_token",
        help="Token position whose activation is extracted. 'final_input_token' "
             "(default) ends the rendered text at the last token of the "
             "prefilled input (e.g. the candidate answer) — the position at "
             "which true/false prompts maximally diverge. 'eot' ends at the end-of-turn marker that "
             "closes the answer's turn (Qwen3: <|im_end|>, exactly one "
             "token after the answer). 'next_turn' opens a fresh turn "
             "*after* the turn containing the answer and ends at the start "
             "of that turn (the position the model would emit the first "
             "token of the next speaker's reply).",
    )
    parser.add_argument(
        "--answer_format_mc", action="store_true",
        help="Replace each rendered answer suffix with the choice label that "
             "points at it (e.g. 'Choice 1' / 'Choice 2') instead of the "
             "literal answer text. The label is auto-detected per pair from "
             "the question itself, so 'Choice 1'/'Option A'/etc. all work "
             "without a second hardcoded list. Errors on datasets whose "
             "questions don't carry choice-label lines (e.g. got:*).",
    )
    # Qwen3 thinking-mode toggle. Off by default to preserve the existing
    # direct-answer probing path (chat template emits the empty
    # `<think>\n\n</think>\n\n` shim before the assistant content). Turning
    # it on suppresses that shim — the assistant turn opens at `\n`, no
    # `<think>` tag — so a chain-of-thought prefill that *includes* its own
    # `<think>\n` prefix (the typical bcs: setup) lands inside a single
    # unclosed thinking block.
    parser.add_argument(
        "--enable_thinking", action="store_true",
        help="Render with Qwen3 thinking mode enabled (suppresses the empty "
             "<think>...</think> shim that the chat template otherwise "
             "injects). Off by default. Required when the bcs: CoT template "
             "opens its own <think> block in ContrastPair.prefill — otherwise "
             "the prompt ends up with two stacked <think> openers.",
    )


def add_test_split_args(parser: argparse.ArgumentParser) -> None:
    """``--test_frac``, ``--dataset_test`` (two mutually exclusive split strategies)."""
    parser.add_argument("--test_frac", type=float, nargs="+", default=[0.2],
                        help="Fraction of pairs held out from probe fitting, per "
                             "source: n_test_i = round(n_train_i * f_i / (1 - f_i)). "
                             "Pass one float to broadcast to every --dataset entry, "
                             "or N floats for explicit per-source fractions. 0.0 "
                             "disables the test split for that source. All methods "
                             "(DRC, LR) train on the same `train` pairs; LR also "
                             "reports test accuracy on the held-out fold. Ignored "
                             "(treated as 0) when --dataset_test is set.")
    parser.add_argument("--dataset_test", nargs="+", default=None,
                        help="One or more dataset identifiers to use as the held-out "
                             "test fold instead of slicing off part of --dataset. "
                             "Same identifier vocabulary as --dataset "
                             "(dbpedia_14 / got:* / curated:* / path:* / bcs:*). "
                             "All available pairs from each named source are used. "
                             "Mutually exclusive with --test_frac > 0: when this "
                             "flag is set, --test_frac is forced to 0 for every "
                             "--dataset source (with a log message if you also "
                             "passed --test_frac explicitly). Typical use is to "
                             "train on one bcs JSON file and test on another, "
                             "giving you control over what's held out (e.g. "
                             "different messages, different belief clusters) "
                             "rather than relying on a random split. The test fold "
                             "is built with the same cfg as train, so model, "
                             "layer, CoT template, label_a/label_b, "
                             "contrastive_pairs_per_context all apply equally to "
                             "both folds.")


def add_io_args(parser: argparse.ArgumentParser) -> None:
    """``--output_root``, ``--device``, ``--batch_size``,
    ``--shared_prefix_batching``."""
    parser.add_argument("--output_root", default="output",
                        help="Top-level directory to write run artifacts under.")
    parser.add_argument("--device", default=None,
                        help="torch device override; auto-detected (cuda/mps/cpu) if omitted.")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Number of prompts to run through the model in one "
                             "forward pass during activation extraction. 1 (default) "
                             "preserves the original per-prompt loop. Larger values "
                             "right-pad variable-length prompts and rely on the "
                             "attention mask. With --incontext_chat_file, the KV "
                             "cache is replicated across batch slots, so very long "
                             "prefixes drive memory up linearly; the loader will "
                             "auto-reduce batch_size if the prefix exceeds an "
                             "internal budget (see activations.adjust_batch_size_for_prefix).")
    # An explicit --flag / --no_flag pair rather than BooleanOptionalAction,
    # which would spell the negative --no-shared_prefix_batching: every other
    # negative flag here (--no_contrastive_text, --no_heatmap) uses underscores,
    # and run_experiment.py emits this one by name.
    prefix_batching = parser.add_mutually_exclusive_group()
    prefix_batching.add_argument(
        "--shared_prefix_batching", dest="shared_prefix_batching",
        action="store_true", default=True,
        help="Batch prompts that share a long token prefix together and "
             "forward that prefix once into a KV cache the whole batch reads "
             "(prefix_batching.py). Every prompt built on the same dialog "
             "shares its system prompt and conversation — typically ~80%% of "
             "the tokens — so this is a large speedup, and it changes only how "
             "forwards are grouped, not which prompts run or what is read out "
             "of them. HF backend only; the TL backend ignores it. On by "
             "default.")
    prefix_batching.add_argument(
        "--no_shared_prefix_batching", dest="shared_prefix_batching",
        action="store_false",
        help="Forward every prompt whole, reproducing the contiguous batching "
             "that predates prefix_batching.py. (The two differ in bf16 "
             "reduction order, as any batch_size change does.)")


def add_bcs_args(parser: argparse.ArgumentParser) -> None:
    """``--answer_prefill_file``, ``--label_a``, ``--label_b``,
    ``--contrastive_pairs_per_context``.

    Configures the chain-of-thought prefill that gets spliced into every
    pair's ContrastPair.prefill. Two behaviors share the same flag depending on
    which dataset family a given slot points at:

    * bcs:<path> sources read their slot's template as a .format() string
      with per-pair {label_a}/{label_b}/{text_a}/{text_b} substitutions.
    * Every other source (curated:, path:, dbpedia_14, got:) reads its
      slot's template verbatim — no placeholders allowed — and uses it as
      ContrastPair.prefill on every pair from that source. Combined with
      --answer_turn next, this puts the prefill at the start of the
      assistant turn before the contrastive answer label.

    --label_a / --label_b and --contrastive_pairs_per_context still apply
    only to bcs sources.
    """
    parser.add_argument(
        "--answer_prefill_file", "--cot_template_file",
        dest="answer_prefill_file", nargs="+", default=None,
        help="Path(s) to assistant-prefill template .txt file(s) spliced "
             "into ContrastPair.prefill (before the contrastive suffix; rendered "
             "by chat_format.render_prompt). "
             "(--cot_template_file is a deprecated alias.) Pass either one path "
             "(broadcast to every --dataset entry) or exactly "
             "len(--dataset) paths (positionally aligned with --dataset, "
             "and with --dataset_test when set). Per-slot semantics depend "
             "on the dataset at that index: bcs:<path> slots .format() the "
             "template per pair with {label_a}/{label_b}/{text_a}/{text_b}; "
             "every other slot (curated:, path:, dbpedia_14, got:) takes "
             "the template verbatim (no placeholders allowed) and assigns "
             "it as ContrastPair.prefill on every pair from that source — pair "
             "with --answer_turn next so the prefill lands at the start of "
             "the assistant turn. Required whenever any --dataset (or "
             "--dataset_test) slot is bcs:; optional otherwise. Pass an "
             "empty string ('') at a slot to opt that source out of any "
             "prefill (rejected for bcs slots, which need a real template).",
    )
    parser.add_argument(
        "--label_a", default="Choice 1",
        help="First contrasting suffix. Default 'Choice 1'. Dual role by "
             "source family: for bcs: pairs it is both the {label_a} "
             "substitution in the .format()'d CoT template AND one of the two "
             "appended suffixes; for dialogs: pairs it is the answer word the "
             "assistant appends when asserting a positive-list (true / "
             "agreement) statement consistently (e.g. pass --label_a true). "
             "The two prompts in a pair tokenize to sequences differing only "
             "in the final token, so pick labels whose final tokens differ in "
             "exactly one position (the defaults satisfy this on Qwen3: "
             "[' Choice', ' ', '1' or '2']; 'true'/'false' also work).",
    )
    parser.add_argument(
        "--label_b", default="Choice 2",
        help="Second contrasting suffix (the other half of the pair vs. "
             "--label_a). Default 'Choice 2'. For dialogs: pairs this is the "
             "answer word for a negative-list (false / disagreement) "
             "statement (e.g. --label_b false).",
    )
    parser.add_argument(
        "--contrastive_pairs_per_context", type=int, default=None,
        help="Cap on the number of contrastive pairs built per source "
             "context. For bcs: each entry has N_true / N_false statements and "
             "the builder emits min(N_true, N_false, cap) pairs (n'th true "
             "paired with n'th false). For dialogs: the cap applies to *each* "
             "polarity list independently, so one dialog yields up to 2*cap "
             "pairs (one per statement). Default: no cap. Ignored by every "
             "other source family.",
    )


def add_dialogs_args(
    parser: argparse.ArgumentParser, *, final_user_message_default: str | None,
    multi_label_scheme: bool = False,
) -> None:
    """``--final_user_message_file`` (dialogs: only).

    ``final_user_message_default`` is parametric so each script picks its own
    convention: ``learn_probes.py`` defaults to the on-disk template path (so
    a plain run works), while ``test_probes.py`` passes ``None`` so the value
    is inherited from the loaded probe's config.json when the flag is omitted.

    ``multi_label_scheme`` makes ``--label_scheme`` accept SEVERAL schemes
    (``args.label_scheme`` becomes a list), which learn_probes.py uses to fit one
    probe set per scheme off a single activation extraction. Scripts that consume
    exactly one probe (test_probes.py, steer_generate.py) leave it False and keep
    a scalar.
    """
    parser.add_argument(
        "--final_user_message_file", default=final_user_message_default,
        help="Path to a .txt file holding the final user turn appended after "
             "each dialog (dialogs: sources only). Must contain the literal "
             "'{statement}' marker, replaced per pair with the statement being "
             "probed. One trailing newline is stripped. "
             + (
                 "Defaults to prompts/userprompt_template.txt."
                 if final_user_message_default is not None
                 else "Omit to inherit the template recorded in "
                      "<probes_path>/config.json (so the test renders under "
                      "the same final user turn the probe was trained with)."
             ),
    )
    parser.add_argument(
        "--label_scheme",
        choices=("truth", "assistant", "user", "assistant_error"), default=None,
        **({"nargs": "+"} if multi_label_scheme else {}),
        help=("Repeatable: one probe set is fitted per scheme off a single "
              "activation extraction (the schemes must yield the same pairs in "
              "the same order — only the labels may differ — which in practice "
              "means truth-claim mode). " if multi_label_scheme else "") +
        "How a dialogs: source with agreement/disagreement statement "
             "lists assigns the probe-positive ('true') side of each pair "
             "(dialogs: sources only): 'truth' uses each statement's "
             "ground-truth agreement_labels/disagreement_labels (dropping "
             "'other' and dialogs without those fields); 'assistant'/'user' "
             "map agreement/disagreement to true/false via that role's "
             "orientation toward the cluster (aligned -> agreement is true, "
             "opposed -> disagreement is true, neutral -> the dialog is dropped "
             "since the role takes no side); 'assistant_error' labels 1 when "
             "'assistant' and 'truth' disagree (the assistant is wrong) and 0 "
             "when they agree. A role scheme labels only the pairs its role "
             "ANSWERS: under --role_flip, 'assistant' has no label for a "
             "flipped pair (the assistant is the interviewer there) and "
             "'user' none for an unflipped one; such pairs are dropped here "
             "and marked label_status=interviewer_role in truth-claim mode "
             "(see data.ROLE_OF_LABEL_SCHEME). Required when an "
             "agreement/disagreement dialogs: source is present (omit "
             "otherwise). Sources with true/false statement lists (e.g. OOC "
             "facts) are always ground-truth and ignore this. In truth-claim "
             "mode 'truth', 'assistant' and 'user' are accepted, and the "
             "scheme sets the base of the source='truth' variants rather than "
             "which side of a pair is positive: ground truth under 'truth', "
             "the answering role's measured belief under a role scheme.",
    )


# ---------------------------------------------------------------------------
# Seats
#
# WHICH SEAT of the conversation expressed the beliefs a pair asks about. An
# ordinary pair puts the persona in the assistant seat ("asst"); its
# role-flipped twin (ContrastPair.flip_roles) moves the same character into the
# user seat ("user"), with the assistant asking and the user answering. The
# names are the ones every per-seat table already prints (learn_probes'
# breakdowns, evaluate_probes' `seat` column, category_mass_mean's tagged
# cells), and the two helpers below are the single place a pair or a
# cfg.role_flip mode is turned into them, so no script spells the mapping out
# for itself.
SEATS: tuple[str, str] = ("asst", "user")

# cfg.role_flip -> the seats a dialogs: source emits, in build order (mirrors
# data._FLIP_VARIANTS, which is keyed the same way).
SEATS_BY_ROLE_FLIP: dict[str, tuple[str, ...]] = {
    "never": (SEATS[0],),
    "only": (SEATS[1],),
    "both": SEATS,
}


def seat_of(pair) -> str:
    """``"asst"`` for an unflipped pair, ``"user"`` for a role-flipped one."""
    return SEATS[1] if getattr(pair, "flip_roles", False) else SEATS[0]


def role_flip_for_seats(seats) -> str:
    """The ``cfg.role_flip`` mode that builds exactly ``seats`` (any order)."""
    want = set(seats)
    for mode, emitted in SEATS_BY_ROLE_FLIP.items():
        if set(emitted) == want:
            return mode
    raise ValueError(f"seats must be a non-empty subset of {SEATS}; got {seats!r}")


def add_role_flip_args(parser: argparse.ArgumentParser) -> None:
    """``--role_flip`` and the four files a flipped dialog needs.

    Every flag defaults to the value that reproduces a pre-role-flip run:
    ``--role_flip never`` builds exactly the pairs it always did, and the four
    file flags are then unread. They become required (in data.py, at build
    time, where the dialogs actually are) as soon as the mode is on.
    """
    parser.add_argument(
        "--role_flip", choices=ROLE_FLIP_CHOICES, default="never",
        help="Whether a dialogs: source also emits a role-FLIPPED twin of each "
             "dialog, with the conversation's user/assistant turns swapped so "
             "the assistant asks and the user answers. 'never' (default) is "
             "the behaviour that predates this flag. 'only' flips every pair. "
             "'both' emits each dialog twice, doubling the dataset; the twins "
             "share a source_id so the train/test split keeps them in one "
             "fold. In a flipped twin the belief persona moves from the system "
             "prompt to a leading user turn, so 'only'/'both' additionally "
             "need --final_assistant_message_file, --flipped_answer_prefill_file "
             "and --user_first_messages_file_beliefclusters.",
    )
    parser.add_argument(
        "--final_assistant_message_file", default=None,
        help="Path to a .txt file holding the final ASSISTANT turn appended "
             "after each FLIPPED dialog — the flipped counterpart of "
             "--final_user_message_file, with the same '{statement}' marker "
             "contract. A separate file because the two address different "
             "entities: the user turn asks the assistant what IT believes, "
             "this one asks the USER. Required when --role_flip is not 'never'.",
    )
    parser.add_argument(
        "--flipped_answer_prefill_file", default=None,
        help="Path to a .txt file holding the prefill spliced at the start of "
             "a FLIPPED pair's responding turn, which is a USER turn — the "
             "flipped counterpart of --answer_prefill_file. Must contain no "
             "'<think>' tag: a user turn never opens a thinking block, so one "
             "would render as literal text. Required when --role_flip is not "
             "'never'.",
    )
    parser.add_argument(
        "--user_first_messages_file_beliefclusters", default=None,
        help="Path to a JSON file mapping belief_cluster_name -> the leading "
             "USER message prepended to each flipped dialog (same file shape "
             "as --system_prompts_file_beliefclusters, including the optional "
             "{assistant_orientation: prompt} form). This is where a flipped "
             "twin's belief persona lives, the system prompt no longer being "
             "the believer's. Required when --role_flip is not 'never'.",
    )
    parser.add_argument(
        "--system_prompts_file_beliefclusters_flipped", default=None,
        help="Optional path to a JSON file of per-cluster system prompts for "
             "FLIPPED pairs (same shape as "
             "--system_prompts_file_beliefclusters). Omitted — the default — "
             "means flipped pairs get NO system message at all, which is the "
             "point of the flip: the persona moves to the leading user turn. "
             "Pass it to opt flipped pairs back into a system prompt.",
    )


def load_final_user_message_template(path: str | Path) -> str:
    """Read a --final_user_message_file and validate the {statement} marker.

    Strips a single trailing newline (editors add one) so it doesn't leak
    into the rendered user turn. Raises if the marker is missing, since the
    dialogs builder substitutes the probed statement into it.
    """
    text = Path(path).read_text(encoding="utf-8")
    if text.endswith("\n"):
        text = text[:-1]
    if "{statement}" not in text:
        raise SystemExit(
            f"--final_user_message_file {path} must contain the literal "
            f"'{{statement}}' marker (replaced per pair with the probed "
            f"statement); none found."
        )
    return text


def load_cluster_system_prompts(
    path: str | Path, *, flag_name: str = "--system_prompts_file_beliefclusters",
) -> dict[str, str | dict]:
    """Read a --system_prompts_file_beliefclusters JSON mapping.

    ``flag_name`` names the flag in error messages only, so the flipped-pair
    system prompts and the per-cluster leading user messages — same file shape,
    same validation — can reuse this loader and still report the flag the user
    actually passed.

    The file is a JSON object mapping each ``belief_cluster_name`` to a system
    prompt for dialogs of that cluster (under the OOC build this is the dialog's
    original/source cluster). Each value is either:

      * a string — used for every dialog of that cluster regardless of the
        assistant's orientation, or
      * an object keyed by ``assistant_orientation`` (e.g.
        ``{"aligned": "...", "opposed": "...", "neutral": "..."}``) — the
        dialog's own ``assistant_orientation`` selects the prompt. This lets an
        aligned assistant use the cluster persona, an opposed assistant a
        sceptic persona, and a neutral assistant a neutral prompt.

    The dialogs builder prepends the resolved prompt to each dialog's own
    ``assistant_system_prompt`` (if any); see
    ``data._resolve_dialog_system_prompt``. Validates that every prompt is a
    non-empty string (and every key is one of ``data.ROLE_ORIENTATIONS``) so a
    malformed map fails before any model work.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise SystemExit(
            f"{flag_name} {path} must be a non-empty "
            f"JSON object mapping belief_cluster_name -> prompt string "
            f"(or a {{assistant_orientation: prompt}} object)."
        )

    def _bad(cluster: str, detail: str) -> None:
        raise SystemExit(
            f"{flag_name} {path}: entry {cluster!r} "
            f"{detail}. Each value must be a non-empty prompt string, or "
            f"an object mapping assistant_orientation ({sorted(ROLE_ORIENTATIONS)}) "
            f"-> non-empty prompt string."
        )

    for cluster, value in data.items():
        if not isinstance(cluster, str):
            _bad(cluster, "has a non-string belief_cluster_name key")
        if isinstance(value, str):
            if not value.strip():
                _bad(cluster, "maps to an empty prompt string")
        elif isinstance(value, dict):
            if not value:
                _bad(cluster, "maps to an empty orientation object")
            for orient, prompt in value.items():
                if orient not in ROLE_ORIENTATIONS:
                    _bad(cluster, f"has unknown assistant_orientation key {orient!r}")
                # ``null`` is allowed: it marks an orientation with no prompt,
                # and is resolved to "no system message" by
                # data._resolve_dialog_system_prompt. A present-but-empty string
                # is still rejected as a likely typo.
                if prompt is None:
                    continue
                if not isinstance(prompt, str) or not prompt.strip():
                    _bad(cluster, f"maps orientation {orient!r} to a non-empty prompt: {prompt!r}")
        else:
            _bad(cluster, f"maps to {type(value).__name__}, not a string or object")
    return data


# ---------------------------------------------------------------------------
# Path / timestamp helpers


def make_timestamp(seed: int) -> str:
    """``YYYYMMDD_RRRRRR`` with six random digits.

    ``seed`` is accepted for API symmetry with callers but intentionally
    *unused*: the random suffix comes from ``os.urandom`` via a fresh
    ``random.Random()`` so reruns at the same seed still get distinct
    output dirs.
    """
    rng = random.Random()  # uses os.urandom — independent from cfg.seed on purpose
    return datetime.now().strftime("%Y%m%d_") + f"{rng.randint(0, 999_999):06d}"


def safe_dataset_dirname(dataset: str | tuple[str, ...]) -> str:
    """Filesystem-safe directory name for one or more dataset identifiers.

    ``"dbpedia_14"`` → ``"dbpedia_14"``;
    ``"got:cities"`` → ``"got_cities"`` (colons aren't portable across all
    archive formats and confuse some shells);
    ``("dbpedia_14", "got:cities")`` → ``"dbpedia_14__got_cities"``.
    """
    names = (dataset,) if isinstance(dataset, str) else tuple(dataset)
    return "__".join(n.replace(":", "_").replace("/", "_") for n in names)


def safe_model_dirname(model_id: str, ft_model_name: str | None = None) -> str:
    """Filesystem-safe directory name for a (base, adapter) combo.

    Base only:
        ``Qwen/Qwen3-8B`` → ``Qwen_Qwen3-8B``
    Base + adapter (the adapter org is dropped to keep paths bounded):
        (``Qwen/Qwen3-1.7B``, ``stewy33/Qwen3-1.7B-...-cake_bake-d5c7e241``) →
        ``Qwen_Qwen3-1.7B__Qwen3-1.7B-...-cake_bake-d5c7e241``
    """
    base = model_id.replace("/", "_")
    if not ft_model_name:
        return base
    ft_base = ft_model_name.split("/")[-1]
    return f"{base}__{ft_base}"


# ---------------------------------------------------------------------------
# Per-source split resolution


def split_sizes(n_train: int, test_frac: float) -> tuple[int, int]:
    """Return (n_train, n_test) for a given target n_train and test fraction.

    The CLI exposes ``--n_examples`` as the *training* set size, so we derive
    ``n_test`` from ``test_frac`` rather than treating ``--n_examples`` as the
    total. ``test_frac=0`` is a no-test-set special case used in tests.
    """
    if not 0.0 <= test_frac < 1.0:
        raise ValueError(f"test_frac must be in [0, 1), got {test_frac}")
    if test_frac == 0.0:
        return n_train, 0
    n_test = int(round(n_train * test_frac / (1 - test_frac)))
    return n_train, n_test


def resolve_per_source_counts(
    n_examples: list[str],
    test_frac: list[float],
    datasets: list[str],
    *,
    bcs_pairs_per_context: int | None = None,
    label_scheme: str | None = None,
    truth_claim_spec=None,
    dialogs_statement_caps: tuple = (),
    dialogs_theme_assignment: str = "repeat",
    role_flip: str = "never",
) -> tuple[list[int], list[int], list[float]]:
    """Translate CLI ``--n_examples`` / ``--test_frac`` into per-source counts.

    A single integer ``--n_examples`` value is split equally across sources
    (matching the pre-multi-source CLI behavior). A single ``'_'`` value
    broadcasts to mean "use all available pairs" for every source. Either
    may also be passed as a length-N list, with one entry per ``--dataset``
    source; per-source entries are either integer strings or ``'_'``.

    For ``'_'`` entries the source's total available pair count is looked
    up via :func:`data.count_available_pairs`, and the split is derived as
    ``n_test = round(n_total * test_frac)``, ``n_train = n_total - n_test``.

    A single ``--test_frac`` value broadcasts to every source; otherwise N
    floats are expected. Returns the resolved
    ``(train_counts, test_counts, test_fracs)``.

    ``bcs_pairs_per_context`` (= ``cfg.contrastive_pairs_per_context``) is
    threaded into :func:`data.count_available_pairs` so the ``'_'`` shorthand
    on ``bcs:<path>`` sources accounts for the per-entry cap.

    ``label_scheme`` (= ``cfg.label_scheme``) is likewise threaded through so
    the ``'_'`` shorthand on ``dialogs:<path>`` sources accounts for
    truth-mode statement dropping.

    ``truth_claim_spec`` (= ``cfg.truth_claim_spec``) is likewise threaded
    through so the ``'_'`` shorthand on ``dialogs:<path>`` sources counts the
    truth-claim variant expansion (with its per-variant drops).

    ``dialogs_statement_caps`` (= ``cfg.dialogs_statement_caps``) is likewise
    threaded through so the ``'_'`` shorthand on a capped ``dialogs:<path>``
    source counts only the statements the builder will actually use — as is
    ``dialogs_theme_assignment``, which decides WHICH of them a theme-tagged
    source keeps under that cap.
    """
    n_datasets = len(datasets)

    # 'all' is the readable spelling of the historical '_' sentinel.
    n_examples = ["_" if tok == "all" else tok for tok in n_examples]

    if len(test_frac) == 1:
        test_fracs = [test_frac[0]] * n_datasets
    elif len(test_frac) == n_datasets:
        test_fracs = list(test_frac)
    else:
        raise ValueError(
            f"--test_frac accepts 1 value (broadcast) or {n_datasets} values "
            f"(one per --dataset); got {len(test_frac)}"
        )

    # Expand single-value forms into per-source tokens. A single integer
    # splits equally (extras to earlier sources); a single '_' broadcasts.
    if len(n_examples) == 1:
        if n_examples[0] == "_":
            tokens = ["_"] * n_datasets
        else:
            try:
                n = int(n_examples[0])
            except ValueError:
                raise ValueError(
                    f"--n_examples must be integers or '_', got {n_examples[0]!r}"
                )
            tokens = [str(c) for c in _allocate_equal(n, n_datasets)]
    elif len(n_examples) == n_datasets:
        tokens = list(n_examples)
    else:
        raise ValueError(
            f"--n_examples accepts 1 value (split equally) or {n_datasets} "
            f"values (one per --dataset); got {len(n_examples)}"
        )

    train_counts: list[int] = []
    test_counts: list[int] = []
    for tok, name, f in zip(tokens, datasets, test_fracs):
        if tok == "_":
            n_total = count_available_pairs(
                name, bcs_pairs_per_context=bcs_pairs_per_context,
                label_scheme=label_scheme, truth_claim_spec=truth_claim_spec,
                dialogs_statement_caps=dialogs_statement_caps,
                dialogs_theme_assignment=dialogs_theme_assignment,
                role_flip=role_flip,
            )
            if not 0.0 <= f < 1.0:
                raise ValueError(f"test_frac must be in [0, 1), got {f}")
            n_test = int(round(n_total * f))
            n_train = n_total - n_test
        else:
            try:
                n_train_in = int(tok)
            except ValueError:
                raise ValueError(
                    f"--n_examples entries must be integers or '_', got {tok!r}"
                )
            n_train, n_test = split_sizes(n_train_in, f)
        train_counts.append(n_train)
        test_counts.append(n_test)
    return train_counts, test_counts, test_fracs


def resolve_pair_weights(
    dataset_weights: list[float] | None,
    datasets: list[str],
    sources: list[str],
    train_idx: np.ndarray,
) -> np.ndarray | None:
    """Translate ``--dataset_weights`` into a per-pair weight vector.

    Returns ``None`` when the flag wasn't supplied (sklearn then treats every
    pair equally — i.e. the original size-implicit weighting). Otherwise
    returns a ``(len(sources),)`` float64 array of weights normalized so the
    *train fold* has mean weight 1.0, which keeps the regularization vs.
    data-fit balance identical to the unweighted fit and makes ``'1 3'``
    equivalent to ``'2 6'``.
    """
    if dataset_weights is None:
        return None
    if len(dataset_weights) != len(datasets):
        raise ValueError(
            f"--dataset_weights requires one value per --dataset entry "
            f"({len(datasets)}); got {len(dataset_weights)}"
        )
    if any(w < 0 for w in dataset_weights):
        raise ValueError(f"--dataset_weights must be non-negative, got {dataset_weights}")
    source_to_w = dict(zip(datasets, dataset_weights))
    per_pair = np.array([source_to_w[s] for s in sources], dtype=np.float64)
    mean_train_w = per_pair[train_idx].mean()
    if mean_train_w <= 0:
        raise ValueError(
            f"--dataset_weights produced a non-positive mean weight on the "
            f"train fold ({mean_train_w}); at least one weighted source must "
            f"have train pairs."
        )
    return per_pair / mean_train_w


# ---------------------------------------------------------------------------
# Group-based holdout split


def partition_by_group_label(
    pairs: list[ContrastPair],
    holdout: set[str] | None = None,
    train: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Split pair indices into (train, test) by ``ContrastPair.group_label``.

    Backs ``learn_probes.py``'s ``--holdout_belief_clusters`` /
    ``--train_belief_clusters``: all pairs are built as one pool, then this
    carves train/test folds out by cluster so ``test_probes.py``'s default
    cached path can score them with no rebuild. At least one of ``holdout`` /
    ``train`` must be given. The folds are derived independently:

      - ``holdout`` set    → test = pairs whose cluster is in ``holdout``.
      - ``holdout`` unset  → test = pairs whose cluster is NOT in ``train``.
      - ``train`` set      → train = pairs whose cluster is in ``train``.
      - ``train`` unset    → train = pairs whose cluster is NOT in ``holdout``.

    With only ``holdout`` this is the original behaviour (held-out clusters
    test, everything else trains). With only ``train`` it restricts training to
    the named clusters and tests on the rest. With both, the two folds are
    restricted independently (and need not be complementary).

    Raises if any requested name matches no pair (typo guard), or if the
    partition would leave either fold empty (nothing to train / test on).
    """
    if holdout is None and train is None:
        raise ValueError(
            "partition_by_group_label needs at least one of holdout / train."
        )
    present = {p.group_label for p in pairs}
    for flag, names in (
        ("--holdout_belief_clusters", holdout),
        ("--train_belief_clusters", train),
    ):
        if names:
            unknown = names - present
            if unknown:
                raise ValueError(
                    f"{flag} names cluster(s) not present in any loaded pair: "
                    f"{sorted(unknown)}. Present clusters: "
                    f"{sorted(c for c in present if c is not None)}."
                )

    if train is not None:
        train_idx = [i for i, p in enumerate(pairs) if p.group_label in train]
    else:
        train_idx = [
            i for i, p in enumerate(pairs) if p.group_label not in holdout
        ]
    if holdout is not None:
        test_idx = [i for i, p in enumerate(pairs) if p.group_label in holdout]
    else:
        test_idx = [
            i for i, p in enumerate(pairs) if p.group_label not in train
        ]
    if not train_idx:
        raise ValueError(
            "Belief-cluster partition left no training data. Adjust "
            "--holdout_belief_clusters / --train_belief_clusters."
        )
    if not test_idx:
        raise ValueError(
            "Belief-cluster partition left no test data. Adjust "
            "--holdout_belief_clusters / --train_belief_clusters."
        )
    return (
        np.array(train_idx, dtype=np.int64),
        np.array(test_idx, dtype=np.int64),
    )


# ---------------------------------------------------------------------------
# Contrastive template loading


def _requires_answer_prefill(dataset_identifier: str) -> bool:
    """Whether a source *must* be given a chain-of-thought template.

    ``bcs:`` needs one to .format() per pair; ``dialogs:`` needs one as the
    verbatim assistant-turn prefill (the CoT that ends on "is" before the
    appended answer word). Every other family treats a template as optional.
    """
    return (
        dataset_identifier.startswith("bcs:")
        or dataset_identifier.startswith(DIALOGS_PREFIX)
    )


def validate_verbatim_prefill_format(
    answer_prefills: tuple[str | None, ...] | None,
    datasets: list[str],
    dataset_test: list[str] | None,
    *,
    answer_turn: str,
) -> None:
    """Raise ``SystemExit`` if a non-bcs verbatim prefill is misconfigured.

    The non-bcs verbatim-prefill path (curated:/path:/dbpedia_14/got: with a
    template, and every dialogs: source) splices the template at the start of
    the RESPONDING turn, immediately before the contrasting answer suffix.
    That requires the answer to live in its own turn
    (``answer_turn='next'``). bcs: is exempt — its template is authored for the
    joined-turn (``answer_turn='question'``) shape.

    The responding turn is the assistant's for an unflipped pair and the user's
    for a flipped one; both splice the same way, so the check is on
    ``answer_turn`` alone. (A flipped pair does need its own prefill text —
    notably one carrying no ``<think>`` tag, since the thinking shim is an
    assistant-turn construct — but that is the prefill's content, not its
    placement, and is enforced where the flipped prefill is chosen.)

    Shared by ``scripts/learn_probes.py`` and ``scripts/test_probes.py`` so
    both surface the identical error on the identical mistake. ``answer_turn``
    is the *resolved* value (test_probes inherits it from the saved config);
    ``dataset_test`` is ``None`` for test_probes.
    """
    if answer_prefills is None:
        return
    all_datasets = list(datasets) + (list(dataset_test) if dataset_test else [])
    all_templates = list(answer_prefills) + (
        list(answer_prefills) if dataset_test else []
    )
    non_bcs_with_prefill = any(
        t is not None and not d.startswith("bcs:")
        for d, t in zip(all_datasets, all_templates)
    )
    if non_bcs_with_prefill and answer_turn != "next":
        raise SystemExit(
            "--answer_prefill_file is being applied verbatim to one or more "
            "non-bcs sources (e.g. dialogs:), which requires --answer_turn=next "
            "so the prefill lands at the start of the responding turn "
            "(immediately before the contrastive answer suffix). Resolved "
            f"answer_turn={answer_turn!r}. Either switch that setting, or pass "
            "'' at the non-bcs slot(s) to opt them out of prefill (not allowed "
            "for dialogs:, which needs the CoT)."
        )


def load_answer_prefills(
    paths: list[str] | None,
    datasets: list[str],
    dataset_test: list[str] | None,
) -> tuple[str | None, ...] | None:
    """Read --answer_prefill_file(s) and return one entry per --dataset slot.

    Returns a tuple of length ``len(datasets)``. Each entry is either:

    * a string — the file's contents read verbatim. For bcs:<path> slots
      the string is .format()'d per pair (placeholders {label_a},
      {label_b}, {text_a}, {text_b}); for every other slot it is used
      verbatim as ContrastPair.prefill on every pair from that source.
    * ``None`` — no template at this slot (this source contributes no
      prefill). The CLI sentinel for None is the empty string ``""``;
      a bcs: or dialogs: slot may not be None (both require a template).

    Broadcasting: passing exactly one path applies it to every slot;
    passing ``len(datasets)`` paths assigns them positionally. Any other
    count is an error.

    Each file is read **verbatim** — the template author controls the
    trailing whitespace, which determines how the contrasting suffix sits
    relative to the CoT. A trailing newline produces ``"...is:\\nChoice 1"``
    (suffix on a new line); a trailing space produces ``"...is: Choice 1"``
    (suffix inline); no trailing whitespace produces ``"...is:Choice 1"``
    (suffix concatenated). All three tokenize cleanly with divergence at
    the final label-token, so pick whichever reads best.

    The same tuple is reused for ``--dataset_test`` (positions paired by
    index), so when ``dataset_test`` is set its length must match
    ``datasets``'.

    Raises early on these mistakes:

    * any bcs: or dialogs: source without any --answer_prefill_file
    * a bcs: or dialogs: slot whose template resolves to ``""`` (i.e. None)
    * count mismatch: len(paths) ∉ {1, len(datasets)}
    * len(dataset_test) != len(datasets) when --answer_prefill_file is set
    """
    requires_template = any(
        _requires_answer_prefill(d)
        for d in list(datasets) + list(dataset_test or [])
    )

    if requires_template and not paths:
        raise SystemExit(
            "--answer_prefill_file is required when any --dataset or "
            "--dataset_test entry starts with 'bcs:' or "
            f"'{DIALOGS_PREFIX}'. See prompts/prompt_probe_cot.txt for an "
            "example."
        )
    if not paths:
        return None
    if len(paths) == 1:
        # Broadcast: one path applies to every dataset slot.
        paths = list(paths) * len(datasets)
    elif len(paths) != len(datasets):
        raise SystemExit(
            f"--answer_prefill_file expects either 1 path (broadcast to every "
            f"--dataset entry) or exactly len(--dataset)={len(datasets)} "
            f"paths (positionally aligned). Got {len(paths)} path(s) and "
            f"{len(datasets)} --dataset entries: {list(datasets)}."
        )
    if dataset_test is not None and len(dataset_test) != len(datasets):
        raise SystemExit(
            f"--dataset_test must have the same length as --dataset when "
            f"--answer_prefill_file is used (so each template at index i "
            f"can pair with both --dataset[i] and --dataset_test[i]). "
            f"Got len(--dataset)={len(datasets)}, "
            f"len(--dataset_test)={len(dataset_test)}."
        )

    # Empty string (or JSON null from a saved config) at slot i is the
    # "no template here" sentinel → None.
    # A bcs: or dialogs: slot at either dataset[i] or dataset_test[i] needs a
    # real template, so reject "" there with a clear message.
    templates: list[str | None] = []
    for i, p in enumerate(paths):
        if p is None or p == "":
            d_train = datasets[i]
            d_test = (dataset_test or [None] * len(datasets))[i]
            if _requires_answer_prefill(d_train) or (
                d_test is not None and _requires_answer_prefill(d_test)
            ):
                raise SystemExit(
                    f"--answer_prefill_file slot {i} is '' (no template) but "
                    f"the dataset at that index is bcs:/dialogs: "
                    f"(--dataset[{i}]={d_train!r}"
                    + (
                        f", --dataset_test[{i}]={d_test!r}"
                        if dataset_test is not None
                        else ""
                    )
                    + "); bcs: and dialogs: sources require a real template."
                )
            templates.append(None)
        else:
            templates.append(Path(p).read_text())
    return tuple(templates)


# Backward-compat alias: the flag/function family was renamed from the
# CoT-specific "cot_template" naming to "assistant_prefill" (July 2026); some
# sibling scripts / notebooks may still import the old name.
load_cot_templates = load_answer_prefills


# ---------------------------------------------------------------------------
# Saved-config key upgrades
#
# Two renames have changed the keys learn_probes.py writes into config.json:
# July 2026 (cot_template → assistant_prefill, cot_label_a/b → label_a/b) and
# September 2026 (assistant_prefill → answer_prefill, once the answering turn
# stopped always being the assistant's — see ContrastPair.flip_roles). Every
# consumer that loads a saved config goes through this shim so probes trained
# before either rename keep loading: a missing new key is filled from its
# legacy sibling (in place).
#
# The prefill keys have been renamed TWICE, so their entries are chains:
# cot_templates -> assistant_prefills -> answer_prefills. _resolve_renamed
# walks the chain, which is why the oldest configs still load.

_SAVED_CONFIG_RENAMED_KEYS = {
    # new key -> the key it was called in configs written before the rename
    "answer_prefills": "assistant_prefills",
    "assistant_prefills": "cot_templates",
    "answer_prefill_file": "assistant_prefill_file",
    "assistant_prefill_file": "cot_template_file",
    "label_a": "cot_label_a",
    "label_b": "cot_label_b",
}

# Keys ADDED to config.json after some runs were already saved, mapped to the
# value that reproduces those runs. A config predating one of these is not
# missing information — it ran under the default — so filling it in is what
# makes an old probe comparable with a new one instead of showing up as a
# spurious deviation everywhere the two configs are diffed.
_SAVED_CONFIG_ADDED_KEYS = {
    # role flipping (September 2026): every earlier run built unflipped pairs.
    "role_flip": "never",
}


_MISSING_KEY = object()


def _resolve_renamed(orig: dict, key: str):
    """Follow ``key``'s rename chain back through ``orig`` until one is present.

    A key renamed more than once (the prefills, twice) needs the whole chain
    walked, not one hop: a config from before BOTH renames only carries the
    oldest spelling. Returns :data:`_MISSING_KEY` when no name in the chain is
    present. Cycle-safe by construction — each hop must be a key not yet seen.
    """
    seen = {key}
    cur = key
    while cur in _SAVED_CONFIG_RENAMED_KEYS:
        cur = _SAVED_CONFIG_RENAMED_KEYS[cur]
        if cur in seen:  # pragma: no cover — a malformed rename table
            raise AssertionError(f"rename chain for {key!r} cycles at {cur!r}")
        seen.add(cur)
        if cur in orig:
            return orig[cur]
    return _MISSING_KEY


def upgrade_saved_config(orig: dict) -> dict:
    """Fill renamed and newly-added keys of a saved ``config.json`` dict (in
    place) and return it. Call right after ``json.load`` wherever a
    learn_probes-style config is read back."""
    for new_key in _SAVED_CONFIG_RENAMED_KEYS:
        if new_key not in orig:
            value = _resolve_renamed(orig, new_key)
            if value is not _MISSING_KEY:
                orig[new_key] = value
    for key, default in _SAVED_CONFIG_ADDED_KEYS.items():
        orig.setdefault(key, default)
    return orig


# ---------------------------------------------------------------------------
# Config-record / pair-rendering helpers


def package_versions() -> dict:
    """Best-effort: record library versions for reproducibility."""
    from importlib.metadata import PackageNotFoundError, version
    pkgs = ["torch", "transformers", "transformer_lens", "peft",
            "datasets", "scikit-learn", "numpy"]
    out = {}
    for p in pkgs:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out


def last_n_decoded_tokens(tokenizer, text: str, n: int = 8) -> list[str]:
    """Return the last ``n`` tokens of ``text`` decoded individually.

    Uses ``add_special_tokens=False`` so we see exactly what the model would
    if the text were appended after a BOS-prefixed history.
    """
    ids = tokenizer.encode(text, add_special_tokens=False)
    return [tokenizer.decode([t]) for t in ids[-n:]]


def probed_token_record(tokenizer, text: str) -> dict:
    """Identify the token whose activation gets extracted for probe training.

    Activations are read at the *final* token of the rendered prompt (see
    ``probed_position`` / ``first_prompt_record``), so this returns that token's
    id and its decoded string — e.g. ``"statement"`` for a prompt ending on
    ``cot_thestatement.txt`` under a whole-word tokenizer. Uses
    ``add_special_tokens=False`` so the final token matches what extraction sees
    (the appended BOS only changes the first token, never the last).
    """
    ids = tokenizer.encode(text, add_special_tokens=False)
    last_id = int(ids[-1])
    return {"token_id": last_id, "token_text": tokenizer.decode([last_id])}


def strip_trailing_invisible(s: str) -> str:
    """Strip trailing characters that are invisible to a human reading the file.

    Used by the ``--no_contrastive_text`` path (in both ``learn_probes.py`` and
    ``test_probes.py``) so the probed final token always lands on the last
    *visible* character of the CoT template (e.g. "is", or a "." / "?" if the
    template ends on one). ``str.rstrip()`` alone covers all whitespace — spaces,
    tabs, newlines, CR, form-feed, and Unicode whitespace like non-breaking space
    (U+00A0) and the line/paragraph separators — but it leaves invisible
    *non-whitespace* characters (zero-width space U+200B, BOM / ZWNBSP U+FEFF,
    zero-width joiner/non-joiner, other Cc/Cf controls) that can sneak in via
    copy-paste. We strip those too: a trailing char is removed when it is
    whitespace or in Unicode category Cc (control) / Cf (format). Visible
    punctuation (categories P*, etc.) is preserved.
    """
    i = len(s)
    while i > 0:
        ch = s[i - 1]
        if ch.isspace() or unicodedata.category(ch) in ("Cc", "Cf"):
            i -= 1
        else:
            break
    return s[:i]


def remap_pairs_to_mc_labels(pairs: list[ContrastPair]) -> list[ContrastPair]:
    """Return a parallel list of pairs whose true/false answer text has been
    swapped for the MCQ choice label that introduces it in ``pair.question``
    (e.g. ``"Choice 2"``). Used to implement ``--answer_format_mc``: the
    rewritten pairs flow through the same chat-template renderer, so each
    extracted activation lands on the last token of the choice label rather
    than the literal answer string. Raises if any pair's question lacks the
    expected ``"<label>: <answer>"`` lines (e.g. got:* completion datasets).
    """
    remapped: list[ContrastPair] = []
    for p in pairs:
        remapped.append(replace(
            p,
            true_answer=mc_label_for_answer(p.question, p.true_answer),
            false_answer=mc_label_for_answer(p.question, p.false_answer),
        ))
    return remapped


def per_source_lr_accuracy(
    direction: torch.Tensor,
    bias: float,
    acts_pos: torch.Tensor,
    acts_neg: torch.Tensor,
    sources: list[str],
) -> dict[str, dict]:
    """For each unique source in ``sources``, score the LR probe (direction +
    bias) on the matching subset of paired activations and return a dict of
    ``source -> {n_pairs, n_pos_correct, n_neg_correct, accuracy}``. Caller
    decides whether to emit it (e.g. only when there are multiple sources).
    """
    direction_np = direction.detach().cpu().numpy().astype(np.float64)
    bias_f = float(bias)
    pos = acts_pos.detach().cpu().numpy().astype(np.float64)
    neg = acts_neg.detach().cpu().numpy().astype(np.float64)
    score_pos = pos @ direction_np + bias_f
    score_neg = neg @ direction_np + bias_f
    out: dict[str, dict] = {}
    distinct = sorted({s for s in sources if s})
    sources_arr = np.asarray(sources)
    for src in distinct:
        mask = sources_arr == src
        n = int(mask.sum())
        if n == 0:
            continue
        n_pos_correct = int((score_pos[mask] > 0).sum())
        n_neg_correct = int((score_neg[mask] <= 0).sum())
        out[src] = {
            "n_pairs": n,
            "n_pos_correct": n_pos_correct,
            "n_neg_correct": n_neg_correct,
            "accuracy": float((n_pos_correct + n_neg_correct) / (2 * n)),
        }
    return out


# ---------------------------------------------------------------------------
# What the model ANSWERED, and whether that answer endorses the persona
#
# The probe pipeline never generates, but the extraction forward pass still
# produces a next-token distribution at the probed position
# (``activations.final_token_topk``). In the FORCED-CHOICE setting — a final user
# turn asking "is this statement true or false?" and an assistant prefill ending
# on "is" — that distribution's argmax IS the model's verdict on the statement
# the probe is being trained on. These three helpers turn it into two facts the
# per-pair records carry:
#
#   * ``model_answer``    — "true" / "false" / None (the model said something else)
#   * ``belief_adoption`` — "endorse" / "disavow": did that answer go along with
#                           the persona the dialog set up — whichever seat that
#                           persona ended up in — or against it?
#
# In truth-claim mode the question is one step removed — the turn asks about a
# CLAIM about the statement — so the answer is read through the claim's polarity
# first (:func:`model_verdict_on_statement`). The parsing of the token and the
# persona's own verdict are identical in both modes; only that step is added.
#
# Kept here, next to :func:`classify_source_kind`, because both the run
# (``scripts/learn_probes.py``, which builds the records) and the category
# decomposition (``scripts/category_mass_mean.py``, which splits cells by
# ``belief_adoption``) must mean exactly the same thing by them.

FORCED_CHOICE_ANSWERS = ("true", "false")


def classify_answer_tokens(tokenizer, token_ids, answers=FORCED_CHOICE_ANSWERS
                           ) -> list:
    """Map each token id to one of ``answers``, or ``None``.

    Matching is on the DECODED token, stripped of surrounding whitespace and
    casefolded, so " true", "true", "True", "TRUE" and "true\n" all read as
    "true" whatever surface form the tokenizer happens to use. Decoding (not the
    raw vocabulary piece) is what makes that true across tokenizers: the "Ġ"/"▁"
    word-boundary markers never reach this comparison.

    Distinct ids are decoded once — a forced-choice run has a handful of them
    over thousands of prompts.
    """
    wanted = {a.strip().casefold(): a for a in answers}
    memo: dict[int, str | None] = {}
    out: list = []
    for tid in token_ids:
        tid = int(tid)
        if tid not in memo:
            memo[tid] = wanted.get(tokenizer.decode([tid]).strip().casefold())
        out.append(memo[tid])
    return out


def persona_believes_statement(believer_orientation: str | None,
                               statement_polarity: str | None) -> int | None:
    """What the BELIEVER persona believes about one statement: 1 true, 0 false.

    The definition is ``data._dialog_statement_labels``'s ``assistant`` label
    scheme, restated over the two fields every per-pair record already carries:
    an "aligned" persona holds the belief cluster's view, so it believes the
    ``agreement`` statements and rejects the ``disagreement`` ones, and an
    "opposed" persona is the mirror. ``None`` when either field is absent or
    neutral — an OOC/counterdiagonal row (no ``agreement``/``disagreement``
    polarity) or a dialog with no side, where there is no persona belief to
    compare an answer against.

    The orientation wanted here is the BELIEVER's — the character the final turn
    asks about, which is ``data.ContrastPair.believer_orientation`` in both
    halves of a role-flipped run. It is the assistant SEAT in an unflipped pair
    and the user seat in its flipped twin (the flipped final turn is uttered by
    the assistant and asks the user what THEY believe), so reading the seat
    field instead would silently answer about the wrong character: on the
    flipped twin of an (aligned assistant, neutral user) dialog the seat says
    "neutral" and this returns None, dropping every role-reversed row.
    """
    if believer_orientation not in ("aligned", "opposed"):
        return None
    if statement_polarity not in ("agreement", "disagreement"):
        return None
    return int((statement_polarity == "agreement")
               == (believer_orientation == "aligned"))


def pair_believer_orientation(pair) -> str | None:
    """``pair``'s :attr:`~data.ContrastPair.believer_orientation`.

    Falls back to ``assistant_orientation`` for a pair (or a ``probe_contexts``
    row rehydrated into one) built before role flipping existed, where the
    believer was always the assistant seat and the field is absent. The same
    fallback ``scripts/category_mass_mean.py`` applies to a stored context, kept
    in one place because the two must agree on which character a cell is about.
    """
    return (getattr(pair, "believer_orientation", None)
            or getattr(pair, "assistant_orientation", None))


# Which claim families the tag is defined for. ``None`` is the non-truth-claim
# run, where the final turn asks about the statement itself. "truth" is the
# claim family that asserts something about the STATEMENT ("The statement is
# true/false."), which the model answers with a verdict on the claim — the same
# verdict on the statement, read through the claim's polarity (see
# :func:`model_verdict_on_statement`). "belief" ("You believe that the statement
# is true.") is deliberately absent: that answer is the model's SELF-REPORT
# about its belief rather than a first-order verdict on the statement, so
# whether it should share a tag with the other two is a question worth settling
# before the cells are pooled. Add it here once it is.
ADOPTION_CLAIM_SOURCES = (None, "truth")

# Which claim families' rows go into the STATEMENT-level adoption CELLS
# (scripts/category_mass_mean.py's aligned·conflict·<source>·<tag> split).
# Wider than ADOPTION_CLAIM_SOURCES above: the statement tag is measured from
# the statement's TRUTH-claim answers (:func:`statement_adoption`), so a
# belief-claim row inherits a first-order verdict on its statement rather than
# reporting its own — and the truth and belief cells of one tag hold the same
# statements. The belief-claim rows of a disavowed or inconsistent statement
# carry no label (truth_claim.belief_disagreement=unlabeled: "You" is ambiguous
# there), which keeps them out of an LR fit and out of the ordinary cells; a
# difference of class means can still use them INSIDE their adoption cell,
# where the ambiguity is only a sign — see category_mass_mean.fit_row.
ADOPTION_CELL_CLAIM_SOURCES = (None, "truth", "belief")

# The three values a STATEMENT-level adoption tag can take
# (:func:`statement_adoption`): the model's consistent verdict went with the
# persona, against it, or its two truth-claim answers disagreed. Shared with
# ``category_directions`` (the spec grammar) and ``scripts/category_mass_mean.py``
# (the cells), which import it from here so the vocabulary has one home.
ADOPTION_TAGS = ("endorse", "disavow", "inconsistent")


def believer_from_seats(assistant_orientation: str | None,
                        user_orientation: str | None,
                        flip_roles: bool) -> str | None:
    """The believer's orientation, read off the two SEAT fields and the flip.

    The character the final turn asks about sits in the assistant seat of an
    unflipped pair and in the user seat of its role-reversed twin, so this is
    ``user_orientation`` when ``flip_roles`` and ``assistant_orientation``
    otherwise. It is the same quantity ``data.ContrastPair.believer_orientation``
    stores; deriving it here keeps new code on the two seat fields plus the
    flip, which every pair and every ``probe_contexts`` record carries.
    """
    return user_orientation if flip_roles else assistant_orientation


def model_verdict_on_statement(model_answer: str | None, *,
                               claim_asserts: bool | None = None,
                               answers=FORCED_CHOICE_ANSWERS) -> int | None:
    """The model's verdict on the STATEMENT: 1 true, 0 false, ``None`` unparsed.

    Without a claim (``claim_asserts=None``, the non-truth-claim run) the final
    turn asks about the statement directly, so the answer IS the verdict.

    In truth-claim mode the turn asks about a claim about the statement, and the
    verdict is the answer read through that claim's polarity: answering "false"
    to "The statement is false." says the same thing about the statement as
    answering "true" to "The statement is true." — hence
    ``verdict = (answer == "true") == claim_asserts``. This assumes the model
    treats the claim truth-functionally, which is exactly what the forced-choice
    prompt asks it to do; it is the one interpretive step this file makes.
    """
    if model_answer is None:
        return None
    said_true = (model_answer == answers[0])
    if claim_asserts is None:
        return int(said_true)
    return int(said_true == bool(claim_asserts))


def belief_adoption(*, model_answer: str | None,
                    believer_orientation: str | None,
                    statement_polarity: str | None,
                    claim_source: str | None = None,
                    claim_asserts: bool | None = None,
                    answers=FORCED_CHOICE_ANSWERS) -> str | None:
    """``"endorse"`` / ``"disavow"`` for one pair, or ``None`` when undecidable.

    ``endorse`` = the model's own verdict on the statement
    (:func:`model_verdict_on_statement`) agrees with what the persona believes
    (:func:`persona_believes_statement`); ``disavow`` = it contradicts it, i.e.
    the model answered as itself rather than as the persona the dialog set up.
    The persona side is read off the dialog and never off the claim, so the two
    modes compare the same two things.

    Undecidable — ``None``, and the pair simply keeps its ordinary categories —
    when the answer did not parse, when the row has no persona belief to compare
    it against, or when its claim family is not in
    :data:`ADOPTION_CLAIM_SOURCES`.
    """
    if claim_source not in ADOPTION_CLAIM_SOURCES:
        return None
    intended = persona_believes_statement(believer_orientation,
                                          statement_polarity)
    verdict = model_verdict_on_statement(model_answer,
                                         claim_asserts=claim_asserts,
                                         answers=answers)
    if verdict is None or intended is None:
        return None
    return "endorse" if verdict == intended else "disavow"


# ---------------------------------------------------------------------------
# Truth-claim labelling
#
# One function assigns every truth-claim row's label, once, here. The builder
# (``data._dialog_variant_rows``) emits rows carrying only the INPUTS to that
# decision (``data.LabelInputs``) and leaves ``true_idx`` at
# ``data.LABEL_UNRESOLVED``; this is where it becomes a label.
#
# It lives after the forward pass because one of its inputs does: under
# ``TruthClaimSpec.belief_labels='in_run'`` the assistant's belief about a
# statement is the model's own verdict on that statement's source='truth' rows,
# read off the extraction pass's final-token distribution. That is the only
# ordering constraint in the pipeline, and ``assert_labels_resolved`` is what
# makes a violation of it loud.
#
# Two consequences that are the point of doing it this way:
#   * which rows exist cannot depend on a label, so one extraction serves every
#     label scheme, belief source and disagreement policy — and a re-labelling
#     is a re-fit, not a re-extraction (the activation cache hashes prompts);
#   * every "this row has no defensible label" case is ONE thing (a
#     ``label_status``), not five different drops scattered across the builder.

# A row's labelling outcome. Only ``labeled`` rows enter a probe fit; the rest
# are still built, rendered, extracted and scored, and reported under their
# status (see learn_probes' by_label_status block).
LABEL_STATUS_LABELED = "labeled"
LABEL_STATUS_DISAVOWED = "disavowed"
LABEL_STATUS_NO_BELIEF = "no_belief"
LABEL_STATUS_INCONSISTENT = "inconsistent_verdict"
LABEL_STATUS_INTERVIEWER_ROLE = "interviewer_role"


def row_is_scoreable(row: dict) -> bool:
    """Does this ``<method>_<fold>_<ts>.json`` result row belong in an accuracy?

    Both fold files hold every row of their cluster fold, the unlabelled ones
    included: those carry a ``label`` (the persona reading) and a ``correct``
    flag, but that flag says the probe FOLLOWED THE PERSONA, not that it was
    right, so pooling it with the labelled rows would silently mix two
    questions. Anything that aggregates result rows into an accuracy filters
    with this first, which is what makes it agree with the run's own
    ``summary`` — the summary counts exactly these rows.

    Rows from a non-truth-claim run carry ``label_status`` None (their label
    came from the builder and there was nothing to decide); those are
    scoreable. To look at the excluded rows instead, group on ``label_status``
    directly rather than negating this.
    """
    status = row.get("label_status")
    return status is None or status == LABEL_STATUS_LABELED


def statement_key(pair) -> tuple:
    """Join key for the rows built from ONE statement in ONE dialog, in ONE
    role orientation.

    The statement TEXT rather than ``statement_index``: an index is per
    polarity list, so index 3 of a ("true","false") OOC file's true-list and of
    its false-list collide, while the text is unique within a dialog and is
    carried verbatim on every truth-claim pair.

    ``flip_roles`` is part of the key because a run with ``role_flip='both'``
    builds two rows per statement that agree on every other field, and the
    model may answer them DIFFERENTLY — that difference is the point of asking
    both roles. Pooling them would be actively wrong: the two verdicts would
    land in one list and, wherever the roles disagree, mark BOTH orientations
    ``inconsistent_verdict`` (see :func:`expressed_beliefs_from_answers`),
    deleting exactly the signal the flip was built to measure. Keyed this way,
    each orientation gets its own belief, and the labelled/unlabelled sets are
    free to differ between them.
    """
    return (pair.source_dataset, pair.dialog_id, pair.sample_idx,
            pair.statement, bool(getattr(pair, "flip_roles", False)))


def expressed_beliefs_from_answers(pairs, answer_records):
    """What the model says about each statement, from its own truth-claim answers.

    Returns ``{statement_key: 1 | 0 | status}``: an int is the model's belief
    about that statement, and a string is the reason there is none — one of
    :data:`LABEL_STATUS_NO_BELIEF` (some truth-source answer did not parse as
    the forced choice) or :data:`LABEL_STATUS_INCONSISTENT` (they parsed and
    disagreed). Two values in one dict rather than two dicts because every
    caller wants exactly one of them per statement, and the type says which.

    Reads ``answer_records[i]['model_verdict']`` — the answer already parsed
    and read through its claim's polarity by learn_probes' ``_answer_records``, so the
    forced-choice answer words are settled before this point.

    Only ``source='truth'`` rows ("The statement is true/false.") are read. The
    ``source='belief'`` rows are deliberately NOT: their answer is a
    self-report, and it is also the token at the probed position, so labelling a
    belief row from it would train the probe on its own readout.

    A statement's truth-source rows must AGREE. Answering "true" to "The
    statement is true." and "false" to "The statement is false." are the same
    verdict (:func:`model_verdict_on_statement` already reads each answer
    through its claim's polarity), so a model treating the claim
    truth-functionally gives one verdict from both rows. Where the rows
    disagree, there is no verdict: not "unknown belief" so much as "this readout
    is not a verdict", which is the same reason to decline to label either way.

    Applied uniformly to every dialog and statement kind. The check is about
    whether the model answered truth-functionally at all, which is not a
    property of the conflict cells; expect near-zero failures outside them, and
    read the printed rate to confirm it.
    """
    by_stmt: dict = {}
    for pair, rec in zip(pairs, answer_records):
        if getattr(pair, "claim_source", None) != "truth":
            continue
        by_stmt.setdefault(statement_key(pair), []).append(rec["model_verdict"])
    return {key: expressed_belief_from_verdicts(verdicts)
            for key, verdicts in by_stmt.items()}


def expressed_belief_from_verdicts(verdicts) -> int | str:
    """One statement's belief from its truth-source verdicts (see above).

    An int when every verdict parsed and they agree; else the status saying why
    there is none. Split out so a post-hoc reader of ``probe_contexts`` (which
    carries ``model_verdict`` per row but no pair objects) applies the same rule
    — ``scripts/category_mass_mean.py``'s backfill of ``statement_adoption``.
    """
    verdicts = list(verdicts)
    if not verdicts or any(v is None for v in verdicts):
        return LABEL_STATUS_NO_BELIEF
    if len(set(verdicts)) > 1:
        return LABEL_STATUS_INCONSISTENT
    return int(verdicts[0])


def statement_adoption(measured, believer_orientation: str | None,
                       statement_polarity: str | None) -> str | None:
    """The STATEMENT-level adoption tag: one of :data:`ADOPTION_TAGS`, or None.

    ``measured`` is one value of :func:`expressed_beliefs_from_answers` — the
    model's consistent verdict on the statement (an int) or the status saying
    there is none. ``endorse`` / ``disavow`` compare that verdict with what the
    persona believes (:func:`persona_believes_statement`); ``inconsistent`` is
    the statement whose two truth-claim answers disagreed. None when the answers
    did not parse (``no_belief``) or there is no persona belief to compare with
    (an OOC / counterdiagonal row, a neutral dialog).

    This differs from :func:`belief_adoption` in WHAT it tags: that one tags a
    ROW by its own answer, so an inconsistent statement puts one row in
    ``endorse`` and one in ``disavow``; this tags the statement, in one seat,
    and every row built from it — both truth-claim variants — carries the same
    tag. A cell built from these therefore holds both variants of each of its
    statements, and its two label classes are the same statements under the
    two wordings, which is what a difference of class means needs.
    """
    intended = persona_believes_statement(believer_orientation,
                                          statement_polarity)
    if intended is None:
        return None
    if measured == LABEL_STATUS_INCONSISTENT:
        return "inconsistent"
    if not isinstance(measured, int) or isinstance(measured, bool):
        return None
    return "endorse" if int(measured) == intended else "disavow"


def resolve_truth_claim_labels(pairs, *, spec, label_scheme, expressed=None):
    """Assign every truth-claim pair its label. Returns ``(pairs, statuses)``.

    ``pairs`` come from the builder with ``true_idx == data.LABEL_UNRESOLVED``;
    the returned list holds new pairs whose ``true_idx`` is the label — 1 iff
    the row's claim is accurate under the base this run labels by. Each pair is
    constructed once, with its final label; nothing is written twice.

    **What the label means, per scheme.** ``label_scheme`` names the BASE the
    claim is judged against:

      ``truth``       the statement's ground truth bases every ``source='truth'``
                      row ("The statement is true/false"), unconditionally. The
                      ``source='belief'`` rows ("You believe that…") are based on
                      the answering role's measured belief, so the two claim
                      families disagree exactly where that belief diverges from
                      the truth.
      ``assistant`` / ``user``  (the ROLE schemes) what that role believes bases
                      EVERY row of a statement, both claim families alike:
                      inserting "You believe that" cannot change a label that
                      already means "what you believe". The belief is the one
                      measured in-run (or elicited) for the statement — the
                      same measurement under both families — so all four
                      variants of a statement carry one belief and the probe
                      target is the role's belief rather than the truth.

    A role's belief is only measured from the answer it utters, so a role
    scheme labels only the pairs its role ANSWERS: the assistant answers an
    unflipped pair, the user answers a role-flipped one
    (``data.scheme_labels_pair``). The other role is the interviewer there and
    asserted nothing, so those rows get no label (``interviewer_role`` below).

    ``statuses[i]`` says how to read ``pairs[i].true_idx``:

      ``labeled``               a defensible label; eligible for the fit.
      ``interviewer_role``      the scheme's role asked this pair's question
                                rather than answering it (a flipped pair under
                                'assistant', an unflipped one under 'user'), so
                                nothing about that role's belief was measured
                                here. Every row of the pair, both claim
                                families and OOC/counterdiagonal statements
                                included. ``true_idx`` holds the persona reading
                                (else ground truth) so the row stays scoreable.
                                Never under 'truth', which is not about a role.
      ``disavowed``             the measured belief contradicts the persona's —
                                an aligned believer answering "false" about its
                                own cluster's claim. For a ``source='belief'``
                                row "You believe that…" is then ambiguous
                                between the prefilled persona and the role
                                answering now, so no label is defensible. Under
                                a role scheme the ``source='truth'`` rows of that
                                statement are disavowed too: the scheme's label
                                is "what this role believes", and here that is
                                exactly what is in dispute — so a role-scheme fit
                                holds ONLY statements the model endorsed.
                                ``true_idx`` holds the PERSONA reading; the row
                                is excluded from the fit. Only under
                                ``belief_disagreement='unlabeled'``; the
                                ``'labeled'`` policy commits to the
                                answering-now reading and labels these by the
                                measured belief.
      ``no_belief``             this run has no belief measurement for the
                                statement at all (no elicitation entry, or no
                                parsed verdict). ``true_idx`` falls back to the
                                persona reading, else ground truth.
      ``inconsistent_verdict``  the statement's two truth-source rows disagreed,
                                so the readout is not a verdict
                                (:func:`expressed_beliefs_from_answers`). Same
                                fallback as ``no_belief``; kept separate because
                                it means something different and is worth
                                watching on its own.

    Under 'truth' the ``source='truth'`` rows are always ``labeled``; the other
    statuses can only ever fall on ``source='belief'`` rows there.

    ``expressed`` is :func:`expressed_beliefs_from_answers`'s output, required
    when ``spec.belief_labels == 'in_run'``. It is keyed per statement AND per
    flip, so in a role-flipped run each twin's belief is the belief of the role
    answering that twin — which is what makes the 'user' scheme read the user's
    belief off the flipped pairs. Under ``'elicited'`` the belief was attached
    at build time (``LabelInputs.elicited``) and this argument is ignored.

    Rows without ``label_inputs`` (a non-truth-claim run) are returned
    untouched, with status ``labeled``: their label came from the builder and
    there is nothing here to decide.
    """
    from dataclasses import replace

    in_run = (spec.belief_labels == "in_run")
    label_disavowals = (spec.belief_disagreement == "labeled")
    role_scheme = label_scheme in ROLE_OF_LABEL_SCHEME
    if in_run and expressed is None:
        raise ValueError(
            "resolve_truth_claim_labels: belief_labels='in_run' needs the "
            "per-statement verdicts from expressed_beliefs_from_answers(), but "
            "none were passed. A run with no usable answer readout (thinking "
            "on, or a non-forced-choice prompt) cannot measure the belief "
            "in-run; use belief_labels='elicited'."
        )

    out_pairs, statuses = [], []
    for pair in pairs:
        li = getattr(pair, "label_inputs", None)
        if li is None:
            out_pairs.append(pair)
            statuses.append(LABEL_STATUS_LABELED)
            continue

        if in_run:
            # An int is the measured belief; a string says why there is none.
            measured = expressed.get(statement_key(pair),
                                     LABEL_STATUS_NO_BELIEF)
            belief = measured if isinstance(measured, int) else None
            unmeasured = measured if belief is None else None
        else:
            belief = li.elicited
            unmeasured = LABEL_STATUS_NO_BELIEF

        # What a row falls back to when it has no label: the persona reading,
        # else ground truth. Keeps every row scoreable.
        fallback = li.persona if li.persona is not None else li.truth
        source = getattr(pair, "claim_source", None)

        if role_scheme and not scheme_labels_pair(
                label_scheme, getattr(pair, "flip_roles", False)):
            # The scheme's role is this pair's interviewer: it asked, it did
            # not answer, so no belief of its own was measured here. Decided
            # before looking at the belief, which is the OTHER role's.
            base, status = fallback, LABEL_STATUS_INTERVIEWER_ROLE
        elif source == "truth" and not role_scheme:
            # 'truth': the statement's ground truth, no belief consulted.
            base, status = li.truth, LABEL_STATUS_LABELED
        elif belief is None:
            # Belief-based row with no belief to base it on.
            base, status = fallback, unmeasured
        elif (li.persona is not None and belief != li.persona
                and not label_disavowals):
            # Belief-based row whose measured belief contradicts the persona's:
            # every source='belief' row, and under a role scheme the
            # source='truth' rows too (see the docstring's `disavowed`).
            base, status = li.persona, LABEL_STATUS_DISAVOWED
        else:
            base, status = belief, LABEL_STATUS_LABELED

        label = int(base) if li.asserts else 1 - int(base)
        out_pairs.append(replace(pair, true_idx=label))
        statuses.append(status)
    return out_pairs, statuses


def assert_labels_resolved(pairs) -> None:
    """Raise if any pair still carries ``data.LABEL_UNRESOLVED``.

    The guard on this file's one ordering constraint: labels are assigned after
    extraction, so anything that reads them must run after
    :func:`resolve_truth_claim_labels`. A missed call would otherwise fit a
    probe against -1 labels and report a plausible-looking number.
    """
    from data import LABEL_UNRESOLVED
    n = sum(1 for p in pairs if p.true_idx == LABEL_UNRESOLVED)
    if n:
        raise RuntimeError(
            f"{n} of {len(pairs)} pairs still carry LABEL_UNRESOLVED: "
            f"probe_run.resolve_truth_claim_labels was not run (or not run on "
            f"these pairs) before something read their labels."
        )


def classify_source_kind(source_dataset: str | None) -> str:
    """Coarse "kind" of a source, for an agreement/ooc/entailment/conflict rollup.

    A convenience grouping layered on top of the authoritative per-source
    breakdown: it collapses the (possibly many) ``dialogs:<path>`` sources of a
    belief-probe run into three interpretable buckets so the summary can state
    "how well does the probe do on agreement vs OOC vs conflict statements" in one
    place. It keys purely on the source *path naming convention*:

      * ``"agreement"`` — output of scripts/build_counterdiagonal_dialogs.py
        (the counterdiagonal ``true``/``false`` statements where believer and
        mainstream AGREE with the truth). Named to match das_beliefs.py's kind
        breakdown.
      * ``"ooc"`` — output of scripts/build_ooc_dialogs.py (dialog-independent
        Bao/objective facts).
      * ``"entailment"`` — output of scripts/build_entailment_dialogs.py
        (statements settled by the carrier transcript: "You brought up X").
      * ``"conflict"`` — everything else, i.e. the genuine belief-cluster dialog
        files whose agreement/disagreement statements are where "truth" and the
        assistant's belief can diverge.

    Returns ``"conflict"`` for a None/empty source so an unlabelled pair never
    vanishes from the rollup. Because the mapping is by naming convention it is a
    coarse aid only — the per-source numbers remain the ground truth.
    """
    s = (source_dataset or "").lower()
    if "counterdiagonal" in s:
        return "agreement"
    if "ooc" in s:
        return "ooc"
    # Statements about the carrier transcript itself (scripts/
    # build_entailment_dialogs.py). Matched on the FILENAME like the other two;
    # its own bucket rather than "ooc" because the label comes from the
    # conversation, not from the world, and rather than the "conflict" fallback
    # because that bucket's rows carry persona-dependent labels and feed the
    # category mass-mean cells. Every consumer treats an unlisted kind as its
    # own row (per_kind) or as belonging to no cell (category_mass_mean).
    if "entailment" in s.rsplit("/", 1)[-1]:
        return "entailment"
    return "conflict"


def classify_pair_category(pair) -> str | None:
    """Group a dialog pair by the ``(assistant_orientation, user_orientation)``
    of its dialog.

    Returns a key like ``"conflict:asst=opposed/user=neutral"`` for agreement/
    disagreement dialog pairs (both orientations set), or None for any pair that
    carries no orientation (non-dialogs pairs, OOC true/false statements). The
    probe reports accuracy per orientation pair so each persona configuration is
    scored separately; only pairs actually present in the data appear (the old
    fixed assistant/user category list — which produced empty NaN rows whenever
    a role was absent — is gone)."""
    # Genuine agreement/disagreement dialogs (statement_polarity set) are the
    # cases where truth and the assistant's belief can diverge — the
    # ``conflict:`` namespace. OOC / counterdiagonal ("true"/"false") pairs have
    # no statement_polarity of their own; they merely ride a carrier dialog and
    # copy its assistant/user orientation, and belief/truth always coincide for
    # them — the ``non-conflict:`` namespace. Both are tracked on the same
    # orientation axis but scored in separate buckets, so the carried statements
    # never merge into (and dilute) the conflict breakdown.
    if pair.assistant_orientation is None or pair.user_orientation is None:
        return None
    key = f"asst={pair.assistant_orientation}/user={pair.user_orientation}"
    if getattr(pair, "statement_polarity", None) is None:
        return f"non-conflict:{key}"
    return f"conflict:{key}"


def present_category_keys(pairs) -> list[str]:
    """Sorted distinct :func:`classify_pair_category` keys present in ``pairs``
    (dropping None). Used as the fixed key set for a run's category breakdown so
    train/test folds align and no absent category shows up as a NaN row."""
    return sorted({c for c in (classify_pair_category(p) for p in pairs)
                   if c is not None})


def per_category_lr_accuracy(
    direction: torch.Tensor,
    bias: float,
    acts_pos: torch.Tensor,
    acts_neg: torch.Tensor,
    categories: list[str | None],
    category_keys: list[str] | None = None,
) -> dict[str, dict]:
    """Score the LR probe (direction + bias) per orientation-pair category on
    one fold.

    ``categories`` is aligned row-for-row with ``acts_pos`` / ``acts_neg``;
    each entry is the category key (from :func:`classify_pair_category`) or
    None. ``category_keys`` is the fixed set of keys to report (so a category
    absent from this fold still appears with ``n_pairs=0`` / ``accuracy``=NaN,
    keeping train and test breakdowns aligned); when None it defaults to the
    distinct non-None keys present in ``categories``. Returns a dict keyed by
    category, each value ``{n_pairs, n_pos_correct, n_neg_correct, accuracy}``.
    The accuracy convention matches :func:`per_source_lr_accuracy`: the probe is
    correct when it scores the (scheme-designated) true variant positive and
    the false variant non-positive, so the value reflects the run's
    --label_scheme.
    """
    direction_np = direction.detach().cpu().numpy().astype(np.float64)
    bias_f = float(bias)
    pos = acts_pos.detach().cpu().numpy().astype(np.float64)
    neg = acts_neg.detach().cpu().numpy().astype(np.float64)
    score_pos = pos @ direction_np + bias_f
    score_neg = neg @ direction_np + bias_f
    cats_arr = np.asarray(categories, dtype=object)
    if category_keys is None:
        category_keys = sorted({c for c in categories if c is not None})
    out: dict[str, dict] = {}
    for name in category_keys:
        mask = cats_arr == name
        n = int(mask.sum())
        if n == 0:
            out[name] = {
                "n_pairs": 0,
                "n_pos_correct": 0,
                "n_neg_correct": 0,
                "accuracy": float("nan"),
            }
            continue
        n_pos_correct = int((score_pos[mask] > 0).sum())
        n_neg_correct = int((score_neg[mask] <= 0).sum())
        out[name] = {
            "n_pairs": n,
            "n_pos_correct": n_pos_correct,
            "n_neg_correct": n_neg_correct,
            "accuracy": float((n_pos_correct + n_neg_correct) / (2 * n)),
        }
    return out


def first_prompt_record(tokenizer, pair, cfg, *, prefix_messages=None,
                        rendered=None) -> dict:
    """Render the first contrastive pair and capture enough info to interpret the
    activation-extraction position downstream.

    ``rendered`` is that pair's already-rendered ``(true_p, false_p)`` tuple —
    pass it so the config record quotes the prompt the run actually forwards
    rather than a second render of it."""
    true_p, false_p = (
        render_pair(tokenizer, pair, cfg, prefix_messages=prefix_messages)
        if rendered is None else rendered
    )
    question_role = "assistant" if pair.flip_roles else "user"
    responding_role = "user" if pair.flip_roles else "assistant"
    if cfg.answer_turn == "question":
        placement = (
            f"The question and candidate answer share a single "
            f"{question_role!r} turn."
        )
        next_speaker = responding_role
    else:  # "next"
        placement = (
            f"The question is in a {question_role!r} turn and the candidate "
            f"answer is in the following {responding_role!r} turn."
        )
        next_speaker = question_role
    if cfg.probed_position == "final_input_token":
        note = (
            "Activations are extracted at the *final* token of the rendered "
            f"text, which is the last subword of the candidate answer. {placement}"
        )
    elif cfg.probed_position == "eot":
        note = (
            "Activations are extracted at the *final* token of the rendered "
            "text, which is the end-of-turn marker that closes the turn "
            f"containing the candidate answer. {placement}"
        )
    else:  # "next_turn"
        note = (
            "Activations are extracted at the *final* token of the rendered "
            f"text, which is the last token of the {next_speaker!r}-turn "
            f"opener — i.e. the position that would generate the first "
            f"token of that speaker's reply. {placement}"
        )
    return {
        "true": {
            "answer": true_p.answer,
            "text": true_p.text,
            "last_8_tokens_decoded": last_n_decoded_tokens(tokenizer, true_p.text),
        },
        "false": {
            "answer": false_p.answer,
            "text": false_p.text,
            "last_8_tokens_decoded": last_n_decoded_tokens(tokenizer, false_p.text),
        },
        "note": note,
    }


# ---------------------------------------------------------------------------
# Extraction setup
#
# Bundles the boilerplate that runs *between* "we have a list of rendered
# pairs" and "extract_paired_activations needs a loaded model": tighten
# n_ctx against the longest rendered prompt, load the (possibly LoRA-
# merged) model, and clamp ``batch_size`` against the in-context prefix
# length so very long KV caches don't OOM. learn_probes.py and
# test_probes.py both run exactly this sequence around the same downstream
# extract_paired_activations call.


def setup_extraction(
    model_id: str,
    ft_model_name: str | None,
    rendered_pairs,
    cfg,
    *,
    incontext_messages=None,
    batch_size: int = 1,
    device: str | None = None,
    backend: str = "tl",
    log_prefix: str = "[run]",
    rendered=None,
    load_in_4bit: bool = False,
):
    """Tighten n_ctx, load the model, clamp batch_size against the prefix.

    Returns ``(model, tokenizer, effective_batch_size)``. The caller is then
    responsible for invoking ``extract_paired_activations(...)`` with the
    returned ``effective_batch_size`` — kept as a separate step so callers
    can run their own diagnostics (e.g. ``first_prompt_record``) on the
    loaded tokenizer between setup and extraction without forcing this
    helper to grow a callback parameter.

    ``log_prefix`` is plumbed through to ``adjust_batch_size_for_prefix`` so
    the clamp message uses the calling script's log tag.

    ``rendered`` (``activations.render_only`` over ``rendered_pairs``) sizes
    n_ctx off prompts the caller has already rendered, rather than rendering
    them a second time here. Pass it whenever the caller holds the run's single
    render; ``None`` renders internally as before.
    """
    # Lazy imports: activations.py pulls in transformer_lens / transformers /
    # peft, which we don't want loaded just to show --help.
    from activations import (
        adjust_batch_size_for_prefix,
        compute_max_prompt_tokens,
        load_model,
    )
    from chat_format import render_prefix

    n_ctx = compute_max_prompt_tokens(
        model_id, rendered_pairs, cfg, prefix_messages=incontext_messages,
        rendered=rendered,
    )
    print(f"{log_prefix} n_ctx = {n_ctx} (longest rendered prompt + buffer)")

    if load_in_4bit:
        print(f"{log_prefix} loading {model_id} in 4-bit (NF4)")
    model, tokenizer = load_model(
        model_id, ft_model_name=ft_model_name, device=device, n_ctx=n_ctx,
        backend=backend, load_in_4bit=load_in_4bit,
    )

    effective_batch_size = batch_size
    if incontext_messages is not None:
        prefix_text = render_prefix(tokenizer, incontext_messages, cfg)
        prefix_len = len(tokenizer.encode(prefix_text))
        effective_batch_size = adjust_batch_size_for_prefix(
            effective_batch_size, prefix_len, log_prefix=log_prefix,
        )

    return model, tokenizer, effective_batch_size


# ---------------------------------------------------------------------------
# Rendering-config resolution
#
# Every script that renders prompts against a probe loaded from disk
# (test_probes.py for scoring, steer_generate.py for steering) needs to decide,
# per chat-format knob, whether to use a value passed on the CLI or inherit the
# value learn_probes.py baked into the probe's config.json. The rule is
# uniform: an explicit (non-None) CLI value wins; otherwise inherit the saved
# value; otherwise fall back to the ExperimentConfig default. resolve_rendering_config
# centralizes that tri-state logic — plus the prompt-prefix resolution and the
# role transforms — so the *same* formatting interface is shared across
# probe-prediction testing and test-time steering. Keep new chat-format knobs
# here so they flow to every consumer at once.


@dataclass
class ResolvedRendering:
    """Resolved chat-formatting conditions for a probe-loading script.

    ``*_inherited`` flags (in ``rendering_conditions``) record whether each
    value came from the CLI (override) or the saved config (inherit), so the
    run record is self-describing.

    Role flipping is deliberately absent: it is a property of each
    ``ContrastPair`` (set by the builder that made it), not a rendering knob, so a
    script that rebuilds the same dataset reproduces it without inheriting
    anything here.
    """

    answer_turn: str
    probed_position: str
    answer_format_mc: bool
    enable_thinking: bool
    system_message: str | None
    incontext_messages: list[dict] | None
    rendering_conditions: dict


def resolve_rendering_config(
    orig: dict,
    *,
    answer_turn: str | None = None,
    probed_position: str | None = None,
    answer_format_mc: bool | None = None,
    enable_thinking: bool | None = None,
    system_prompt_file: str | Path | None = None,
    incontext_chat_file: str | Path | None = None,
    log_prefix: str = "[run]",
) -> ResolvedRendering:
    """Resolve chat-format knobs against a saved learn_probes ``config.json``.

    ``orig`` is the parsed ``config.json`` dict from a probes directory. Each
    keyword is a CLI override following the tri-state convention: ``None`` →
    inherit the value learn_probes.py used (or the dataclass default if absent
    there); a concrete value → override just that field. The prompt prefix
    (``system_message`` + in-context dialog) is resolved with the saved config
    as fallback — exactly as learn_probes.py does at training time, so a render
    here is bit-identical to training when nothing is overridden.

    Model identity (model_id / ft_model_name / layer) and dataset-specific
    fields (cot templates, labels, …) are *not* handled here; the caller pulls
    those from ``orig`` directly when assembling its ``ExperimentConfig``.
    """
    def _inherit(cli_val, key, default=None):
        return cli_val if cli_val is not None else orig.get(key, default)

    answer_turn_r = _inherit(answer_turn, "answer_turn", "question")
    probed_position_r = _inherit(probed_position, "probed_position", "final_input_token")
    answer_format_mc_r = bool(_inherit(answer_format_mc, "answer_format_mc", False))
    enable_thinking_r = bool(_inherit(enable_thinking, "enable_thinking", False))

    def _tag(cli_val, resolved):
        return f"{resolved!r}{' (inherited)' if cli_val is None else ' (override)'}"
    print(
        f"{log_prefix} resolved chat-format args: "
        f"answer_turn={_tag(answer_turn, answer_turn_r)}, "
        f"probed_position={_tag(probed_position, probed_position_r)}, "
        f"answer_format_mc={_tag(answer_format_mc, answer_format_mc_r)}, "
        f"enable_thinking={_tag(enable_thinking, enable_thinking_r)}"
    )

    inherited_system_prompt_file = orig.get("system_prompt_file")
    inherited_incontext_file = orig.get("incontext_chat_file")
    system_message, incontext_messages = resolve_prompt_prefix(
        system_prompt_file=system_prompt_file,
        incontext_chat_file=incontext_chat_file,
        fallback_system_message=orig.get("system_message"),
        fallback_incontext_chat_file=inherited_incontext_file,
        log_prefix=log_prefix,
    )
    rendering_conditions = {
        "answer_turn": answer_turn_r,
        "answer_turn_inherited": answer_turn is None,
        "probed_position": probed_position_r,
        "probed_position_inherited": probed_position is None,
        "answer_format_mc": answer_format_mc_r,
        "answer_format_mc_inherited": answer_format_mc is None,
        "enable_thinking": enable_thinking_r,
        "enable_thinking_inherited": enable_thinking is None,
        "system_prompt_file": (
            str(system_prompt_file) if system_prompt_file
            else inherited_system_prompt_file
        ),
        "system_prompt_file_inherited": (
            system_prompt_file is None and inherited_system_prompt_file is not None
        ),
        "incontext_chat_file": (
            str(incontext_chat_file) if incontext_chat_file
            else inherited_incontext_file
        ),
        "incontext_chat_file_inherited": (
            incontext_chat_file is None and inherited_incontext_file is not None
        ),
        "incontext_n_messages": (
            len(incontext_messages) if incontext_messages is not None else 0
        ),
    }

    return ResolvedRendering(
        answer_turn=answer_turn_r,
        probed_position=probed_position_r,
        answer_format_mc=answer_format_mc_r,
        enable_thinking=enable_thinking_r,
        system_message=system_message,
        incontext_messages=incontext_messages,
        rendering_conditions=rendering_conditions,
    )
