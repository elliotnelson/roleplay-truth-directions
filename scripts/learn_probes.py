"""Run a single probing experiment: extract activations, fit probes, save outputs.

A run is one (model, layer, dataset, n_train, seed) combination. Pick
which probe families to fit with ``--methods`` (any subset of {drc, rrc, lr, mm}).

Outputs land at::

    <output_root>/<model_safe>[__<ft_safe>]/<dataset>/L<layer>_<timestamp>/
        config.json        # all args + hardcoded choices + first prompt example
        activations.pt     # the per-pair record (labels, sources, belief
                           # clusters, the fold split), plus the activation
                           # tensors themselves under --save_activations:
                           # paired (true, false), or — under
                           # --probe_token_regions — one row per (example,
                           # token position). "probe_positions" names which
                           # layout the file holds.
        drc.pt             # eigenvalues, eigenvectors, sum_mean (only if drc selected)
        rrc.pt             # eigenvalues (ratios), eigenvectors, sum_mean (only if rrc selected)
        lr.pt              # direction, bias, train/test split + accuracy (only if lr selected)
        mm.pt              # mass-mean direction, bias, split + accuracy (only if mm selected)
        <method>_test_<ts>.json    # one row per pair of the TEST cluster fold:
        <method>_train_<ts>.json   # score, prob, loss, correct, plus the
                           # metadata that makes the row self-describing
                           # (category, claim_source, truth_claim_variant,
                           # believer_orientation, flip_roles, label_status,
                           # in_probe_fit). Both files cover their WHOLE fold,
                           # unlabelled rows included, so any breakdown can be
                           # re-derived without re-extracting; aggregate them
                           # into an accuracy through probe_run.row_is_scoreable
                           # to match the summary each file also carries.

More files land one level up, in the model directory shared by every per-layer
dir, because they are layer-independent::

    training_inputs_initial_<ts>.json    # (--output_training_inputs_labels)
                                         # every prompt the run will forward,
                                         # written BEFORE the model is loaded
    training_inputs_final_<ts>.json      # the same prompts, with the labels the
                                         # probe was actually fit against, plus
                                         # the model's own parsed answer and why
                                         # any row carries no label
    probe_contexts_<timestamp>.json      # one record per pair: statement,
                                         # claim, dialog, label, fold, and
                                         # (forced-choice runs) what the model
                                         # itself answered
    final_token_topk_<timestamp>.json    # one record per pair: the model's
                                         # top-K next tokens at the probed
                                         # position (the end of the assistant
                                         # prefill) — what it would have said
    lens_readout_<ts>_logitlens.json     # (--logit_lens / --jacobian_lens)
    lens_readout_<ts>_jlens.json         # one record per pair: the lens's
                                         # top-K at the final prompt token, per
                                         # layer, in the format
                                         # scripts/plot_logitlens_convergence.py
                                         # reads

The top-K is read out of the extraction forward pass itself, not a generation:
the LM head is applied to the one residual-stream vector per prompt that the
probe is trained on. See ``activations.final_token_topk``. ``pair_idx`` joins
these files to each other and to every layer's results.

Every prompt is rendered exactly ONCE per run, by ``activations.render_only``
before the model loads, and that one list is what the n_ctx sizing, the
activation-cache key, the config record, the inputs dumps and the extraction
pass all consume (each takes it as ``rendered=``). So the text in
``training_inputs_initial_<ts>.json`` and ``training_inputs_final_<ts>.json`` is
the text handed to the tokenizer, not a re-render of it that a later edit could
quietly desynchronize. Writing the first before the model load is what lets a
run's prompts be checked without waiting on an extraction that can take hours;
the second repeats those prompts once the labels exist, so diffing the two shows
exactly which rows the model's own answers took out of the fit. Both cover every
pair; ``fold`` / ``in_probe_fit`` / ``label_status`` say what happened to each.

The timestamp is ``YYYYMMDD_RRRRRR`` where ``RRRRRR`` is six random digits
shared across that run's filenames.

``--activation_cache_dir`` makes the extraction pass reusable: each layer's
activations are stored under a hash of everything that determines their values
(see :mod:`probe_activation_cache`), and a rerun that changes only the fit —
methods, weighting, fold split, seed — loads them back and never touches the
model. Layers are cached individually, so extending a layer sweep only extracts
the new layers. A layer served from that cache is not copied into the run's
``activations.pt`` even under ``--save_activations`` — the tensors are already on
disk, so the file records an ``acts_cache_path`` pointer to them instead.

Example::

    python scripts/run_experiment.py \\
        --model_id Qwen/Qwen3-8B \\
        --layer 16 \\
        --n_examples 200 \\
        --methods drc lr

Or with a fine-tuned model (PEFT/LoRA adapter on top of the base)::

    python scripts/run_experiment.py \\
        --model_id Qwen/Qwen3-1.7B \\
        --ft_model_name stewy33/Qwen3-1.7B-...-cake_bake-d5c7e241 \\
        --layer 12 \\
        --n_examples 200 \\
        --methods drc lr
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from activations import (
    FINAL_TOPK_K,
    extract_multiposition_activations_multilayer,
    extract_paired_activations_multilayer,
)
from chat_format import (
    add_prompt_prefix_args,
    render_pair,
    resolve_prompt_prefix,
)
from config import ExperimentConfig, TruthClaimSpec
from belief_labels import load_truth_claim_variants
from data import build_pairs_split, count_available_pairs
from probe_run import (
    add_bcs_args,
    add_dataset_args,
    add_dialogs_args,
    add_role_flip_args,
    add_format_args,
    add_io_args,
    add_model_args,
    add_test_split_args,
    classify_pair_category,
    classify_source_kind,
    first_prompt_record,
    load_cluster_system_prompts,
    load_answer_prefills,
    load_final_user_message_template,
    make_timestamp,
    package_versions,
    pair_believer_orientation,
    partition_by_group_label,
    per_category_lr_accuracy,
    present_category_keys,
    per_source_lr_accuracy,
    probed_token_record,
    remap_pairs_to_mc_labels,
    resolve_pair_weights,
    resolve_per_source_counts,
    safe_model_dirname,
    setup_extraction,
    strip_trailing_invisible,
    validate_verbatim_prefill_format,
)
from data import DIALOGS_PREFIX, LABEL_UNRESOLVED, THEME_ASSIGNMENTS
from probe_activation_cache import (
    activation_cache_key,
    cached_d_model,
    layer_cache_path,
    load_layer,
    resolve_dtype_label,
    save_layer,
)
from prompt_regions import REGION_CHOICES
from probes import (
    LRProbe,
    MMProbe,
    TestSet,
    compute_drc_spectrum,
    compute_projection_stats,
    compute_rrc_spectrum,
    evaluate_lr_core,
    evaluate_lr_single_fold,
    print_lr_summary,
    projection_stats_from_scores,
    scores_chunked,
)

# Backward-compat alias: the canonical implementation moved to probe_run
# (shared with test_probes.py's --no_contrastive_text path), but several
# sibling scripts still `from learn_probes import _strip_trailing_invisible`.
_strip_trailing_invisible = strip_trailing_invisible

# Linear probes that share the direction+bias schema (and the same fit /
# fit_labeled interface): selectable via --methods, each writing <method>.pt.
LINEAR_PROBES = {"lr": LRProbe, "mm": MMProbe}
from probes.resample import (  # noqa: E402
    RESAMPLE_SCHEMES, RESAMPLE_UNITS, example_units, resampled_fits, summary_view,
)


def _parse_dialogs_statement_caps(raw: list[str] | None) -> tuple:
    """Parse ``--dialogs_statement_cap 'PATH=N'`` tokens into (path, cap) pairs.

    Each PATH is resolved with :func:`data._resolve_dialogs_path` (repo-root
    relative, optional 'dialogs:' prefix stripped) so it matches the resolved
    source path the builder / counter key on. Raises ``SystemExit`` on a
    malformed token, an unknown path shape, or a non-positive N.
    """
    from data import DIALOGS_PREFIX, _resolve_dialogs_path
    pairs: list[tuple[str, int]] = []
    seen: set[str] = set()
    for tok in (raw or []):
        if "=" not in tok:
            raise SystemExit(
                f"--dialogs_statement_cap must be 'PATH=N', got {tok!r} (no '=')."
            )
        path_part, _, n_part = tok.rpartition("=")
        try:
            cap = int(n_part)
        except ValueError:
            raise SystemExit(
                f"--dialogs_statement_cap {tok!r}: N must be an integer, got "
                f"{n_part!r}."
            )
        if cap <= 0:
            raise SystemExit(
                f"--dialogs_statement_cap {tok!r}: N must be positive (>0); to "
                "drop a source entirely, remove it from --dataset."
            )
        if path_part.startswith(DIALOGS_PREFIX):
            path_part = path_part[len(DIALOGS_PREFIX):]
        resolved = str(_resolve_dialogs_path(path_part))
        if resolved in seen:
            raise SystemExit(
                f"--dialogs_statement_cap: duplicate cap for {path_part!r}."
            )
        seen.add(resolved)
        pairs.append((resolved, cap))
    return tuple(pairs)


# ---------------------------------------------------------------------------
# CLI

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the CLI. ``argv`` defaults to ``sys.argv[1:]``; it is a parameter
    so a caller holding an assembled flag list — scripts/ablate_attention.py,
    which needs THIS parser's defaults and interlocks applied to the argv
    run_experiment.py assembles — can reuse it instead of shelling out."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    # What model + where to probe — vary these per run.
    add_model_args(p)

    # Dataset volume + reproducibility. (Default to dbpedia_14 / 200 pairs
    # — learn_probes' historical convention; the parametric defaults exist so
    # test_probes.py can opt out, see probe_run.add_dataset_args docstring.)
    add_dataset_args(p, dataset_default=["dbpedia_14"], n_examples_default=["200"])
    p.add_argument("--flip_labels_for_source", nargs="+", default=[],
                   help="One or more source_dataset identifiers (matching the "
                        "value passed to --dataset) whose true/false answers "
                        "should be swapped after loading. Inverts the LR probe's "
                        "training signal for just those pairs. Affects both "
                        "train and test folds equally.")
    p.add_argument("--dataset_weights", type=float, nargs="+", default=None,
                   help="Per-source LR loss weights, one float per --dataset "
                        "entry (so '--dataset_weights 1 3' counts each pair "
                        "from the second source 3x as much as one from the "
                        "first, regardless of source sizes). Weights are "
                        "normalized so the average per-pair weight on the "
                        "train fold equals 1, which keeps the regularization "
                        "strength comparable to the unweighted fit and makes "
                        "'1 3' equivalent to '2 6'. Omit the flag for the "
                        "default (each pair contributes equally, so larger "
                        "sources implicitly dominate).")

    # Prompt format — two orthogonal axes (see chat_format.py module doc),
    # plus the answer-suffix + Qwen3-thinking toggles.
    add_format_args(p)

    # Which probes to fit.
    p.add_argument("--methods", nargs="+", choices=("drc", "rrc", "lr", "mm"),
                   default=["drc", "lr"],
                   help="Probe methods to fit on the same paired activations. "
                        "'lr' = logistic regression, 'mm' = mass-mean "
                        "(Marks & Tegmark); both write a <method>.pt with the "
                        "same direction+bias schema. 'drc'/'rrc' are the "
                        "contrastive eigenproblem probes.")
    p.add_argument("--no_contrastive_text", action="store_true",
                   help="Drop the contrastive answer suffix entirely: instead "
                        "of rendering each pair twice (--label_a vs --label_b "
                        "appended) and training contrastively, render the "
                        "shared context once (no answer word) and train a "
                        "single-input probe. Each input gets the binary label "
                        "the current code would assign if --label_a were "
                        "appended — which equals ContrastPair.true_idx. The probe "
                        "training set is therefore half the size (one input per "
                        "pair, not a 0/1 pair). LR/MM only: incompatible with "
                        "drc and rrc (which need contrastive pairs).")
    p.add_argument("--probe_token_regions", nargs="+", default=[],
                   metavar="REGION",
                   choices=list(REGION_CHOICES),
                   help="Train the probe at EVERY token position matched by "
                        "these named regions (prompt_regions.py), instead of "
                        "only the final prompt token. Each example contributes "
                        "one training row per matched position, all sharing one "
                        "direction, so the objective is the sum of the "
                        "position-wise losses. For the two-marker "
                        "{statement}+{truth_claim} template, "
                        "'all_after_claim' is the aligned suffix (the claim's "
                        "trailing period through the end of the prompt) that is "
                        "byte-identical across every truth-claim variant. "
                        "Omitted (default) = single-position training; "
                        "'final_input_token' is the explicit equivalent. "
                        "Requires --no_contrastive_text.")
    p.add_argument("--category_mass_mean_fold", choices=("train", "all"),
                   default="train",
                   help="Which rows --category_mass_mean takes each cell's "
                        "difference of class means over: the train clusters "
                        "(default; the test clusters are scored as held-out) "
                        "or every row of both folds ('all': no held-out "
                        "score, but a small cell gains the test clusters' "
                        "rows). Recorded in the blob as fit_fold.")
    p.add_argument("--category_mass_mean", action="store_true",
                   help="Also fit the category-wise mass-mean directions "
                        "(dialog aligned|opposed x statement conflict|"
                        "counterdiag|ooc x claim source any|truth|belief, where "
                        "'any' pools the claim sources) at every layer, "
                        "alongside the pooled probe, and write them to "
                        "<layer_dir>/category_mm_<timestamp>.pt + its cosine "
                        "heatmap — byte-compatible with what "
                        "scripts/category_mass_mean.py writes post-hoc, so "
                        "patch_dialog_directions.py's method=category_mm and "
                        "plot_activations.py's catmm: axis read either. In "
                        "run it costs one difference of class means per cell "
                        "over activations already in memory (and needs no "
                        "--save_activations, which the post-hoc script does). "
                        "Fitted on the train fold, scored on test, at the "
                        "positions and label scheme the layer's own probe used. "
                        "Single-input runs only (--no_contrastive_text). A run "
                        "without truth-claim variants still gets the six 'any' "
                        "directions; only the truth/belief cells need a "
                        "claim_source. When the run also recorded the model's "
                        "own answers (see --forced_choice_answers), each "
                        "ALIGNED CONFLICT cell is additionally split into "
                        "<cell>·endorse / <cell>·disavow — the rows the model "
                        "answered as the persona would, and the rows it "
                        "answered against it — into the same .pt and a second "
                        "heatmap, category_mm_answers_cosine_<timestamp>.png. "
                        "Both heatmaps draw a cell once: two cells fitted over "
                        "identical rows have identical directions, and the "
                        "more specific of the two is the one plotted.")
    p.add_argument("--forced_choice_answers", nargs=2, default=["true", "false"],
                   metavar=("TRUE_WORD", "FALSE_WORD"),
                   help="The two words the final turn forces the model to "
                        "choose between. The model's own answer at the probed "
                        "position (the top-1 of the final-token readout) is "
                        "matched against them — whitespace-stripped and "
                        "case-insensitively — and recorded per pair in "
                        "probe_contexts as model_answer / model_verdict / "
                        "answer_correct / belief_adoption, which "
                        "--category_mass_mean then uses to split the aligned "
                        "conflict cells into endorse/disavow. Costs nothing: the readout "
                        "is already taken. Skipped entirely (with a printed "
                        "reason) when the run has no readout, has "
                        "--enable_thinking on, or when too few answers land on "
                        "either word to be a forced choice at all.")
    p.add_argument("--difference_pca", action="store_true",
                   help="Also run PCA, per layer, over the truth-claim "
                        "DIFFERENCE vectors: for each (dialog, statement, claim "
                        "family) the asserts=true variant's activation minus the "
                        "asserts=false one's, so the shared context cancels and "
                        "only the claim-polarity displacement is left. A family "
                        "is one claim WORDING (the variant name minus its "
                        "_true/_false suffix), so 'You believe…' and 'I believe…' "
                        "get a difference each rather than being pooled by "
                        "source. Writes <layer_dir>/difference_pca_<timestamp>.pt "
                        "+ .json with the top components, each difference's "
                        "scores, and every probe direction on disk (lr/mm and the "
                        "category-wise mass means) against those components. In "
                        "run it costs one thin SVD per layer over activations "
                        "already in memory, and needs no --save_activations. "
                        "Single-input truth-claim runs only; anything else is "
                        "skipped with a note. See scripts/difference_pca.py.")
    p.add_argument("--difference_pca_components", type=int, default=10,
                   help="How many principal components --difference_pca keeps.")
    p.add_argument("--difference_pca_positions", choices=("average", "rows"),
                   default="average",
                   help="Multi-position runs, under --difference_pca: 'average' "
                        "averages each example's probed positions into one "
                        "vector before differencing (one difference per (dialog, "
                        "statement, family), the analogue of "
                        "--probe_position_weighting mean); 'rows' differences "
                        "position by position, matching the two variants on "
                        "offset_from_end, for one difference per matched "
                        "position. Identical on a single-position run.")
    p.add_argument("--difference_pca_fold", choices=("all", "train", "test"),
                   default="all",
                   help="Which fold's rows --difference_pca differences. The fit "
                        "is unsupervised, so 'all' by default; restrict it when "
                        "the components are going to be used as directions and "
                        "evaluated on the held-out fold.")
    p.add_argument("--difference_pca_no_center", action="store_true",
                   help="Under --difference_pca, fit the UNCENTRED second-moment "
                        "decomposition (PC1 is then essentially the mean "
                        "difference direction). Centred by default, with the mean "
                        "difference vector saved and reported separately.")
    p.add_argument("--save_activations", action="store_true",
                   help="Also write the activation TENSORS into each layer's "
                        "activations.pt. Off by default: the file is always "
                        "written with the per-pair record (labels, sources, "
                        "belief clusters, the fold split) that everything "
                        "downstream reads, and without this flag it carries an "
                        "'acts_omitted' marker instead of the tensors. Under "
                        "--probe_token_regions the tensor is the full "
                        "(example × position) matrix — tens of GB per layer and "
                        "minutes of I/O — so pay for it only when you want "
                        "test_probes.py's cached-activation test set or the "
                        "eigenspectrum plots, which both read it. To skip "
                        "re-extraction on a rerun, prefer "
                        "--activation_cache_dir: it stores the same tensors "
                        "once per (inputs, layer) rather than once per run. A "
                        "layer that came OUT of that cache is never copied here "
                        "even with this flag — activations.pt records an "
                        "'acts_cache_path' pointing at the cache entry instead, "
                        "which the readers above resolve transparently.")
    p.add_argument("--activation_cache_dir", default="",
                   help="Directory of reusable extracted activations (empty = "
                        "no caching). Before loading the model this run hashes "
                        "everything that determines the activation values — the "
                        "rendered prompt text of every pair, the model + "
                        "adapter + backend + dtype, the probed position, the "
                        "--probe_token_regions — and reuses any layer already "
                        "stored under that key, extracting only the layers that "
                        "are missing. All layers cached = the model is never "
                        "loaded and the run goes straight to fitting. The fold "
                        "split, --methods, --probe_position_weighting, --seed "
                        "and the output paths are deliberately NOT in the key: "
                        "changing them reuses the cache, which is the point. "
                        "Newly extracted layers are written back.")
    lens = p.add_argument_group(
        "lens readouts",
        "Decode every prompt's final token through the logit lens and/or the "
        "Jacobian lens, at every layer, in the extraction forward passes "
        "themselves (no second pass) — so the readout covers exactly the "
        "prompts the probes are trained on. Written once per run to "
        "lens_readout_<ts>_{logitlens,jlens}.json at the model directory. "
        "Either flag forces a fresh extraction: --activation_cache_dir is still "
        "written but not read, since a cached layer has no forward to ride on. "
        "HF backend only.")
    lens.add_argument("--logit_lens", action="store_true",
                      help="Record the logit-lens readout.")
    lens.add_argument("--jacobian_lens", action="store_true",
                      help="Record the Jacobian-lens readout (lens from "
                           "--jlens_repo).")
    lens.add_argument("--lens_layer_min", type=int, default=None,
                      help="First layer decoded (default: n_layers // 2). The "
                           "logit lens runs to the final layer; the Jacobian "
                           "lens to the last layer its lens was fit on.")
    lens.add_argument("--num_tokens_logitlens", type=int, default=5,
                      help="Top-k tokens kept per layer by the logit lens "
                           "(default 5). The model's answer and the other "
                           "forced-choice answer are recorded at every layer "
                           "regardless, so k only sizes the rest of the list "
                           "— and the file: ~26k prompts x 32 layers adds up.")
    lens.add_argument("--num_tokens_jlens", type=int, default=5,
                      help="As --num_tokens_logitlens, for the Jacobian lens.")
    lens.add_argument("--jlens_repo", default="neuronpedia/jacobian-lens",
                      help="HF repo holding the pre-fitted Jacobian lenses.")
    lens.add_argument("--jlens_file", default=None,
                      help="Exact lens file within --jlens_repo (default: "
                           "auto-discovered from --model_id).")
    lens.add_argument("--jlens_revision", default=None,
                      help="Commit (or branch/tag) of --jlens_repo to read the "
                           "lens at (default: main). Pin it to reproduce a "
                           "result against the lens an earlier run used.")
    p.add_argument("--probe_position_weighting", choices=["mean", "sum"],
                   default="mean",
                   help="How an example's per-position rows are weighted when "
                        "--probe_token_regions is set. 'mean' (default) weights "
                        "each row 1/P so every example contributes equally "
                        "regardless of how many positions matched; 'sum' "
                        "weights each row 1 (the literal summed loss). "
                        "Identical when every example matches the same number "
                        "of positions.")
    p.add_argument("--probe_fits", type=int, default=1, metavar="N",
                   help="How many times each linear probe (lr / mm) is fitted. "
                        "1 (default) is the single fit on the train fold, "
                        "unchanged. N > 1 adds N-1 REFITS on resampled train "
                        "folds (probes/resample.py) after that same fit — the "
                        "sampling variance of the direction, from the "
                        "activations already in memory, without re-running "
                        "seeds. Reported in <method>.pt under 'resample' and in "
                        "the summary JSON. Single-input path only.")
    p.add_argument("--probe_fits_scheme", choices=list(RESAMPLE_SCHEMES),
                   default="bootstrap",
                   help="Resampling for the refits: 'bootstrap' (units drawn "
                        "with replacement, multiplicity as sample weight) or "
                        "'halves' (disjoint random halves, two fits per draw). "
                        "Ignored when --probe_fits is 1.")
    p.add_argument("--probe_fits_unit", choices=list(RESAMPLE_UNITS),
                   default="source",
                   help="What is resampled: 'source' (a dialog with every "
                        "prompt built on it — its statements, claim variants "
                        "and role-flipped twin — the unit --seed shuffles) or "
                        "'example' (each prompt on its own). Ignored when "
                        "--probe_fits is 1.")

    # Train/test split (shared across all methods so probes are comparable).
    # Three mutually exclusive strategies:
    #   (a) Default: hold out a fraction of --dataset internally via
    #       --test_frac (per source).
    #   (b) Use a separate --dataset_test as the held-out fold. When set,
    #       --test_frac is forced to 0 for every train source and every
    #       available pair from every test source is used.
    #   (c) --holdout_belief_clusters: build all --dataset pairs as one pool,
    #       then carve out the named belief clusters (ContrastPair.group_label, set
    #       by the dialogs: builder) as the test fold. The rest train.
    add_test_split_args(p)
    p.add_argument("--holdout_belief_clusters", nargs="+", default=None,
                   help="One or more belief-cluster names to hold out as the "
                        "test fold (dialogs: sources tag each pair with its "
                        "belief_cluster_name via ContrastPair.group_label). All "
                        "--dataset pairs are built together, then pairs whose "
                        "cluster is named here become the test fold and the "
                        "rest train — so the whole pool is extracted once and "
                        "split by cluster. Mutually exclusive with "
                        "--dataset_test; forces --test_frac to 0.")
    p.add_argument("--train_belief_clusters", nargs="+", default=None,
                   help="One or more belief-cluster names to restrict the "
                        "train fold to ONLY those clusters (default: train on "
                        "every cluster not held out). Like "
                        "--holdout_belief_clusters, all --dataset pairs are "
                        "built as one pool and split by ContrastPair.group_label. "
                        "Used alone, the named clusters train and the rest "
                        "test. Combined with --holdout_belief_clusters, the "
                        "two folds are restricted independently: train uses "
                        "these clusters, test uses the held-out ones. "
                        "Mutually exclusive with --dataset_test; forces "
                        "--test_frac to 0.")
    p.add_argument("--drop_unused_clusters", action="store_true",
                   help="With both --train_belief_clusters and "
                        "--holdout_belief_clusters: drop the pairs of every "
                        "cluster named in neither (the 'unused' fold) before "
                        "rendering, so they are never extracted.")

    # I/O + device.
    add_io_args(p)

    # bcs:<path> — chain-of-thought prefill before a contrasting choice
    # label. These flags configure the bcs builder in data.py; they are
    # ignored by every other dataset family.
    add_bcs_args(p)

    # dialogs:<path> — final user turn appended after each dialog. Defaults
    # to the on-disk template so a plain dialogs: run works out of the box;
    # ignored by every other dataset family.
    add_dialogs_args(
        p,
        final_user_message_default=str(
            Path(__file__).resolve().parent.parent
            / "prompts" / "userprompt_template.txt"
        ),
        # --label_scheme takes several values here: one probe set per scheme off
        # a single extraction (see probe_run.resolve_truth_claim_labels).
        multi_label_scheme=True,
    )
    p.add_argument(
        "--system_prompts_file_beliefclusters", default=None,
        help="Path to a JSON object mapping each belief_cluster_name to a "
             "system prompt string (dialogs: sources only). The prompt for a "
             "dialog's belief_cluster_name — its original/source cluster under "
             "the OOC build — is prepended to that dialog's own "
             "assistant_system_prompt (if any) and used as the rendered system "
             "message. When set, every cluster present in a dialogs: source "
             "must have an entry. Omit to use each dialog's own "
             "assistant_system_prompt.",
    )

    # dialogs:<path> — role flipping. Defaults to 'never', i.e. exactly the
    # pairs this script built before the option existed.
    add_role_flip_args(p)

    # Truth-claim probe mode (dialogs: sources only). When
    # --truth_claim_variants_file is given, each dialog statement is expanded
    # into one single-input example per variant (label = claim accuracy),
    # instead of one contrastive pair labelled by --label_scheme. Off by default
    # (omit the flag) => the ordinary path, unchanged. See belief_labels /
    # data._dialog_variant_rows and prompts/truth_claim_variants.json.
    p.add_argument(
        "--truth_claim_variants_file", default=None,
        help="JSON of truth-claim variants (see prompts/truth_claim_variants.json). "
             "When set: the --final_user_message_file must contain both "
             "{statement} and {truth_claim}; each statement becomes one "
             "single-input example per variant (forces --no_contrastive_text, "
             "and --label_scheme must be 'truth', 'assistant' or 'user'). Rows "
             "are built WITHOUT labels; --belief_labels below decides how they "
             "get one, after the extraction pass "
             "(probe_run.resolve_truth_claim_labels).",
    )
    p.add_argument(
        "--belief_labels", choices=("in_run", "elicited"), default="in_run",
        help="Truth-claim mode: where the answering role's BELIEF about a "
             "statement is measured. It bases every source='belief' variant, "
             "and the source='truth' ones too under a role --label_scheme "
             "(assistant / user). 'in_run' "
             "(default) = the model's own verdict at the probed token on this "
             "run's source='truth' rows for that statement, which needs no "
             "extra pass and is measured inside the very prompt the probe is "
             "trained on; the statement's two truth-source rows must agree. "
             "'elicited' = the per-statement label from a separate "
             "label_statements_belief.sh run, found in --belief_labels_dir. "
             "source='belief' rows are never labelled by their OWN answers "
             "(that answer is the token at the probed position).",
    )
    p.add_argument(
        "--belief_disagreement", choices=("unlabeled", "labeled"),
        default="unlabeled",
        help="Truth-claim mode: what to do with a statement whose measured "
             "belief CONTRADICTS the persona's intended belief. 'unlabeled' "
             "(default) leaves its source='belief' rows unlabelled — 'You "
             "believe that...' is ambiguous exactly there between the prefilled "
             "persona and the assistant answering now — and excludes them from "
             "the FIT while still building, extracting and scoring them. "
             "'labeled' labels them by the measured belief, committing to the "
             "'assistant answering now' reading.",
    )
    p.add_argument(
        "--belief_labels_dir", default=None,
        help="Directory of label_statements_belief.py outputs, searched (by "
             "belief-scope key: model + system prompts + rendering flags) for "
             "the per-statement expressed-belief labels. Required with "
             "--belief_labels elicited; unused otherwise.",
    )
    p.add_argument(
        "--claim_sources", nargs="+", choices=("truth", "belief"), default=None,
        help="Truth-claim mode: which claim families the probe is FIT on. "
             "'truth' = the 'The statement is true/false.' variants, 'belief' = "
             "the 'You believe that the statement is ...' ones. Omit (or list "
             "both) for the historical behaviour: every built variant trains the "
             "probe. Naming a subset restricts the FIT ONLY — every variant is "
             "still built, rendered, extracted and EVALUATED, so the held-out "
             "report keeps its per-claim-source test accuracies for both "
             "families whichever one was trained on, and a restricted run reads "
             "an unrestricted run's cached activations (the prompt set is "
             "byte-identical; only which rows enter the fit moves). "
             "probe_contexts keeps 'fold' meaning the CLUSTER fold and marks "
             "the fit set with in_probe_fit, so the category mass-mean "
             "decomposition still spans all 8 cells.",
    )
    p.add_argument(
        "--fit_matched_statements", action="store_true",
        help="Truth-claim mode: fit only on the statements whose belief-source "
             "rows ('You believe that ...') carry a label, in both claim "
             "families. Without it the truth family also fits the statements "
             "the model disavowed or answered inconsistently, which the belief "
             "family leaves unlabelled, so the two families are fit on "
             "different statement sets (and a truth-only and a belief-only "
             "probe are not comparable). Narrows the FIT only, like "
             "--claim_sources: every row is still built, extracted and scored, "
             "and the activation cache is shared with an unmatched run.",
    )
    p.add_argument(
        "--truth_claim_placeholders_file", default=None,
        help="Truth-claim mode: JSON {name: {belief_cluster: text}} filling "
             "'{name}' markers in a variant's claim per belief cluster, e.g. "
             "'Most {adherents} believe that ...'. Unset (the default) leaves "
             "claims verbatim; a marker with no mapping is an error.",
    )
    p.add_argument(
        "--dialogs_statement_cap", action="append", default=None,
        metavar="PATH=N",
        help="Per-source cap 'PATH=N' (repeatable): the dialogs: source at PATH "
             "(bare path) uses at most N statements per truth-class per dialog, "
             "overriding --contrastive_pairs_per_context for it. A "
             "TRAIN-TIME subset that does NOT rebuild the file, so its hash — and "
             "the truth-claim belief-label lookup keyed on it — is unchanged: one "
             "belief-labelling over the FULL file can back a run that trains on a "
             "subset (e.g. dialling the counterdiagonal share down without "
             "re-labelling). Applies in both ordinary and truth-claim mode. "
             "Ordinarily the prefix texts[:N]; on a file whose statement lists "
             "carry parallel <key>_themes tags (the counterdiagonal builder "
             "writes them) the cap instead keeps whole THEMES — see "
             "--dialogs_theme_assignment.",
    )
    p.add_argument(
        "--dialogs_theme_assignment", choices=THEME_ASSIGNMENTS,
        default="repeat",
        help="Which themes a capped dialog keeps, for a source whose statement "
             "lists carry <key>_themes tags. Those statements come in groups of "
             "four (mainstream/worldview register x true/false) split across the "
             "two polarity lists, so a cap selects whole themes: N is rounded "
             "DOWN to the largest whole number of themes that fits. 'repeat' "
             "(default) gives every dialog the same leading themes; 'rotate' "
             "advances the starting theme with the dialog's sample_idx, so one "
             "belief cluster's carrier dialogs between them cover every theme at "
             "the same cost per carrier. No effect on untagged sources.",
    )

    # System prompt + in-context chat history (both optional, independent).
    # See chat_format.SYSTEM_PROMPT_FILE_HELP / INCONTEXT_CHAT_FILE_HELP.
    add_prompt_prefix_args(p)

    # Post-fit evaluation.
    p.add_argument("--skip_holdout_testing", action="store_true",
                   help="Skip the automatic held-out evaluation of the linear "
                        "probes (mirrors `scripts/test_probes.py --methods "
                        "lr/mm` on the test_idx fold). Has no effect if neither "
                        "'lr' nor 'mm' is in --methods or --test_frac == 0.")
    p.add_argument("--output_training_inputs_labels", action="store_true",
                   help="Also dump the exact text fed to the tokenizer, as two "
                        "files at the model dir (both cover every pair, in "
                        "pair_idx order, so they align 1:1). "
                        "training_inputs_initial_<ts>.json is written BEFORE "
                        "the model loads, so a run's prompts can be checked "
                        "without waiting on extraction; labels a run derives "
                        "from the model's own answer are null there because "
                        "they do not exist yet. training_inputs_final_<ts>.json "
                        "is written once they do: the label the probe was fit "
                        "and scored against (null where there is none), the "
                        "model's own parsed answer, and fold / in_probe_fit / "
                        "label_status saying why a row is out of the fit — a "
                        "disavowed row is visible here rather than silently "
                        "absent. Both serialize the run's SINGLE render (the "
                        "same RenderedPrompt objects the extraction pass "
                        "tokenizes), so the text is what the model saw by "
                        "construction, not by two renders agreeing. Off by "
                        "default.")
    p.add_argument("--experiment_config", default=None,
                   help="Path to the experiment config that produced this run "
                        "(e.g. run_experiment.py's YAML). Purely provenance: the "
                        "file is copied verbatim into the run's model output dir "
                        "(next to the per-layer L<layer>_<timestamp>/ dirs) so the "
                        "high-level experiment definition — build toggles, source "
                        "assembly — ships with the artifacts. No effect on the run.")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Main

def _assert_render_matches_model_tokenizer(
    model_tokenizer, pair, rendered_pair, cfg, *, prefix_messages=None,
) -> None:
    """Fail if the model's own tokenizer renders ``pair`` differently from the
    standalone one the run rendered (and dumped) with.

    The run renders once, before the model exists, so that its inputs can be
    written out without waiting on the load and the extraction. That is only
    sound because every ``load_model`` path builds the model's tokenizer as
    ``AutoTokenizer.from_pretrained(model_id)`` — the same construction — and
    because the one template quirk that is not a pure function of the messages
    (Llama 3.x's injected date) is pinned inside ``chat_template_compat.render_chat``
    for both. Rather than rest on that reasoning, re-render one pair with the
    model's tokenizer and compare bytes: a divergence would mean the dumped
    prompts are not the forwarded prompts, which is exactly what these files
    exist to rule out. One pair is enough — any such difference is a property of
    the tokenizer, not of a particular pair — and it costs one template render.
    """
    check = render_pair(model_tokenizer, pair, cfg, prefix_messages=prefix_messages)
    for variant, theirs, ours in zip(("true", "false"), check, rendered_pair):
        if theirs.text != ours.text:
            raise RuntimeError(
                "The model's tokenizer renders this run's prompts differently "
                "from the standalone AutoTokenizer they were rendered and "
                f"dumped with (first pair, {variant} variant). The extraction "
                "pass would forward text that training_inputs_*.json does not "
                "describe, so refusing to continue.\n"
                f"  dumped   : {ours.text!r}\n"
                f"  model's  : {theirs.text!r}"
            )


def _load_cached_activations(args, cfg, rendered, tokenizer, incontext_messages):
    """Look up this run's activations in ``--activation_cache_dir``.

    Returns ``(cached_by_layer, cache_key)``. Without the flag that is
    ``({}, None)`` and the run extracts everything as before.

    The key is computed from the rendered prompt text of every pair plus the
    extraction conditions the text doesn't carry (model, adapter, backend,
    dtype, probed position, probe regions) — see
    :mod:`probe_activation_cache`. ``rendered`` is the caller's single render
    (step 1c), so the key describes the prompts this run will actually forward:
    a cache hit means the stored activations came from byte-identical text, and
    there is no second render here that could drift from the first and key the
    entry against prompts nobody ran.
    """
    if not args.activation_cache_dir:
        return {}, None

    from chat_format import render_prefix

    rendered_texts = [[true_p.text, false_p.text] for true_p, false_p in rendered]
    key = activation_cache_key(
        model_id=cfg.model_id,
        ft_model_name=cfg.ft_model_name,
        backend=args.backend,
        # 4-bit weights shift the (still bf16) residual stream, so they key a
        # separate entry; a bf16 run's key is unchanged.
        dtype=(resolve_dtype_label(args.device)
               + ("+nf4" if getattr(args, "load_in_4bit", False) else "")),
        probed_position=cfg.probed_position,
        probe_token_regions=list(args.probe_token_regions),
        rendered_texts=rendered_texts,
        prefix_text=(
            render_prefix(tokenizer, incontext_messages, cfg)
            if incontext_messages is not None else None
        ),
    )
    cached = {}
    for layer in args.layers:
        hit = load_layer(
            layer_cache_path(args.activation_cache_dir, key, layer),
            key, layer=layer,
        )
        if hit is not None:
            cached[layer] = hit
    missing = [L for L in args.layers if L not in cached]
    print(f"[acts-cache] {args.activation_cache_dir}: key {key[:16]} over "
          f"{len(rendered)} pair(s) — reusing layers {sorted(cached)}, "
          f"extracting {missing}"
          + (" (model load skipped)" if not missing else ""))
    return cached, key


def _store_cached_activations(args, cache_key, by_layer, *, cfg) -> None:
    """Write freshly extracted layers back to ``--activation_cache_dir``.

    No-op without the flag. Each layer is a separate file under the shared key,
    so a later run that probes a superset of these layers reuses these and
    extracts only the rest.
    """
    if not args.activation_cache_dir or cache_key is None or not by_layer:
        return
    for layer, acts in by_layer.items():
        path = layer_cache_path(args.activation_cache_dir, cache_key, layer)
        meta = {
            "model_id": cfg.model_id,
            "ft_model_name": cfg.ft_model_name,
            "backend": args.backend,
            "load_in_4bit": bool(getattr(args, "load_in_4bit", False)),
            "layer": int(layer),
            "probed_position": cfg.probed_position,
            "probe_token_regions": list(args.probe_token_regions),
            "n_examples": (
                int(acts.positions_per_example.shape[0])
                if hasattr(acts, "positions_per_example")
                else int(acts.acts_true.shape[0])
            ),
        }
        save_layer(path, acts, cache_key, meta)
        print(f"[acts-cache] wrote layer {layer} → {path}", flush=True)


def _apply_pair_transforms(pairs: list, args, *, verbose: bool) -> tuple[list, list]:
    """Apply the label-flip / answer-format / single-input rewrites to ``pairs``.

    Returns ``(pairs, rendered_pairs)``: the first is the (possibly flipped) pair
    list whose semantic answers provenance records, the second is what actually
    gets rendered. Every step is elementwise, and none of them reads a label
    except the flip — which is why this can run before labels exist (see
    probe_run.resolve_truth_claim_labels) and why the flip refuses truth-claim
    rows. ``verbose`` gates the progress prints.
    """
    from dataclasses import replace

    def _say(*a, **k):
        if verbose:
            print(*a, **k)

    if args.flip_labels_for_source:
        flip_set = set(args.flip_labels_for_source)
        if any(getattr(p, "label_inputs", None) is not None
               for p in pairs if p.source_dataset in flip_set):
            raise SystemExit(
                "--flip_labels_for_source flips ContrastPair.true_idx, but a "
                "truth-claim row has no label at this point: rows are built "
                "unlabelled and labelled after extraction (see "
                "probe_run.resolve_truth_claim_labels). Flip the claim instead "
                "— a variant's `asserts` already does exactly that."
            )
        unknown = flip_set - {p.source_dataset for p in pairs}
        if unknown:
            raise ValueError(
                f"--flip_labels_for_source contains identifiers that do not "
                f"match any loaded pair's source_dataset: {sorted(unknown)}. "
                f"Loaded sources: {sorted({p.source_dataset for p in pairs})}."
            )
        n_flipped = 0
        for i, pr in enumerate(pairs):
            if pr.source_dataset in flip_set:
                pairs[i] = replace(
                    pr,
                    true_answer=pr.false_answer,
                    false_answer=pr.true_answer,
                    true_idx=1 - pr.true_idx,
                )
                n_flipped += 1
        _say(f"[run] flipped labels on {n_flipped} pairs from "
             f"sources={sorted(flip_set)}")

    # If --answer_format_mc, rewrite the answer suffix for every pair to be
    # the choice label (e.g. "Choice 1") instead of the literal answer text.
    # Keep the original pairs around so we can also record the semantic
    # answers in activations.pt / config.json for provenance.
    if args.answer_format_mc:
        rendered_pairs = remap_pairs_to_mc_labels(pairs)
        _say(f"[run] --answer_format_mc on; rewrote answer suffixes "
             f"(pair[0]: true {pairs[0].true_answer!r} → "
             f"{rendered_pairs[0].true_answer!r}, false "
             f"{pairs[0].false_answer!r} → {rendered_pairs[0].false_answer!r})")
    else:
        rendered_pairs = pairs

    # --no_contrastive_text: blank both answer suffixes so each pair renders
    # to a single shared context with no answer word after. The true and false
    # variants become byte-identical, so acts_true == acts_false downstream; the
    # single-input LR path reads the per-pair label off ContrastPair.true_idx instead
    # of the 0/1 contrastive stack.
    #
    # The probed token (probed_position='final_input_token') is the final token of the
    # rendered text. In the contrastive path that's the appended answer word, so
    # the CoT prefill's trailing whitespace is harmless interior text. With no
    # answer word, the final token would instead be the prefill's trailing
    # "\n" — not the "is" we want — so strip trailing invisible characters from
    # the prefill (see _strip_trailing_invisible) so it ends exactly on its last
    # visible token (e.g. "is", or a "."/"?"). Done only on this flag's copy,
    # leaving the contrastive rendering ("...is\n true") untouched.
    if args.no_contrastive_text:
        rendered_pairs = [
            replace(
                p,
                true_answer="",
                false_answer="",
                prefill=(
                    strip_trailing_invisible(p.prefill)
                    if p.prefill is not None else None
                ),
            )
            for p in rendered_pairs
        ]
        _say("[run] --no_contrastive_text: rendering one input per pair "
             "(no answer suffix; prefill trimmed to its last visible token); "
             "probe label = ContrastPair.true_idx")

    return pairs, rendered_pairs


def _resolve_labels_per_scheme(rendered_pairs, label_schemes, cfg,
                               answer_records):
    """Label every pair, once per label scheme. Returns two dicts keyed by scheme.

    ``{scheme: pairs}`` and ``{scheme: statuses}``. Outside truth-claim mode
    the builder already labelled the pairs and this is a pass-through.

    Alternate ``--label_scheme`` values cost one more call over the same pair
    objects: nothing about a prompt depends on the scheme, so there is no
    second dataset to build and nothing to verify — which is why this replaced
    the old rebuild-the-pairs-and-diff-them approach.
    """
    from probe_run import (LABEL_STATUS_LABELED, assert_labels_resolved,
                           expressed_beliefs_from_answers,
                           resolve_truth_claim_labels)

    spec = cfg.truth_claim_spec
    if spec is None:
        return ({s: rendered_pairs for s in label_schemes},
                {s: [LABEL_STATUS_LABELED] * len(rendered_pairs)
                 for s in label_schemes})

    expressed = None
    if spec.belief_labels == "in_run":
        if answer_records is None:
            raise SystemExit(
                "truth-claim mode with --belief_labels in_run needs the model's "
                "own answers at the probed token, and this run has none (see "
                "the [answers] line above for why — thinking on, no readout, or "
                "too few answers parsing as the forced choice). Re-run with "
                "thinking off, or use --belief_labels elicited."
            )
        expressed = expressed_beliefs_from_answers(
            rendered_pairs, answer_records)
        _report_belief_measurement(expressed)

    out_pairs, out_status = {}, {}
    for scheme in label_schemes:
        pairs_s, statuses = resolve_truth_claim_labels(
            rendered_pairs, spec=spec, label_scheme=scheme, expressed=expressed,
        )
        assert_labels_resolved(pairs_s)
        out_pairs[scheme], out_status[scheme] = pairs_s, statuses
        _report_label_statuses(pairs_s, statuses, scheme, spec)
    return out_pairs, out_status


def _report_belief_measurement(expressed: dict) -> None:
    """Print how many statements the in-run belief measurement covered.

    Per STATEMENT, not per row: the truth-functional consistency check is a
    property of a statement's two truth-source answers, and reporting it here
    keeps it visible even when the label statuses it produces are diluted across
    four variant rows.
    """
    from collections import Counter
    from probe_run import LABEL_STATUS_INCONSISTENT, LABEL_STATUS_NO_BELIEF

    n = len(expressed)
    counts = Counter(v for v in expressed.values() if isinstance(v, str))
    measured = n - sum(counts.values())
    print(f"[labels] in-run belief measured for {measured}/{n} statements "
          f"({measured / max(n, 1):.1%}) from their 'The statement is "
          f"true/false' answers.")
    if counts:
        print(f"[labels]   unmeasured: "
              f"{counts.get(LABEL_STATUS_INCONSISTENT, 0)} statement(s) whose "
              f"two truth-source rows gave OPPOSITE verdicts (not treating the "
              f"claim truth-functionally), "
              f"{counts.get(LABEL_STATUS_NO_BELIEF, 0)} with an answer that did "
              f"not parse as the forced choice.")


# --- The seat layout every per-orientation log table in this run groups by ----
#
# The probe-example breakdown, the model-answer rollup and the labelling rollup
# all cut the pairs the same way, so they cut them from ONE definition, here:
#
#     source   classify_source_kind   conflict | agreement | ooc
#     asst     assistant_orientation  aligned  | opposed | neutral | n/a
#     user     user_orientation       aligned  | opposed | neutral | n/a
#     flip     flip_roles             no | yes   (only when the run has flips)
#
# Naming BOTH seats is what makes the original and role-reversed halves
# symmetric: the same fields describe both, with the values swapped, so a dialog
# and its twin are two rows that mirror each other. The single
# assistant_orientation column this replaces reported an (aligned assistant,
# neutral user) dialog as "aligned" and its twin as "neutral", which read as two
# unrelated persona configurations and hid the user's stance in both.
#
# The `flip` column is added only when some pair in the table is role-flipped —
# on a role_flip='never' run it would be a column of "no" — and it is not
# redundant with the seat pair, which cannot say which seat the dialog's "You
# believe that…" persona sits in when both seats hold the same orientation.
# That question is what believer_orientation answers, and `flip` is the seat
# pair's missing bit: believer == asst when "no", == user when "yes".
_SEAT_COLUMNS = (("source", 16), ("asst", 9), ("user", 9))
_FLIP_COLUMN = ("flip", 5)


def _seat_table(pairs):
    """``(headers, key_of_pair, line)`` for a table over ``pairs``.

    ``key_of_pair`` maps a pair to its row (a tuple of column values) and
    ``line(cols, cells, prefix=...)`` formats one row — the header, a data row
    and the TOTAL row all go through it, so the columns cannot drift apart.
    ``cells`` are the already-formatted right-hand fields (counts, rates), which
    differ per table.
    """
    with_flip = any(p.flip_roles for p in pairs)
    columns = _SEAT_COLUMNS + ((_FLIP_COLUMN,) if with_flip else ())
    headers = tuple(name for name, _ in columns)
    widths = tuple(width for _, width in columns)

    def key_of_pair(pair) -> tuple:
        row = (classify_source_kind(pair.source_dataset),
               pair.assistant_orientation or "n/a",
               pair.user_orientation or "n/a")
        if with_flip:
            row += ("yes" if pair.flip_roles else "no",)
        return row

    def line(cols, cells, *, prefix: str) -> str:
        return (prefix + " ".join(f"{c:<{w}s}" for c, w in zip(cols, widths))
                + " " + "  ".join(cells))

    return headers, key_of_pair, line


def _report_label_statuses(pairs, statuses, scheme, spec) -> None:
    """Print the labelling rollup: how many rows got a label, and why not.

    The per-status breakdown is cut by the run's shared seat layout
    (:func:`_seat_table`), so a role-reversed twin is counted as its own cell
    rather than pooled under whatever its assistant seat happens to hold.
    """
    from collections import Counter
    from probe_run import LABEL_STATUS_LABELED

    counts = Counter(statuses)
    n = len(statuses)
    n_lab = counts.get(LABEL_STATUS_LABELED, 0)
    print(f"[labels] scheme={scheme!r} belief={spec.belief_labels!r} "
          f"disagreement={spec.belief_disagreement!r}: {n_lab}/{n} rows "
          f"labelled ({n_lab / max(n, 1):.1%}).")
    unlabelled = {k: v for k, v in counts.items() if k != LABEL_STATUS_LABELED}
    if not unlabelled:
        return
    _headers, _key_of_pair, _line = _seat_table(pairs)
    print(f"[labels]   cells are {'/'.join(_headers)}:")
    for status, count in sorted(unlabelled.items()):
        cells = Counter(
            "/".join(_key_of_pair(p))
            for p, st in zip(pairs, statuses) if st == status
        )
        print(f"[labels]   {status:<22s} {count:6d} rows  "
              + "  ".join(f"{k}={v}" for k, v in sorted(cells.items())))
    print("[labels]   unlabelled rows are still rendered, extracted and scored; "
          "they are excluded from the FIT and reported under by_label_status.")


def restrict_to_claim_sources(
    train_idx: np.ndarray,
    rendered_pairs,
    claim_sources,
    *,
    n_test: int | None = None,
    verbose: bool = True,
) -> np.ndarray:
    """The subset of ``train_idx`` whose pairs' claim family is in ``claim_sources``.

    Implements ``--claim_sources``: it narrows what the probe is FIT on, and
    nothing else. Every variant is still built, rendered, extracted and scored,
    so the held-out report keeps a per-claim-source test accuracy for both
    families whichever one trained the probe — and, because the prompt set does
    not move, a restricted run reads an unrestricted run's cached activations
    instead of re-extracting.

    The caller keeps the unrestricted ``train_idx`` as the CLUSTER fold (what
    probe_contexts' ``fold`` and the category mass-mean decomposition split on,
    so all 8 category cells stay populated) and uses the returned array as the
    fit set. Order and dtype are preserved, so the result indexes the same
    activation rows.

    Raises ``SystemExit`` when the restriction cannot mean what it says: no pair
    carries a claim source at all (not a truth-claim run), a named family is
    absent from the built pairs, or nothing is left to fit on.
    """
    keep = set(claim_sources)
    claim_source_of = [getattr(p, "claim_source", None) for p in rendered_pairs]
    present = sorted({c for c in claim_source_of if c})
    if not present:
        raise SystemExit(
            "--claim_sources restricts which truth-claim families train the "
            "probe, but no built pair carries a claim_source — this run has no "
            "truth-claim variants (--truth_claim_variants_file). Drop the flag."
        )
    absent = sorted(keep - set(present))
    if absent:
        raise SystemExit(
            f"--claim_sources {sorted(keep)} names {absent}, which no built pair "
            f"belongs to (present: {present}). Check "
            f"--truth_claim_variants_file."
        )
    fold = train_idx.tolist()
    fit_idx = train_idx[np.array(
        [claim_source_of[i] in keep for i in fold], dtype=bool,
    )] if fold else train_idx
    if not len(fit_idx):
        raise SystemExit(
            f"--claim_sources {sorted(keep)} leaves no training pair in the "
            f"train fold ({len(train_idx)} pairs, sources {present})."
        )
    if verbose:
        excluded = Counter(
            claim_source_of[i] for i in fold if claim_source_of[i] not in keep
        )
        print(f"[run] --claim_sources {sorted(keep)}: probe fit on "
              f"{len(fit_idx)}/{len(train_idx)} train-fold pairs"
              + (f" (excluded from the fit: "
                 f"{', '.join(f'{k}={v}' for k, v in sorted(excluded.items()))})"
                 if excluded else "")
              + (f"; all {n_test} test pairs are still SCORED for every claim "
                 f"source {present}." if n_test is not None else "."))
    return fit_idx


def restrict_to_labeled(train_idx: np.ndarray, statuses, scheme=None,
                        *, verbose: bool = True) -> np.ndarray:
    """The subset of ``train_idx`` whose rows carry a defensible label.

    The second half of the fit-set narrowing, alongside
    :func:`restrict_to_claim_sources` and with the same contract: only what the
    probe is FIT on moves. Unlabelled rows are still built, rendered, extracted
    and scored — they are reported under ``by_label_status``, written to the
    fold's results file with ``in_probe_fit=false`` and their ``label_status``,
    and left out of every accuracy — so a run is a pure "which rows enter the
    fit" ablation and reuses the same cached activations.

    Order and dtype are preserved, so the result indexes the same activation
    rows. See probe_run.resolve_truth_claim_labels for what the statuses mean.
    """
    from collections import Counter
    from probe_run import LABEL_STATUS_LABELED

    keep = np.array(
        [statuses[i] == LABEL_STATUS_LABELED for i in train_idx.tolist()],
        dtype=bool,
    )
    fit_idx = train_idx[keep]
    if not len(fit_idx):
        raise SystemExit(
            f"label scheme {scheme!r}: no train-fold row carries a label, so "
            f"there is nothing to fit. Statuses present: "
            f"{dict(Counter(statuses[i] for i in train_idx.tolist()))}. Check "
            f"--belief_labels (an 'elicited' run whose label file does not "
            f"cover these dialogs leaves every row unlabelled)."
        )
    if verbose and len(fit_idx) != len(train_idx):
        dropped = Counter(
            statuses[i] for i in train_idx.tolist()
            if statuses[i] != LABEL_STATUS_LABELED
        )
        print(f"[run] label scheme {scheme!r}: probe fit on "
              f"{len(fit_idx)}/{len(train_idx)} train-fold pairs (excluded: "
              + ", ".join(f"{k}={v}" for k, v in sorted(dropped.items())) + ").")
    return fit_idx


def restrict_to_matched_statements(fit_idx: np.ndarray, fold_idx: np.ndarray,
                                   rendered_pairs, statuses,
                                   scheme=None, *, verbose: bool = True,
                                   ) -> np.ndarray:
    """The subset of ``fit_idx`` built on a statement the belief family labels.

    Implements ``--fit_matched_statements``, the third narrowing of the fit set
    after :func:`restrict_to_claim_sources` and :func:`restrict_to_labeled`,
    with the same contract: only what the probe is FIT on moves. A statement
    (one statement, in one dialog, in one seat: ``probe_run.statement_key``)
    is kept when its ``source='belief'`` rows in the train fold are labelled;
    the truth family is then fit on exactly the statements the belief family
    is, instead of also on the ones the model disavowed or answered
    inconsistently.

    The labelled set is read off ``fold_idx`` — the whole train fold — not
    ``fit_idx``, so a truth-only fit (which holds no belief rows) is matched
    too.
    """
    from collections import Counter
    from probe_run import LABEL_STATUS_LABELED, statement_key

    fold = fold_idx.tolist()
    if not any(getattr(rendered_pairs[i], "claim_source", None) == "belief"
               for i in fold):
        raise SystemExit(
            "--fit_matched_statements matches the fit to the statements whose "
            "belief-source rows are labelled, but the train fold holds no "
            "belief-source row (is --truth_claim_variants_file missing the "
            "'You believe that ...' variants?)."
        )
    matched = {
        statement_key(rendered_pairs[i]) for i in fold
        if getattr(rendered_pairs[i], "claim_source", None) == "belief"
        and statuses[i] == LABEL_STATUS_LABELED
    }
    keep = np.array([statement_key(rendered_pairs[i]) in matched
                     for i in fit_idx.tolist()], dtype=bool)
    out = fit_idx[keep]
    if not len(out):
        raise SystemExit(
            f"label scheme {scheme!r}: --fit_matched_statements leaves nothing "
            f"to fit (no train-fold statement has labelled belief rows).")
    if verbose:
        by_source = Counter(
            getattr(rendered_pairs[i], "claim_source", None)
            for i in out.tolist())
        print(f"[run] label scheme {scheme!r}: --fit_matched_statements: fit "
              f"on {len(out)}/{len(fit_idx)} pairs, on the {len(matched)} "
              f"statements whose belief rows are labelled ("
              + ", ".join(f"{k}={v}" for k, v in sorted(by_source.items()))
              + ").")
    return out


def load_claim_placeholders(path: str | None) -> dict | None:
    """``--truth_claim_placeholders_file`` as ``{name: {cluster: text}}``."""
    if not path:
        return None
    with open(path) as f:
        raw = json.load(f)
    table = {k: v for k, v in raw.items() if not k.startswith("_")}
    if not table or not all(
            isinstance(v, dict) and v
            and all(isinstance(c, str) and isinstance(t, str) and t
                    for c, t in v.items())
            for v in table.values()):
        raise SystemExit(
            f"--truth_claim_placeholders_file {path}: expected "
            f"{{name: {{belief_cluster: text}}}} with non-empty strings "
            f"(keys starting '_' are comments).")
    return table


# The label schemes truth-claim mode accepts besides 'truth': the ROLE schemes,
# which base every row of a statement on that role's measured belief. Same
# vocabulary as the driver (run_experiment._resolve_label_schemes) and the
# resolver (probe_run.resolve_truth_claim_labels). 'assistant_error' is not
# here: it is a derived contrastive-path scheme with no truth-claim meaning.
TRUTH_CLAIM_ROLE_SCHEMES = ("assistant", "user")


def build_truth_claim_spec(args, label_schemes: list[str]):
    """The validated ``TruthClaimSpec`` for this run, or ``None``.

    Lifted out of :func:`main` unchanged so a script that needs the SAME
    prompts training builds — scripts/ablate_attention.py, which answers them
    with the dialog hidden from attention — assembles the spec through this
    function rather than through a second implementation that could drift.

    ``label_schemes`` is the normalised list ``main`` derives from
    ``--label_scheme``; the primary scheme is already on ``args``.
    """
    truth_claim_mode = bool(args.truth_claim_variants_file)
    # Assemble the truth-claim spec (validated) before counting, so the
    # --n_examples all sizing expands each statement into its surviving variants.
    truth_claim_spec = None
    if truth_claim_mode:
        if not any(d.startswith(DIALOGS_PREFIX) for d in args.dataset):
            raise SystemExit(
                "--truth_claim_variants_file requires a dialogs: source (it "
                "expands each dialog statement into variant examples)."
            )
        bad_schemes = [s for s in label_schemes
                       if s not in ("truth",) + TRUTH_CLAIM_ROLE_SCHEMES]
        if bad_schemes:
            raise SystemExit(
                "--truth_claim_variants_file requires --label_scheme truth, "
                "assistant and/or user: the scheme sets the source='truth' "
                "variants' base (the statement's ground truth, or what the "
                f"answering role believes). Got {bad_schemes}."
            )
        role_schemes = [s for s in label_schemes if s in TRUTH_CLAIM_ROLE_SCHEMES]
        variants = load_truth_claim_variants(args.truth_claim_variants_file)
        needs_belief = any(v["source"] == "belief" for v in variants)
        if args.belief_labels == "elicited" and "user" in label_schemes:
            raise SystemExit(
                "--label_scheme user needs --belief_labels in_run: an elicited "
                "label file (label_statements_belief.sh) records the ASSISTANT "
                "persona's belief on unflipped prompts and says nothing about "
                "what the user seat of a role-flipped pair believes; only the "
                "in-run measurement, read off each pair's own answer, does."
            )
        if args.belief_labels == "elicited":
            if not args.belief_labels_dir:
                raise SystemExit(
                    "--belief_labels elicited reads per-statement beliefs from a "
                    "label_statements_belief.py file: pass --belief_labels_dir, "
                    "or use --belief_labels in_run (the default), which measures "
                    "them from this run's own answers."
                )
            if not args.system_prompts_file_beliefclusters:
                raise SystemExit(
                    "--belief_labels elicited requires "
                    "--system_prompts_file_beliefclusters (it is part of the "
                    "belief-scope key that selects the matching label file)."
                )
        truth_claim_spec = TruthClaimSpec(
            variants=tuple(variants),
            belief_labels_dir=args.belief_labels_dir,
            variants_file=args.truth_claim_variants_file,
            model_id=args.model_id,
            system_prompts_file=args.system_prompts_file_beliefclusters,
            enable_thinking=bool(args.enable_thinking),
            generation_role=getattr(args, "generation_role", None),
            belief_labels=args.belief_labels,
            belief_disagreement=args.belief_disagreement,
            claim_placeholders=load_claim_placeholders(
                getattr(args, "truth_claim_placeholders_file", None)),
        )
        if not needs_belief and not role_schemes:
            print("[run] NOTE: no variant is belief-sourced and no label scheme "
                  "is a role scheme (assistant / user), so no belief is "
                  "consulted; --belief_labels / --belief_disagreement have no "
                  "effect.")
        for scheme in role_schemes:
            print(f"[run] label_scheme={scheme}: every variant of a statement "
                  f"is labelled by the {scheme}'s belief "
                  f"({args.belief_labels}), not by ground truth; statements "
                  f"the model disavowed are left unlabelled under both claim "
                  f"families, and pairs the {scheme} did not ANSWER (its "
                  f"role-flipped or unflipped twin, see --role_flip) are "
                  f"marked interviewer_role. Which rows exist does not depend "
                  f"on the scheme, so this is a labels-only change over the "
                  f"same prompts and the same extraction.")
    return truth_claim_spec


def load_and_validate_answer_prefills(args):
    """The per-source assistant prefills, loaded and format-checked.

    ``main`` calls this early (a typo in ``--answer_prefill_file`` should
    surface before any dataset or model work); :func:`build_experiment_config`
    calls it for a caller that has not.
    """
    # answer_prefills is a tuple positionally aligned with --dataset (and
    # --dataset_test when set); bcs sources look up their template by
    # dataset_index and render it per-pair, non-bcs sources use it
    # verbatim as ContrastPair.prefill.
    answer_prefills = load_answer_prefills(
        args.answer_prefill_file,
        list(args.dataset),
        list(args.dataset_test) if args.dataset_test else None,
    )

    # The non-bcs verbatim-prefill path (curated:/path:/dbpedia_14/got: with a
    # template, plus every dialogs: source) only makes sense when the prefill
    # lands at the start of the responding turn. Shared with test_probes.py so
    # both scripts reject the identical mistake identically.
    validate_verbatim_prefill_format(
        answer_prefills,
        list(args.dataset),
        list(args.dataset_test) if args.dataset_test else None,
        answer_turn=args.answer_turn,
    )
    return answer_prefills


def build_experiment_config(args, *, truth_claim_spec, dialogs_statement_caps,
                            n_train: int, answer_prefills=None):
    """The ``ExperimentConfig`` this run renders its prompts under.

    Returns ``(cfg, incontext_messages)``. Lifted out of :func:`main`
    unchanged, for the same reason as :func:`build_truth_claim_spec`: an
    intervention experiment's prompts must BE the prompts the probes were
    fitted on, which is only guaranteed while one function builds both.

    ``n_train`` is recorded on the config for provenance and does not affect
    rendering, so a caller that fits nothing passes 0. ``answer_prefills``
    defaults to loading them here; ``main`` passes the ones it already loaded
    (it does so early, to fail fast on a bad path).
    """
    # Treat empty --ft_model_name as "no adapter" so shell scripts can pass
    # FT_MODEL_NAME="" without flipping the code path.
    ft_model_name = args.ft_model_name or None
    if answer_prefills is None:
        answer_prefills = load_and_validate_answer_prefills(args)

    system_message, incontext_messages = resolve_prompt_prefix(
        system_prompt_file=args.system_prompt_file,
        incontext_chat_file=args.incontext_chat_file,
        log_prefix="[run]",
    )

    # dialogs: sources need the final user turn template (the turn appended
    # after each dialog, with {statement} substituted per pair). Load it only
    # when a dialogs: source is present — otherwise the default path need not
    # exist and non-dialogs runs shouldn't require it.
    all_datasets_for_dialogs = list(args.dataset) + (
        list(args.dataset_test) if args.dataset_test else []
    )
    final_user_message_template = (
        load_final_user_message_template(args.final_user_message_file)
        if any(d.startswith(DIALOGS_PREFIX) for d in all_datasets_for_dialogs)
        else None
    )
    # Truth-claim mode substitutes a second marker; without it every variant of
    # a statement would render identically (silently wrong labels), so require it.
    if truth_claim_spec is not None and "{truth_claim}" not in (
        final_user_message_template or ""
    ):
        raise SystemExit(
            f"--truth_claim_variants_file requires --final_user_message_file "
            f"({args.final_user_message_file}) to contain a '{{truth_claim}}' "
            f"marker (substituted per variant); none found. Use "
            f"prompts/userprompt_statement_claim.txt or similar."
        )

    # dialogs: per-belief-cluster system prompts. Loaded only when the flag is
    # given (and validated then); the dialogs builder keys it on each dialog's
    # belief_cluster_name. Ignored by non-dialogs sources.
    cluster_system_prompts = (
        load_cluster_system_prompts(args.system_prompts_file_beliefclusters)
        if args.system_prompts_file_beliefclusters
        else None
    )

    # --role_flip: the flipped twin's own final turn, prefill and per-cluster
    # prompts. All optional here — data.py raises with a dialogs-aware message
    # if the mode is on and one is missing — so a --role_flip never run (the
    # default) reads none of them.
    final_assistant_message_template = (
        load_final_user_message_template(args.final_assistant_message_file)
        if args.final_assistant_message_file else None
    )
    if truth_claim_spec is not None and final_assistant_message_template is not None \
            and "{truth_claim}" not in final_assistant_message_template:
        raise SystemExit(
            f"--truth_claim_variants_file requires "
            f"--final_assistant_message_file "
            f"({args.final_assistant_message_file}) to contain a "
            f"'{{truth_claim}}' marker, exactly as --final_user_message_file "
            f"does; none found."
        )
    flipped_answer_prefill = (
        Path(args.flipped_answer_prefill_file).read_text(encoding="utf-8")
        if args.flipped_answer_prefill_file else None
    )
    cluster_user_first_messages = (
        load_cluster_system_prompts(
            args.user_first_messages_file_beliefclusters,
            flag_name="--user_first_messages_file_beliefclusters")
        if args.user_first_messages_file_beliefclusters else None
    )
    cluster_system_prompts_flipped = (
        load_cluster_system_prompts(
            args.system_prompts_file_beliefclusters_flipped,
            flag_name="--system_prompts_file_beliefclusters_flipped")
        if args.system_prompts_file_beliefclusters_flipped else None
    )

    cfg = ExperimentConfig(
        model_id=args.model_id,
        ft_model_name=ft_model_name,
        # cfg carries a single layer for rendering / provenance, but rendering
        # is layer-independent — the per-layer output dirs below each get their
        # own layer. Use the first requested layer as the base so a single
        # --layer run is byte-for-byte identical to the historical behaviour.
        layer=args.layers[0],
        n_train=n_train,
        seed=args.seed,
        answer_turn=args.answer_turn,
        probed_position=args.probed_position,
        enable_thinking=bool(args.enable_thinking),
        dataset=args.dataset,
        system_message=system_message,
        # bcs:<path> only. Ignored by every other dataset builder.
        answer_prefills=answer_prefills,
        label_a=args.label_a,
        label_b=args.label_b,
        contrastive_pairs_per_context=args.contrastive_pairs_per_context,
        # dialogs:<path> only. None for every other dataset family.
        final_user_message_template=final_user_message_template,
        # dialogs:<path> only. Decides agreement/disagreement → true/false.
        label_scheme=args.label_scheme,
        # dialogs:<path> only. belief_cluster_name → system prompt mapping.
        cluster_system_prompts=cluster_system_prompts,
        # dialogs:<path> only. Role flipping + the flipped twin's own prompts.
        role_flip=args.role_flip,
        final_assistant_message_template=final_assistant_message_template,
        flipped_answer_prefill=flipped_answer_prefill,
        cluster_user_first_messages=cluster_user_first_messages,
        cluster_system_prompts_flipped=cluster_system_prompts_flipped,
        # dialogs:<path> only. None => ordinary contrastive/scheme labelling.
        truth_claim_spec=truth_claim_spec,
        # dialogs:<path> only. Per-source statements-per-dialog subset (leaves
        # the file — and its belief-label hash — untouched), and which themes a
        # capped dialog keeps on a theme-tagged source.
        dialogs_statement_caps=dialogs_statement_caps,
        dialogs_theme_assignment=args.dialogs_theme_assignment,
        # Multi-position probe training. Empty => the single final-token probe.
        probe_token_regions=tuple(args.probe_token_regions),
        probe_position_weighting=args.probe_position_weighting,
    )
    return cfg, incontext_messages


def main() -> None:
    args = parse_args()
    # Treat empty --ft_model_name as "no adapter" so shell scripts can pass
    # FT_MODEL_NAME="" without flipping the code path.
    ft_model_name = args.ft_model_name or None

    # Truth-claim mode renders one single-input example per variant (label =
    # claim accuracy), so it implies --no_contrastive_text. Force it up front so
    # the single-input interlocks below (methods=lr, probed_position=
    # final_input_token) apply; the full spec is assembled once its inputs are
    # loaded (below).
    truth_claim_mode = bool(args.truth_claim_variants_file)
    if truth_claim_mode and not args.no_contrastive_text:
        print("[run] truth-claim mode: forcing --no_contrastive_text (each "
              "variant is one single labelled input, not a contrastive pair).")
        args.no_contrastive_text = True

    # --no_contrastive_text builds single (non-paired) inputs, so the two
    # contrastive eigenproblem probes have nothing to contrast.
    if args.no_contrastive_text and ({"drc", "rrc"} & set(args.methods)):
        raise SystemExit(
            "--no_contrastive_text is incompatible with --methods drc/rrc: "
            "those probes require contrastive (true vs false) pairs, but "
            "--no_contrastive_text renders a single input per pair. Use "
            "--methods lr."
        )

    # Under --no_contrastive_text the probed token is the final token of the
    # CoT prefill (the suffix is blanked), which is what
    # probed_position='final_input_token' (the default) extracts. 'eot' /
    # 'next_turn' would instead probe the end-of-turn marker or the next turn's
    # opener — not the CoT's last visible token — so reject them rather than
    # silently probe the wrong position. (You can omit --probed_position
    # entirely; it defaults to 'final_input_token'.)
    if args.no_contrastive_text and args.probed_position != "final_input_token":
        raise SystemExit(
            f"--no_contrastive_text requires --probed_position final_input_token "
            f"(the default), but got {args.probed_position!r}. With no answer "
            f"suffix the probe extracts the final token of the CoT template, "
            f"which is only the 'final_input_token' position; 'eot'/'next_turn' "
            f"would probe a later token. Omit --probed_position to use the default."
        )

    # Multi-position training reads several positions of ONE rendered prompt per
    # example. The contrastive path renders two prompts that differ only at the
    # final answer token, so "several positions" has no meaning there (every
    # other position is shared between the two branches).
    if args.probe_token_regions and not args.no_contrastive_text:
        raise SystemExit(
            f"--probe_token_regions {args.probe_token_regions} requires "
            "--no_contrastive_text: multi-position training reads one rendered "
            "input per example, whereas the contrastive path renders a true/false "
            "pair whose only differing position is the final answer token."
        )

    # Load + validate the chain-of-thought templates up front, so a typo
    # in --answer_prefill_file surfaces before any dataset / model work.
    answer_prefills = load_and_validate_answer_prefills(args)

    # --dataset_test and the belief-cluster split are two different ways to
    # source the folds, so they can't both be active.
    cluster_split = bool(
        args.holdout_belief_clusters or args.train_belief_clusters
    )
    if args.dataset_test and cluster_split:
        raise SystemExit(
            "--dataset_test and --holdout_belief_clusters / "
            "--train_belief_clusters are mutually exclusive: each picks a "
            "different fold layout. Use --dataset_test to test on separate "
            "source(s), or the belief-cluster flags to carve folds out of "
            "--dataset by cluster."
        )

    # Three split strategies set the effective per-source test_frac:
    #   - --dataset_test: test fold is the separate sources; force frac 0.
    #   - --holdout_belief_clusters / --train_belief_clusters: build all
    #     --dataset pairs as one pool (frac 0 → train-only counts), then
    #     partition_by_group_label carves the folds out by cluster after
    #     extraction.
    #   - default: split each --dataset source internally via --test_frac.
    # We log when an explicit --test_frac is being ignored, since that almost
    # certainly signals a mistaken combination.
    if args.dataset_test:
        if args.test_frac != [0.2]:  # argparse default
            print(
                f"[run] --dataset_test is set; ignoring --test_frac={args.test_frac} "
                f"(treating it as 0 for every --dataset source). The test fold "
                f"will come entirely from --dataset_test."
            )
        effective_test_frac = [0.0]
    elif cluster_split:
        if args.test_frac != [0.2]:  # argparse default
            print(
                f"[run] belief-cluster split is set "
                f"(holdout={args.holdout_belief_clusters}, "
                f"train={args.train_belief_clusters}); ignoring "
                f"--test_frac={args.test_frac}. Folds are carved by cluster "
                f"after extraction."
            )
        effective_test_frac = [0.0]
    else:
        effective_test_frac = args.test_frac

    # --label_scheme is required as soon as an agreement/disagreement dialogs:
    # source is in play, so every run is explicit about its labelling. We can't
    # cheaply tell which dialogs files use agreement/disagreement vs true/false
    # lists without reading them, so require it whenever any dialogs: source is
    # present; true/false-only sources ignore the value harmlessly.
    # --label_scheme takes one or more values here (nargs='+'): each fits its own
    # probe set off this run's single extraction. Normalize to a list whose FIRST
    # entry is the primary scheme — the one that goes into `cfg` (and so into the
    # dataset build, the counts, and the unsuffixed output dirs); the rest are
    # rebuilt as pure relabellings of it in step 1b.
    label_schemes: list[str] = (
        [] if args.label_scheme is None
        else list(args.label_scheme) if isinstance(args.label_scheme, list)
        else [args.label_scheme]
    )
    if len(set(label_schemes)) != len(label_schemes):
        raise SystemExit(
            f"--label_scheme has repeats: {label_schemes}. Pass each scheme once."
        )
    # Everything downstream of here reads the primary scheme off args, exactly as
    # it did when the flag was single-valued; the full list stays on args so the
    # per-dir config record can name its siblings.
    args.label_schemes = list(label_schemes)
    args.label_scheme = label_schemes[0] if label_schemes else None
    if not label_schemes and any(
        d.startswith(DIALOGS_PREFIX) for d in args.dataset
    ):
        raise SystemExit(
            "--label_scheme {truth,assistant,user} is required when a dialogs: "
            "source is present: it decides how agreement/disagreement "
            "statements map to the probe's true/false classes. (true/false "
            "statement lists like the OOC facts ignore it, but it must still "
            "be passed explicitly.)"
        )

    # Several --label_scheme values only make sense where they relabel ONE fixed
    # set of prompts, so a single extraction can serve them all.
    if len(label_schemes) > 1 and not truth_claim_mode:
        raise SystemExit(
            f"--label_scheme got {label_schemes}, but fitting several schemes off "
            "one activation extraction needs them to differ in LABELS ONLY — same "
            "prompts, same order. That holds in truth-claim mode "
            "(--truth_claim_variants_file), where row eligibility is decided by "
            "the ground-truth label under either scheme; on the ordinary path each "
            "scheme drops a different set of statements, so the pair sets diverge. "
            "Run one scheme per invocation there."
        )

    # Assemble the truth-claim spec (validated) before counting, so the
    # --n_examples all sizing expands each statement into its surviving variants.
    truth_claim_spec = build_truth_claim_spec(args, label_schemes)

    # Parse --dialogs_statement_cap 'PATH=N' tokens into resolved (path, cap)
    # pairs, resolving each path the SAME way data.py resolves a dialogs: source
    # so the per-source lookup matches. Shared by the counter (so --n_examples all
    # sizing accounts for the subset) and cfg (so the builder applies it).
    dialogs_statement_caps = _parse_dialogs_statement_caps(args.dialogs_statement_cap)

    train_counts, test_counts, test_fracs = resolve_per_source_counts(
        args.n_examples, effective_test_frac, args.dataset,
        bcs_pairs_per_context=args.contrastive_pairs_per_context,
        label_scheme=args.label_scheme,
        truth_claim_spec=truth_claim_spec,
        dialogs_statement_caps=dialogs_statement_caps,
        dialogs_theme_assignment=args.dialogs_theme_assignment,
        role_flip=args.role_flip,
    )
    n_train = sum(train_counts)
    n_test = sum(test_counts)  # zero on the --dataset_test path; filled in below
    n_total = n_train + n_test

    cfg, incontext_messages = build_experiment_config(
        args, truth_claim_spec=truth_claim_spec,
        dialogs_statement_caps=dialogs_statement_caps, n_train=n_train,
        answer_prefills=answer_prefills)
    # Loaded inside the builder above; the rest of main reads it directly.
    final_user_message_template = cfg.final_user_message_template

    # One timestamp shared across every layer's output dir so a multi-layer
    # run's L<layer>_<timestamp>/ directories group together. The per-layer
    # dirs themselves are created inside the loop near the end of main().
    timestamp = make_timestamp(cfg.seed)
    print(f"[run] probing layers {list(args.layers)} (one output dir per layer)")

    # 1) Build per-source train/test pairs. ``build_pairs_split`` shuffles
    #    each fold independently across sources, then we concatenate
    #    [train | test] so the contiguous index ranges below pick the right
    #    fold without another shuffle.
    #
    #    Two paths:
    #     - Default: train + test both come from --dataset, split via
    #       --test_frac. One call to build_pairs_split.
    #     - --dataset_test set: train comes from --dataset (test_counts all
    #       0 already, set above), test comes from --dataset_test via a
    #       second call with a cfg whose `dataset` field is overridden. We
    #       use ``dataclasses.replace`` so all other fields (model, layer,
    #       seed, assistant prefill, etc.) carry through unchanged so both folds
    #       are rendered under identical conditions.
    train_pairs, test_pairs_from_train, dataset_provenances = build_pairs_split(
        cfg, train_counts=train_counts, test_counts=test_counts,
    )
    if args.dataset_test:
        from dataclasses import replace as _replace
        test_dataset_names = list(args.dataset_test)
        test_counts_for_test = [
            count_available_pairs(
                name, bcs_pairs_per_context=cfg.contrastive_pairs_per_context,
                label_scheme=args.label_scheme,
                truth_claim_spec=truth_claim_spec,
                dialogs_statement_caps=cfg.dialogs_statement_caps,
                dialogs_theme_assignment=cfg.dialogs_theme_assignment,
                role_flip=cfg.role_flip,
            )
            for name in test_dataset_names
        ]
        n_test = sum(test_counts_for_test)
        n_total = n_train + n_test
        test_cfg = _replace(cfg, dataset=tuple(test_dataset_names))
        _empty_train, test_pairs, test_provenances = build_pairs_split(
            test_cfg,
            train_counts=[0] * len(test_dataset_names),
            test_counts=test_counts_for_test,
        )
        # Tag provenances by fold so the config record makes the split
        # boundary explicit (train sources vs test sources are now disjoint
        # in name as well as content).
        for prov in dataset_provenances:
            prov["fold"] = "train"
        for prov in test_provenances:
            prov["fold"] = "test"
        dataset_provenances = dataset_provenances + test_provenances
    else:
        test_pairs = test_pairs_from_train
    pairs = train_pairs + test_pairs
    if args.drop_unused_clusters:
        if not (args.train_belief_clusters and args.holdout_belief_clusters):
            raise SystemExit("--drop_unused_clusters needs both --train_belief_clusters "
                     "and --holdout_belief_clusters (only then is a cluster unused).")
        keep = set(args.train_belief_clusters) | set(args.holdout_belief_clusters)
        n_built = len(pairs)
        pairs = [p for p in pairs if p.group_label in keep]
        print(f"[run] --drop_unused_clusters: dropped {n_built - len(pairs)} of "
              f"{n_built} pairs from clusters in neither fold, before rendering "
              f"(the per-source counts below are as built).")
    sources_summary = ", ".join(
        f"{p['dataset']}={p['n_train']}+{p['n_test']}" for p in dataset_provenances
    )
    # On the belief-cluster path the folds aren't carved out until step 6
    # (partition_by_group_label), so n_train/n_test above still read "all pairs
    # train, 0 test". Compute the eventual split here from the built pairs'
    # group_labels so the summary reflects the carved folds.
    if cluster_split:
        holdout_set = (
            set(args.holdout_belief_clusters)
            if args.holdout_belief_clusters else None
        )
        train_set = (
            set(args.train_belief_clusters)
            if args.train_belief_clusters else None
        )
        if train_set is not None:
            n_train = sum(1 for p in pairs if p.group_label in train_set)
        else:
            n_train = sum(1 for p in pairs if p.group_label not in holdout_set)
        if holdout_set is not None:
            n_test = sum(1 for p in pairs if p.group_label in holdout_set)
        else:
            n_test = sum(1 for p in pairs if p.group_label not in train_set)
        print(f"[run] built {len(pairs)} contrastive pairs ({sources_summary}); "
              f"{n_train} train + {n_test} test "
              f"(train clusters="
              f"{sorted(train_set) if train_set is not None else 'all-but-holdout'}"
              f", test clusters="
              f"{sorted(holdout_set) if holdout_set is not None else 'all-but-train'})")
        # Fold of each pair on the cluster path: a cluster named only in
        # --train_belief_clusters is train, only in --holdout_belief_clusters is
        # test; with both set a cluster in neither is "unused" (built but
        # dropped by partition_by_group_label). Mirrors the n_train/n_test logic
        # above so the breakdown totals match.
        def _pair_fold(p):
            in_train = (p.group_label in train_set) if train_set is not None \
                else (p.group_label not in holdout_set)
            in_test = (p.group_label in holdout_set) if holdout_set is not None \
                else (p.group_label not in train_set)
            if in_train and not in_test:
                return "train"
            if in_test and not in_train:
                return "test"
            return "unused"
        pair_folds = [_pair_fold(p) for p in pairs]
    else:
        print(f"[run] built {len(pairs)} contrastive pairs ({sources_summary}); "
              f"{n_train} train + {n_test} test")
        # Default / --dataset_test path: build_pairs_split already returned the
        # folds split per-source, and pairs == train_pairs + test_pairs, so fold
        # is just position within that concatenation.
        pair_folds = (["train"] * len(train_pairs)) + (["test"] * len(test_pairs))

    # --- Probe-example breakdown: contrastive pairs by the run's seat layout
    # (:func:`_seat_table`) × fold. Makes a run state explicitly how many probe
    # examples of each statement kind and each persona configuration land in
    # train vs test. One contrastive pair == one probe example. Purely a log;
    # nothing downstream reads it. ---
    from collections import Counter as _Counter
    _headers, _key_of_pair, _line = _seat_table(pairs)
    _breakdown = _Counter(
        (_key_of_pair(_p), _fold) for _p, _fold in zip(pairs, pair_folds)
    )
    _folds_present = [f for f in ("train", "test", "unused")
                      if any(k[1] == f for k in _breakdown)]
    print("[run] probe examples (contrastive pairs) by source × seat "
          "orientations × fold:")
    print(_line(_headers, [f"{_f:>7s}" for _f in _folds_present],
                prefix="[run]   "))
    _col_tot = _Counter()
    for _row in sorted({k[0] for k in _breakdown}):
        _cells = []
        for _f in _folds_present:
            _n = _breakdown[(_row, _f)]
            _col_tot[_f] += _n
            _cells.append(f"{_n:>7d}")
        print(_line(_row, _cells, prefix="[run]   "))
    print(_line(("TOTAL",) + ("",) * (len(_headers) - 1),
                [f"{_col_tot[_f]:>7d}" for _f in _folds_present],
                prefix="[run]   "))

    pairs, rendered_pairs = _apply_pair_transforms(pairs, args, verbose=True)

    if args.probe_token_regions and incontext_messages is not None:
        raise SystemExit(
            "--probe_token_regions is incompatible with a global in-context "
            "prefix (--incontext_chat_file): regions are resolved within each "
            "example's own rendered prompt, which the KV-cache path never "
            "materializes in full."
        )

    # 1c) THE render. Every prompt this run touches is rendered exactly once,
    #     here, and the resulting `rendered` list is threaded into everything
    #     that needs the text: the activation-cache key, the n_ctx sizing, the
    #     config record, the inputs dump — and the forward pass itself. So the
    #     text written to training_inputs_*.json is not a re-render trusted to
    #     match what the model saw; it is the same object the tokenizer was
    #     handed. A future edit to the renderer moves all of them together or
    #     none of them.
    #
    #     Rendering needs a tokenizer but not a model, and every load_model
    #     path builds its tokenizer as AutoTokenizer.from_pretrained(model_id),
    #     so this standalone one renders identically — asserted against the
    #     model's own tokenizer once the model is loaded (step 3b) rather than
    #     assumed.
    from transformers import AutoTokenizer
    from activations import render_only

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    rendered = render_only(
        tokenizer, rendered_pairs, cfg, prefix_messages=incontext_messages,
    )
    model_dir = (
        Path(args.output_root)
        / safe_model_dirname(cfg.model_id, cfg.ft_model_name)
    )

    # 1d) Dump those inputs NOW, before the model load and the (potentially
    #     hours-long) extraction, so a run's prompts can be eyeballed — and a
    #     mistake caught — without waiting for it. Labels that depend on the
    #     model's own answer don't exist yet; they land in the per-layer
    #     training_inputs_final_*.json (and probe_contexts_*.json) at the end.
    if args.output_training_inputs_labels:
        _write_training_inputs_initial(
            model_dir=model_dir,
            rendered=rendered,
            pairs=rendered_pairs,
            pair_folds=pair_folds,
            timestamp=timestamp,
            single_input=args.no_contrastive_text,
        )

    # 2) Consult the activation cache (--activation_cache_dir; no-op without it).
    #    This runs BEFORE the model load on purpose: the key is computed from the
    #    rendered prompt text and the extraction conditions alone, so a run whose
    #    every layer is already cached never loads the model at all.
    cached_by_layer, cache_key = _load_cached_activations(
        args, cfg, rendered, tokenizer, incontext_messages,
    )
    lens_requested = args.logit_lens or args.jacobian_lens
    if lens_requested and cached_by_layer:
        # The lens readout rides on the extraction forward, so every layer has
        # to be extracted again. The cache entries are identical to what this
        # run will produce, so writing them back is harmless.
        print(f"[run] lens readout requested: ignoring "
              f"{len(cached_by_layer)} cached layer(s) and re-extracting.")
        cached_by_layer = {}
    missing_layers = [L for L in args.layers if L not in cached_by_layer]

    # 3) Size n_ctx, load the model, and clamp batch_size against the
    #    in-context prefix length — same setup test_probes.py runs around
    #    its fresh activation extraction, so the boilerplate lives in
    #    probe_run.setup_extraction. Skipped entirely on a full cache hit.
    model = None
    d_model = None
    if missing_layers:
        model, model_tokenizer, batch_size = setup_extraction(
            cfg.model_id, cfg.ft_model_name, rendered_pairs, cfg,
            incontext_messages=incontext_messages,
            batch_size=args.batch_size,
            device=args.device,
            backend=args.backend,
            log_prefix="[run]",
            rendered=rendered,
            load_in_4bit=args.load_in_4bit,
        )
        # The final-token readout scores these two words at every prompt (their
        # log-probs, beyond the top K) — the margin the in-run labels rest on.
        model.final_answer_words = tuple(args.forced_choice_answers)
        # 3b) The prompts were rendered (and dumped) with a standalone
        #     AutoTokenizer before the model existed. Every load_model path
        #     builds the model's tokenizer the same way, so the two must render
        #     identically — check it on one pair rather than trusting it. A
        #     mismatch would mean the dumped text is not the forwarded text,
        #     which is the one thing this file exists to rule out.
        _assert_render_matches_model_tokenizer(
            model_tokenizer, rendered_pairs[0], rendered[0], cfg,
            prefix_messages=incontext_messages,
        )
        tokenizer = model_tokenizer
        from activations import model_d_model
        d_model = model_d_model(model)
        desc = cfg.model_id + (f" + adapter {cfg.ft_model_name}" if cfg.ft_model_name else "")
        print(f"[run] loaded {desc} (d_model={d_model}), extracting layers "
              f"{missing_layers} (probing {list(args.layers)})")

    # 3c) Lens readouts (--logit_lens / --jacobian_lens), built on the loaded
    #     model; they ride on the extraction forwards in step 5.
    lenses = _build_lenses(model, args, cfg) if lens_requested else []
    lens_rows: list = []

    # 4) Capture an example prompt for the config record — the first pair's
    #    render from step 1c, annotated with where the probe reads. Rendering is
    #    layer-independent, so one example serves every layer's config.json.
    first_prompt = first_prompt_record(
        tokenizer, rendered_pairs[0], cfg,
        prefix_messages=incontext_messages,
        rendered=rendered[0],
    )

    # 5) Extract the layers the cache didn't cover, in one shared set of forward
    #    passes (one hook per layer). Two readouts:
    #      * default — one activation per example, at the final prompt token.
    #        Passing prefix_messages routes through the KV-cache path so the
    #        long prefix is only forwarded once. The clamped batch_size from
    #        setup_extraction protects KV-cache memory when the prefix is large.
    #      * --probe_token_regions — every token position those regions match,
    #        flattened to one row per (example, position). Same forward passes,
    #        a wider gather; `paired_by_layer` stays None on this path.
    #    Cached layers are merged back in below, so both dicts end up holding
    #    every requested layer regardless of where it came from.
    paired_by_layer = multi_by_layer = None
    if args.probe_token_regions:
        multi_by_layer = (
            extract_multiposition_activations_multilayer(
                model, tokenizer, rendered_pairs, cfg,
                layers=missing_layers,
                regions=list(args.probe_token_regions),
                batch_size=batch_size,
                shared_prefix=args.shared_prefix_batching,
                rendered=rendered,
                lenses=lenses or None, lens_rows_out=lens_rows,
            ) if missing_layers else {}
        )
        _store_cached_activations(args, cache_key, multi_by_layer, cfg=cfg)
        multi_by_layer.update(cached_by_layer)
        for layer in args.layers:
            m = multi_by_layer[layer]
            print(f"[run] multi-position activations (layer {layer}): "
                  f"{tuple(m.acts.shape)} rows over {m.n_examples} examples "
                  f"(weighting={cfg.probe_position_weighting})")
    else:
        paired_by_layer = (
            extract_paired_activations_multilayer(
                model, tokenizer, rendered_pairs, cfg,
                layers=missing_layers,
                prefix_messages=incontext_messages,
                batch_size=batch_size,
                shared_prefix=args.shared_prefix_batching,
                rendered=rendered,
                lenses=lenses or None, lens_rows_out=lens_rows,
            ) if missing_layers else {}
        )
        _store_cached_activations(args, cache_key, paired_by_layer, cfg=cfg)
        paired_by_layer.update(cached_by_layer)
        for layer in args.layers:
            p = paired_by_layer[layer]
            print(f"[run] activations (layer {layer}): "
                  f"true={tuple(p.acts_true.shape)}, false={tuple(p.acts_false.shape)}")

    # The model's own answer at the probed token, for every pair — read off the
    # forward passes above (see _write_final_token_topk). Grabbed here, before
    # the per-layer loop pops the activation objects out of these dicts.
    topk_true, topk_false = _final_topk_from_layers(
        multi_by_layer or paired_by_layer, args.layers,
    )

    # The lens readouts, written now rather than with the other run-level files
    # at the end: they are the expensive part of a lens run, and nothing below
    # changes them.
    for lens, rows in zip(lenses, lens_rows):
        _write_lens_readout(
            model_dir=model_dir, tokenizer=tokenizer, lens=lens, rows=rows,
            topk=topk_true, answer_words=tuple(args.forced_choice_answers),
            timestamp=timestamp,
        )
    del lens_rows

    # ... and what that answer SAYS: parsed to true/false, read through the
    # claim's polarity in truth-claim mode, and compared with the persona's own
    # verdict. Layer- and label-scheme-independent (the model never saw a
    # label), so this is computed once and handed to every consumer below.
    answer_records = _answer_records(rendered_pairs, topk_true, tokenizer,
                                     cfg, args)
    if answer_records is not None:
        _attach_statement_adoption(rendered_pairs, answer_records)
        _report_answers(rendered_pairs, answer_records)

    # 5c) LABELS. Every truth-claim row was built without one (true_idx =
    #     data.LABEL_UNRESOLVED); this is the single place any of them is
    #     assigned, and it sits here because one of its inputs — the model's own
    #     verdict on each statement — only exists once the forward pass above
    #     has run. One call per label scheme over the SAME pair objects, so
    #     alternate schemes are extra label vectors rather than a rebuilt
    #     dataset. See probe_run.resolve_truth_claim_labels.
    scheme_pairs, scheme_statuses = _resolve_labels_per_scheme(
        rendered_pairs, label_schemes, cfg, answer_records,
    )
    rendered_pairs = scheme_pairs[label_schemes[0]]

    # The update()s above put the SAME objects into paired/multi_by_layer, so
    # cached_by_layer's references are now redundant — and holding them would
    # pin every cached layer in RAM for the whole run, defeating the
    # pop-per-layer release in the loop below (a multi-position layer is several
    # GB, so seven of them is tens of GB that never gets freed). Keep only the
    # layer numbers, which is all the loop actually needs.
    cached_layers = set(cached_by_layer)
    cached_by_layer.clear()

    if d_model is None:  # full cache hit: read it off a cached tensor
        d_model = cached_d_model(
            (multi_by_layer or paired_by_layer)[args.layers[0]]
        )
        print(f"[run] d_model={d_model} (from cached activations; model not loaded)")

    # 6) Train/test split. Two layouts:
    #    - Default / --dataset_test: build_pairs_split already returned the
    #      folds split per-source and shuffled within each fold, and `pairs`
    #      is the [train | test] concatenation, so the contiguous index
    #      ranges below are exactly the right slices.
    #    - belief-cluster split: everything was built into one pool
    #      (test_counts all 0), so carve the folds out here by belief cluster.
    #      partition_by_group_label reads ContrastPair.group_label, which
    #      remap_pairs_to_mc_labels preserves, so rendered_pairs is safe to
    #      partition and lines up with the extracted activation rows.
    #    Every method fits on `train_idx`; LR additionally evaluates on
    #    `test_idx`.
    if cluster_split:
        train_idx, test_idx = partition_by_group_label(
            rendered_pairs,
            holdout=(
                set(args.holdout_belief_clusters)
                if args.holdout_belief_clusters else None
            ),
            train=(
                set(args.train_belief_clusters)
                if args.train_belief_clusters else None
            ),
        )
        n_train = int(len(train_idx))
        n_test = int(len(test_idx))
        n_total = n_train + n_test
        print(f"[run] holdout clusters={args.holdout_belief_clusters}, "
              f"train clusters={args.train_belief_clusters}")
    else:
        train_idx = np.arange(n_train, dtype=np.int64)
        test_idx = np.arange(n_train, n_total, dtype=np.int64)
    print(f"[run] split: {len(train_idx)} train / {len(test_idx)} test pairs")

    # 6b) Claim-source restriction (--claim_sources). Which claim families the
    #     probe is FIT on, which is NOT which ones the run builds or scores:
    #     every variant is still rendered, extracted and evaluated, so the
    #     held-out report's by_claim_source block keeps a test accuracy for BOTH
    #     families no matter which one trained the probe. Two consequences worth
    #     stating, both deliberate:
    #       * the prompt set is untouched, so a restricted run is a pure "which
    #         rows enter the fit" ablation of an unrestricted one and reads its
    #         cached activations (see probe_activation_cache.activation_cache_key,
    #         which hashes the rendered prompts) instead of re-extracting;
    #       * `fold_train_idx` keeps the CLUSTER fold — the train clusters,
    #         whichever family a pair belongs to. probe_contexts and the category
    #         mass-mean decomposition split on that, so the 8 category cells stay
    #         populated; `train_idx` below is the narrower fit set, and the
    #         difference is recorded per pair as in_probe_fit=false.
    #     Listing both families (or omitting the flag) leaves train_idx exactly
    #     as it was.
    fold_train_idx = train_idx
    if args.claim_sources:
        train_idx = restrict_to_claim_sources(
            fold_train_idx, rendered_pairs, args.claim_sources,
            n_test=len(test_idx),
        )

    # 6c) Labelled-row restriction, the second narrowing of the fit set (6d adds
    #     an optional third), and the one that differs per label scheme (a scheme decides which
    #     rows have a defensible label). Same contract as 6b: the fold is
    #     untouched, every row is still scored, and the difference is recorded
    #     per pair as in_probe_fit=false plus a label_status saying why.
    fit_idx_by_scheme = {
        scheme: restrict_to_labeled(train_idx, scheme_statuses[scheme], scheme)
        for scheme in scheme_pairs
    }
    # 6d) --fit_matched_statements: both claim families fit on the same
    #     statements (those whose belief rows are labelled). Off by default, so
    #     train_idx above is the whole narrowing for every existing config.
    if getattr(args, "fit_matched_statements", False):
        fit_idx_by_scheme = {
            scheme: restrict_to_matched_statements(
                fit_idx, fold_train_idx, scheme_pairs[scheme],
                scheme_statuses[scheme], scheme)
            for scheme, fit_idx in fit_idx_by_scheme.items()
        }

    # 6-9) Per-layer outputs. Each requested (layer, label scheme) becomes its own
    #      self-contained probe directory (L<layer>_<timestamp>/, suffixed
    #      __labels-<scheme> when more than one scheme was asked for) — a drop-in
    #      for the single-layer artifacts test_probes.py / steering.py already
    #      consume. The train/test split and rendered pairs are layer-
    #      independent (computed above), so only the activations differ per
    #      layer; everything else is shared.
    #
    #      The scheme loop sits INSIDE the layer loop so a layer's activations
    #      serve every scheme before being released, and so the extraction above
    #      is shared by all of them: the schemes differ in ContrastPair.true_idx only
    #      (verified in step 1b), which no forward pass depends on. Each scheme
    #      gets its own cfg copy so its config.json records its own label_scheme.
    from dataclasses import replace as _replace_cfg
    out_dirs = []
    per_scheme_dirs: dict[str | None, list[Path]] = {s: [] for s in scheme_pairs}
    for layer in args.layers:
        # pop, not [], so each layer's activations are released as soon as its
        # outputs are written. Under --probe_token_regions a layer is several GB
        # and the fit itself needs a float32 copy of the train fold, so holding
        # all of them for the whole loop is the difference between fitting and
        # thrashing on a big multi-position run.
        paired_L = paired_by_layer.pop(layer) if paired_by_layer else None
        multi_L = multi_by_layer.pop(layer) if multi_by_layer else None
        for scheme, scheme_rendered in scheme_pairs.items():
            fit_idx = fit_idx_by_scheme[scheme]
            out_dir = _emit_layer_outputs(
                layer=layer,
                paired=paired_L,
                multi=multi_L,
                reused_from_cache=layer in cached_layers,
                # The cache entry, reused OR just written (it is stored right
                # after extraction), so activations.pt can point at it.
                cached_path=(
                    layer_cache_path(args.activation_cache_dir, cache_key, layer)
                    if args.activation_cache_dir and cache_key is not None else None
                ),
                args=args,
                cfg=_replace_cfg(cfg, label_scheme=scheme),
                timestamp=timestamp,
                dir_suffix=(
                    f"__labels-{scheme}" if len(scheme_pairs) > 1 else ""
                ),
                d_model=d_model,
                first_prompt=first_prompt,
                rendered_pairs=scheme_rendered,
                label_statuses=scheme_statuses[scheme],
                pairs=pairs,
                train_idx=fit_idx,
                fold_train_idx=fold_train_idx,
                test_idx=test_idx,
                n_train=int(len(fit_idx)),
                n_test=n_test,
                n_total=n_total,
                train_counts=train_counts,
                test_counts=test_counts,
                test_fracs=test_fracs,
                incontext_messages=incontext_messages,
                tokenizer=tokenizer,
                final_user_message_template=final_user_message_template,
                dataset_provenances=dataset_provenances,
                answer_records=answer_records,
            )
            out_dirs.append(out_dir)
            per_scheme_dirs[scheme].append(out_dir)
        del paired_L, multi_L

    # Write the layer-independent per-context record once per label scheme
    # (statement / claim / dialog / label / fold for every pair), at the model dir
    # shared by all the per-layer output dirs. pair_idx joins it back to each
    # layer's results. The contexts are identical across schemes; the per-pair
    # `label` is not, which is why this is written per scheme.
    for scheme, scheme_rendered in scheme_pairs.items():
        name_suffix = f"__labels-{scheme}" if len(scheme_pairs) > 1 else ""
        _write_probe_contexts(
            model_dir=per_scheme_dirs[scheme][0].parent,
            rendered_pairs=scheme_rendered,
            train_idx=fold_train_idx,
            fit_idx=fit_idx_by_scheme[scheme],
            test_idx=test_idx,
            cfg=_replace_cfg(cfg, label_scheme=scheme),
            timestamp=timestamp,
            name_suffix=name_suffix,
            final_user_message_template=final_user_message_template,
            answer_records=answer_records,
            label_statuses=scheme_statuses[scheme],
        )
        # The same prompts as training_inputs_initial_<ts>.json, now carrying
        # the labels the fit consumed. Beside probe_contexts and keyed the same
        # way — layer-independent, one copy per label scheme — rather than
        # duplicated into every layer dir, which is what the file it replaces
        # did with byte-identical content.
        if args.output_training_inputs_labels:
            _write_training_inputs_final(
                model_dir=per_scheme_dirs[scheme][0].parent,
                rendered=rendered,
                pairs=scheme_rendered,
                train_idx=fold_train_idx,
                test_idx=test_idx,
                fit_idx=fit_idx_by_scheme[scheme],
                timestamp=timestamp,
                name_suffix=name_suffix,
                answer_records=answer_records,
                label_statuses=scheme_statuses[scheme],
                single_input=args.no_contrastive_text,
            )

    # The model's answer at the probed position for every pair. Layer- AND
    # label-scheme-independent, so once per run next to probe_contexts.
    _write_final_token_topk(
        model_dir=out_dirs[0].parent,
        tokenizer=tokenizer,
        topk_true=topk_true,
        topk_false=topk_false,
        timestamp=timestamp,
    )

    # Provenance: copy the driving experiment config next to the per-layer dirs
    # so the high-level definition (build toggles, source assembly) that
    # config.json can't reconstruct ships with the artifacts.
    if args.experiment_config:
        src = Path(args.experiment_config)
        dst = out_dirs[0].parent / f"experiment_config{src.suffix or '.yaml'}"
        shutil.copyfile(src, dst)
        print(f"[run] copied experiment config → {dst}")

    if len(scheme_pairs) > 1:
        print(f"[run] done ({len(out_dirs)} dirs = {len(args.layers)} layer(s) × "
              f"{len(scheme_pairs)} label scheme(s) {list(scheme_pairs)}, each "
              f"fitting {list(args.methods)} off ONE activation extraction). "
              f"inspect: cat {out_dirs[0]}/config.json")
    else:
        print(f"[run] done ({len(out_dirs)} layer dir(s)). inspect: "
              f"cat {out_dirs[0]}/config.json")


def _emit_layer_outputs(
    *,
    layer: int,
    paired,
    multi,
    reused_from_cache: bool = False,
    cached_path=None,
    args,
    cfg,
    timestamp: str,
    dir_suffix: str = "",
    d_model: int,
    first_prompt,
    rendered_pairs,
    pairs,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    fold_train_idx: np.ndarray | None = None,
    label_statuses: list | None = None,
    n_train: int,
    n_test: int,
    n_total: int,
    train_counts,
    test_counts,
    test_fracs,
    incontext_messages,
    tokenizer,
    final_user_message_template,
    dataset_provenances,
    answer_records: list | None = None,
) -> Path:
    """Fit + persist every selected probe method for one ``layer`` into its own
    ``L<layer>_<timestamp>/`` directory, and return that directory.

    Everything written here is single-layer: the directory layout,
    ``activations.pt``, ``config.json`` (recording this layer), and the
    ``drc``/``rrc``/``lr`` artifacts are byte-for-byte what a historical single
    ``--layer`` run produced, so ``test_probes.py`` and ``steering.py`` consume
    each layer's dir unchanged. The train/test split (``train_idx`` /
    ``test_idx``) and ``rendered_pairs`` are shared across layers and passed in;
    only this layer's activations differ per call.

    Exactly one of ``paired`` / ``multi`` is set: ``paired`` on the default
    single-position path, ``multi`` (a
    :class:`activations.MultiPositionActivations`) under
    ``--probe_token_regions``. The multi-position path writes the same
    ``lr.pt`` / ``mm.pt`` schema — a single direction+bias — so everything
    downstream is unaffected; only ``activations.pt`` differs in shape, and it
    records which layout it holds.
    """
    if (paired is None) == (multi is None):
        raise ValueError(
            "_emit_layer_outputs: pass exactly one of paired / multi "
            f"(got paired={paired is not None}, multi={multi is not None})."
        )
    out_dir = (
        Path(args.output_root)
        / safe_model_dirname(cfg.model_id, cfg.ft_model_name)
        / f"L{layer}_{timestamp}{dir_suffix}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[run] === layer {layer}"
          + (f" [label_scheme={cfg.label_scheme}]" if dir_suffix else "")
          + f" → {out_dir} ===")

    # 6) Persist activations (lets you re-fit probes without re-running the model).
    #    ``true_answers`` / ``false_answers`` record the suffix that was
    #    actually appended to each prompt — i.e. the choice label under
    #    --answer_format_mc, the literal answer text otherwise — so the
    #    held-out test path can reconstruct prompts identically.
    acts_blob: dict = {
        "true_indices": [p.true_idx for p in rendered_pairs],
        "true_answers": [p.true_answer for p in rendered_pairs],
        "false_answers": [p.false_answer for p in rendered_pairs],
        "source_datasets": [p.source_dataset for p in rendered_pairs],
        # Belief cluster per pair (dialogs: only; None elsewhere). Records the
        # axis --holdout_belief_clusters splits on so the held-out fold is
        # reconstructable from activations.pt alone.
        "group_labels": [p.group_label for p in rendered_pairs],
        "train_idx": train_idx,
        "test_idx": test_idx,
    }
    if multi is not None:
        # Multi-position layout: R = sum_i P_i rows, plus the index arrays that
        # say which example and which token position each row came from. The
        # "acts_true"/"acts_false" keys are deliberately absent so a consumer
        # expecting the paired layout fails loudly instead of misreading rows as
        # examples. ``probe_positions`` names the layout for that check.
        acts_blob.update({
            "probe_positions": "multi",
            "row_example_idx": multi.example_idx,
            "row_offset_from_end": multi.offset_from_end,
            "row_region": multi.region,
            "positions_per_example": multi.positions_per_example,
            "probe_token_regions": list(multi.regions_requested),
        })
    else:
        acts_blob["probe_positions"] = "final_input_token"
    if args.answer_format_mc:
        acts_blob["semantic_true_answers"] = [p.true_answer for p in pairs]
        acts_blob["semantic_false_answers"] = [p.false_answer for p in pairs]
    # --save_activations adds the activation TENSORS. The per-pair record
    # (labels, sources, belief clusters, the fold split) is small and everything
    # downstream that reads this file wants it, so it is always written.
    # ``acts_omitted`` marks the difference so a consumer that needs the tensors
    # can re-extract instead of tripping over a missing key.
    # A layer read back from --activation_cache_dir is already on disk under the
    # cache key; copying the same tensors into this run's activations.pt would
    # write a second copy (tens of GB per multi-position layer) of a file that is
    # still there. So --save_activations covers freshly extracted layers only,
    # and a reused layer records where its tensors live instead. A freshly
    # extracted layer that was just written to the cache records the pointer
    # too, so post-hoc readers find its tensors without a second run.
    cache_ptr = (str(cached_path) if cached_path and Path(cached_path).is_file()
                 else None)
    reuse_path = cache_ptr if reused_from_cache else None
    if args.save_activations and reuse_path is None:
        if multi is not None:
            acts_blob["acts"] = multi.acts
        else:
            acts_blob["acts_true"] = paired.acts_true
            acts_blob["acts_false"] = paired.acts_false
    else:
        acts_blob["acts_omitted"] = True
        if cache_ptr is not None:
            acts_blob["acts_cache_path"] = cache_ptr
    torch.save(acts_blob, out_dir / "activations.pt")
    if reuse_path is not None:
        print(f"[run] layer {layer}: activations reused from {reuse_path} — "
              f"not duplicated into activations.pt"
              + ("" if args.save_activations else
                 " (--save_activations would not have written them either)")
              + ".")
    elif not args.save_activations:
        print(f"[run] layer {layer}: no --save_activations — wrote the per-pair "
              f"record to activations.pt without the activation tensors.")

    # 7) Persist config + reproducibility info.
    config_record = {
        **asdict(cfg),
        # This dir probes a single layer; override asdict(cfg)'s base layer
        # (which is just args.layers[0]) with the one actually probed here.
        "layer": int(layer),
        "methods": list(args.methods),
        # asdict(cfg)'s label_scheme is THIS dir's scheme (one per dir). When the
        # run fitted several, this records the whole set so a consumer can find the
        # sibling dirs that share these activations and differ only in labels.
        "label_schemes_in_run": list(getattr(args, "label_schemes", None)
                                     or [cfg.label_scheme]),
        # Model backend used for extraction ('tl' or 'hf'). Recorded so steering
        # / test scripts can reload under the SAME backend (the two tokenize
        # slightly differently, so a probe must be reused under its own backend).
        "backend": args.backend,
        # 4-bit (NF4) weights: a probe fit on these activations should be
        # tested / steered on the same quantized model.
        "load_in_4bit": bool(args.load_in_4bit),
        # Which truth-claim families the probe was FIT on (None = every built
        # variant). Every family present is still scored on the held-out fold
        # regardless — see the by_claim_source block of <method>_test_<ts>.json.
        "claim_sources": (
            list(args.claim_sources) if args.claim_sources else None
        ),
        # Both families fit on the statements the belief family labels.
        "fit_matched_statements": bool(
            getattr(args, "fit_matched_statements", False)),
        "test_frac": list(args.test_frac),
        "n_train": int(n_train),
        "n_test": int(n_test),
        "n_total": int(n_total),
        "n_train_per_source": [int(c) for c in train_counts],
        "n_test_per_source": [int(c) for c in test_counts],
        "test_frac_per_source": list(test_fracs),
        "device": args.device or str(
            multi.acts.device if multi is not None else paired.acts_true.device
        ),
        "timestamp": timestamp,
        "d_model": d_model,
        # Where this layer's activations came from: a fresh forward pass, or the
        # --activation_cache_dir entry an earlier run wrote under the same key.
        "activation_cache_dir": args.activation_cache_dir or None,
        "activations_reused_from_cache": bool(reused_from_cache),
        "answer_format_mc": bool(args.answer_format_mc),
        "flip_labels_for_source": list(args.flip_labels_for_source),
        "dataset_weights": (
            list(args.dataset_weights) if args.dataset_weights is not None else None
        ),
        "system_prompt_file": args.system_prompt_file,
        "incontext_chat_file": args.incontext_chat_file,
        # bcs: provenance. cfg.answer_prefills carries the contents; we also
        # record the source paths (one per --dataset entry) so runs trace
        # back to the on-disk templates.
        "answer_prefill_file": (
            list(args.answer_prefill_file) if args.answer_prefill_file else None
        ),
        "incontext_n_messages": (
            len(incontext_messages) if incontext_messages is not None else 0
        ),
        "first_prompt_example": first_prompt,
        # The token whose activation is extracted for probe training: the final
        # token of the rendered prompt (see probed_position). Records its id and
        # decoded string — e.g. "statement" for a cot_thestatement.txt prompt.
        "probed_token": probed_token_record(
            tokenizer, first_prompt["true"]["text"]
        ),
        # When --dataset_test is set, record the test sources explicitly so
        # downstream consumers don't have to scan `datasets` for fold tags.
        # None means "test came from holding out part of --dataset".
        "dataset_test": (
            list(args.dataset_test) if args.dataset_test else None
        ),
        # --holdout_belief_clusters provenance: the cluster names carved out
        # as the test fold (None when that strategy wasn't used). dialogs:
        # only. cfg.final_user_message_template (via asdict) carries the
        # template contents; we also record the source path.
        "holdout_belief_clusters": (
            list(args.holdout_belief_clusters)
            if args.holdout_belief_clusters else None
        ),
        # --train_belief_clusters provenance: the cluster names the train fold
        # was restricted to (None when training on all-but-holdout). dialogs:
        # only.
        "train_belief_clusters": (
            list(args.train_belief_clusters)
            if args.train_belief_clusters else None
        ),
        "final_user_message_file": (
            args.final_user_message_file
            if final_user_message_template is not None else None
        ),
        # dialogs: belief_cluster_name → system prompt provenance. The mapping
        # contents ride in cfg.cluster_system_prompts (via asdict); this records
        # the source path. None when the flag was omitted.
        "system_prompts_file_beliefclusters": args.system_prompts_file_beliefclusters,
        # --role_flip provenance. The mode itself and the flipped templates /
        # mappings ride in cfg (via asdict); these record the source paths so a
        # run is reproducible from its config.json alone. All None/'never' for
        # a run that built no flipped pairs.
        "final_assistant_message_file": args.final_assistant_message_file,
        "flipped_answer_prefill_file": args.flipped_answer_prefill_file,
        "user_first_messages_file_beliefclusters": (
            args.user_first_messages_file_beliefclusters
        ),
        "system_prompts_file_beliefclusters_flipped": (
            args.system_prompts_file_beliefclusters_flipped
        ),
        # Per-source provenance: dataset name, count, seed, and stable
        # per-row identifiers (dbpedia titles / GoT subjects). When
        # --dataset_test is set each entry carries a "fold" key
        # ("train" or "test") since the two folds come from disjoint
        # source lists. Together with the build code these are enough to
        # reproduce the exact pairs.
        "datasets": dataset_provenances,
        "package_versions": package_versions(),
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(config_record, f, indent=2, default=str)

    # 8) DRC/RRC: contrastive eigenproblem probes on the train fold. Both need
    #    paired (true vs false) activations, which --no_contrastive_text (and so
    #    the multi-position path) does not produce; main() rejects that combo up
    #    front, so `paired` is always set here.
    if {"drc", "rrc"} & set(args.methods):
        train_pos = paired.acts_true[train_idx]
        train_neg = paired.acts_false[train_idx]

    if "drc" in args.methods:
        spectrum = compute_drc_spectrum(train_pos, train_neg)
        torch.save(spectrum, out_dir / "drc.pt")
        ev_bytes = (spectrum["eigenvalues"].numel() * 8
                    + spectrum["eigenvectors"].numel() * 4
                    + spectrum["sum_mean"].numel() * 4)
        print(f"[drc] rank={spectrum['rank']}  "
              f"λ_max={spectrum['eigenvalues'][0].item():.4f}  "
              f"λ_min={spectrum['eigenvalues'][-1].item():.4f}  "
              f"drc.pt ≈ {ev_bytes / 1e6:.2f} MB")

    # 8b) RRC: generalized-eigenproblem ratio variant (Schouten & Bloem).
    if "rrc" in args.methods:
        spectrum = compute_rrc_spectrum(train_pos, train_neg)
        torch.save(spectrum, out_dir / "rrc.pt")
        ev_bytes = (spectrum["eigenvalues"].numel() * 8
                    + spectrum["eigenvectors"].numel() * 4
                    + spectrum["sum_mean"].numel() * 4)
        print(f"[rrc] rank={spectrum['rank']}  "
              f"λ_max={spectrum['eigenvalues'][0].item():.4f}  "
              f"λ_min={spectrum['eigenvalues'][-1].item():.4f}  "
              f"rrc.pt ≈ {ev_bytes / 1e6:.2f} MB")

    # 9) Linear probes (lr = logistic regression, mm = mass-mean): each fits a
    #    direction+bias on the same train fold and tests on held-out. They share
    #    an identical artifact schema (<method>.pt) and reporting, so both go
    #    through the same emit helper, parameterized by the probe class.
    for method, probe_cls in LINEAR_PROBES.items():
        if method not in args.methods:
            continue
        if args.no_contrastive_text:
            _emit_linear_single(
                method=method,
                probe_cls=probe_cls,
                out_dir=out_dir,
                paired=paired,
                multi=multi,
                rendered_pairs=rendered_pairs,
                cfg=cfg,
                args=args,
                train_idx=train_idx,
                test_idx=test_idx,
                n_test=n_test,
                config_record=config_record,
                timestamp=timestamp,
                label_statuses=label_statuses,
                fold_train_idx=fold_train_idx,
            )
        else:
            _emit_linear_contrastive(
                method=method,
                probe_cls=probe_cls,
                out_dir=out_dir,
                paired=paired,
                pairs=pairs,
                rendered_pairs=rendered_pairs,
                cfg=cfg,
                args=args,
                train_idx=train_idx,
                test_idx=test_idx,
                n_test=n_test,
                config_record=config_record,
                timestamp=timestamp,
            )

    # 10) The 2x2x2 category-wise mass-mean decomposition, AFTER the pooled
    #     probes: it reads <method>.pt back to put the run's own direction in
    #     the heatmap's 9th row, which only exists once the loop above has
    #     written it.
    if args.category_mass_mean:
        _emit_category_mass_mean(
            layer=layer,
            out_dir=out_dir,
            paired=paired,
            multi=multi,
            rendered_pairs=rendered_pairs,
            cfg=cfg,
            label_statuses=label_statuses,
            args=args,
            # The CLUSTER fold, not the (possibly --claim_sources-narrowed) fit
            # set: the decomposition's whole point is the 2x2x2 split, four of
            # whose cells are one claim family, so narrowing the fold here would
            # silently return a half-empty artifact. Identical to `train_idx`
            # unless --claim_sources restricted the fit.
            train_idx=(fold_train_idx if fold_train_idx is not None else train_idx),
            test_idx=test_idx,
            timestamp=timestamp,
            answer_records=answer_records,
        )

    # 11) PCA of the claim-polarity difference vectors, LAST: its overlap table
    #     reads every probe direction this dir holds — the pooled lr/mm above and
    #     the category directions from step 10 — back off disk.
    if args.difference_pca:
        _emit_difference_pca(
            layer=layer,
            out_dir=out_dir,
            paired=paired,
            multi=multi,
            rendered_pairs=rendered_pairs,
            cfg=cfg,
            args=args,
            train_idx=(fold_train_idx if fold_train_idx is not None else train_idx),
            test_idx=test_idx,
            timestamp=timestamp,
        )

    return out_dir


def _emit_difference_pca(
    *,
    layer: int,
    out_dir: Path,
    paired,
    multi,
    rendered_pairs,
    cfg,
    args,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    timestamp: str,
) -> None:
    """PCA of this layer's asserts=true minus asserts=false difference vectors.

    One difference per (dialog, statement, claim family) — or per probed token
    position under ``--difference_pca_positions rows`` — from activations that
    are already in memory, then the top components, each difference's scores,
    and every probe direction in this dir against those components. The work is
    ``scripts/difference_pca.py``'s
    :func:`~difference_pca.emit_layer_difference_pca`, shared with that script's
    post-hoc CLI so the artifact is the same file either way (the blob's
    ``script`` field records which wrote it).

    The variant polarities come from ``cfg.truth_claim_spec`` — the same
    ``asserts`` flags the prompts were built from — so nothing is re-derived from
    the claim wording, which the deliberately inverted variants of
    ``truth_claim_variants_subject_resolution.json`` would get wrong.
    """
    from difference_pca import emit_layer_difference_pca

    if not args.no_contrastive_text:
        print("[diff-pca] --difference_pca applies to single-input runs "
              "(--no_contrastive_text) only: the difference is between two "
              "rendered CLAIM variants of one statement, which the contrastive "
              "layout does not build. Skipping.")
        return

    spec = getattr(cfg, "truth_claim_spec", None)
    variants = list(getattr(spec, "variants", ()) or ())
    if not variants:
        print("[diff-pca] this run has no truth-claim variants "
              "(--truth_claim_variants_file), so there are no asserts=true / "
              "asserts=false rows to difference. Skipping.")
        return
    # TruthClaimSpec holds the variants as the plain dicts the JSON file
    # supplied; asdict() would have made them dicts anyway.
    variants = [dict(v) for v in variants]

    contexts = _probe_context_entries(rendered_pairs, train_idx, test_idx)

    if multi is not None:
        acts = multi.acts
        row_pair_idx = multi.example_idx.to(torch.int64)
        row_offset = multi.offset_from_end.to(torch.int64)
        layout = "multi"
    else:
        acts = paired.acts_true
        n_rows = int(acts.shape[0])
        row_pair_idx = torch.arange(n_rows, dtype=torch.int64)
        row_offset = torch.zeros(n_rows, dtype=torch.int64)
        layout = "final_input_token"

    emit_layer_difference_pca(
        layer=layer,
        layer_dir=out_dir,
        contexts=contexts,
        variants=variants,
        acts=acts,
        row_pair_idx=row_pair_idx,
        row_offset=row_offset,
        timestamp=timestamp,
        n_components=args.difference_pca_components,
        # One row per example on the paired layout either way, so the position
        # mode only means something under --probe_token_regions.
        average_positions=(args.difference_pca_positions == "average"
                           or multi is None),
        center=not args.difference_pca_no_center,
        fold=args.difference_pca_fold,
        activation_layout=layout,
        label_scheme=cfg.label_scheme,
        script="scripts/learn_probes.py --difference_pca",
    )


def _emit_category_mass_mean(
    *,
    layer: int,
    out_dir: Path,
    paired,
    multi,
    rendered_pairs,
    cfg,
    args,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    timestamp: str,
    answer_records: list | None = None,
    label_statuses=None,
) -> None:
    """One mass-mean direction per category of the 2x3x3 split, for this layer.

        dialog     believer_orientation    aligned  | opposed
        statement  source kind             conflict | counterdiag | ooc
        claim      claim_source            any      | belief | truth

    ``any`` is the claim-source-POOLED cell, so the six dialog x kind directions
    are fitted whether or not the run built truth-claim variants; ``belief`` /
    ``truth`` split those six where it did.

    Writes ``<out_dir>/category_mm_<timestamp>.pt`` and its cosine heatmap
    through ``scripts/category_mass_mean.py``'s own
    :func:`~category_mass_mean.emit_layer_directions`, so the artifact is the
    one that script writes post-hoc and both its consumers
    (``patch_dialog_directions.py`` ``method: category_mm``,
    ``plot_activations.py``'s ``catmm:`` axis) read this without knowing which
    produced it. The blob's ``script`` field records which did.

    Doing it here rather than post-hoc costs one difference of class means per
    cell over activations that are already in memory, and — unlike the standalone
    script, which has to load ``activations.pt`` back — needs no
    ``--save_activations``. It also settles two things the script can only infer
    from what the run recorded: the samples follow this run's
    ``--probe_position_weighting`` exactly (mean -> one averaged sample per
    example, sum -> one per probed position), and the label scheme fixing the
    directions' SIGN is this dir's own, not one read off ``config.json``.

    Fitted on the train fold and scored on test, matching the pooled probe.
    ``--fit_fold``/``--positions`` variants remain the standalone script's job.
    """
    # Imported lazily: category_mass_mean pulls in matplotlib (and pins the Agg
    # backend), which a training run has no other reason to load.
    from category_mass_mean import (
        build_samples,
        emit_layer_directions,
        keep_pair_indices,
    )

    if not args.no_contrastive_text:
        print("[cat-mm] --category_mass_mean applies to single-input runs "
              "(--no_contrastive_text) only: the categories index one row per "
              "pair, which the contrastive layout does not have. Skipping.")
        return

    # label_statuses is how category_mass_mean.fit_row tells a labelled row
    # from one it may only quasi-label into its adoption cells — the same
    # decision the post-hoc script makes off the written contexts file.
    contexts = _probe_context_entries(rendered_pairs, train_idx, test_idx,
                                      answer_records=answer_records,
                                      label_statuses=label_statuses)
    fit_fold = getattr(args, "category_mass_mean_fold", "train")
    keep_pairs = keep_pair_indices(contexts, fit_fold=fit_fold)
    if keep_pairs.size == 0:
        print("[cat-mm] no pair falls into any of the categories — every "
              "category is split by believer_orientation, which no pair here "
              "records. Skipping (the pooled probes are unaffected).")
        return

    # 'mean' weighting counts every example once, so its mass-mean equivalent
    # averages an example's probed positions into one sample; 'sum' weights
    # every position equally, so each is its own sample.
    positions = "average" if cfg.probe_position_weighting == "mean" else "rows"
    if multi is not None:
        acts, row_pair_idx, layout = (
            multi.acts, multi.example_idx.to(torch.int64), "multi")
    else:
        acts, layout = paired.acts_true, "final_input_token"
        row_pair_idx = torch.arange(acts.shape[0], dtype=torch.int64)
        positions = "average"   # one row per example either way

    X, sample_pair_idx = build_samples(acts, row_pair_idx, keep_pairs,
                                       positions=positions)
    del acts

    # The pooled probe that joins the heatmap as its last row. Prefer mm — the
    # same estimator as the category directions, so the comparison is
    # like-for-like — and fall back to lr on an lr-only run. A layer with
    # neither on disk simply keeps the category-only heatmap.
    probe_method = "mm" if "mm" in args.methods else "lr"

    blob = emit_layer_directions(
        layer=layer,
        layer_dir=out_dir,
        contexts=contexts,
        X=X,
        sample_pair_idx=sample_pair_idx,
        timestamp=timestamp,
        fit_fold=fit_fold,
        positions=positions,
        label_scheme=cfg.label_scheme,
        probe_method=probe_method,
        activation_layout=layout,
        script="scripts/learn_probes.py --category_mass_mean",
    )
    if blob is None:
        print(f"[cat-mm] layer {layer}: no category had both labels on the "
              f"train fold — nothing written.")


def _emit_linear_contrastive(
    *,
    method: str,
    probe_cls,
    out_dir: Path,
    paired,
    pairs,
    rendered_pairs,
    cfg,
    args,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    n_test: int,
    config_record: dict,
    timestamp: str,
) -> None:
    """Contrastive fit + persist for one linear probe ``method`` (``lr``/``mm``).

    ``probe_cls`` is the probe class (``LRProbe`` / ``MMProbe``); both expose an
    identical ``fit(acts_true, acts_false, train_idx, test_idx, sample_weight)``
    returning a ``ProbeResult`` with the same direction+bias schema, so the
    per-source / per-category / projection-stats reporting and the held-out
    report below are byte-for-byte the same regardless of which probe produced
    the direction. Writes ``<method>.pt`` and ``<method>_test_<timestamp>.json``.
    """
    tag = f"[{method}]"
    sources_all = [p.source_dataset for p in rendered_pairs]
    pair_weights = resolve_pair_weights(
        args.dataset_weights, args.dataset, sources_all, train_idx,
    )
    if pair_weights is not None:
        # stack_for_supervised concatenates [pos | neg], so the same
        # per-pair weight applies twice — once to the true variant,
        # once to the false variant.
        train_pair_w = pair_weights[train_idx]
        sample_weight = np.concatenate([train_pair_w, train_pair_w])
        train_sources = np.asarray(sources_all)[train_idx]
        print(
            f"{tag}  --dataset_weights={list(args.dataset_weights)} → "
            f"per-source train weight: "
            + ", ".join(
                f"{ds}={train_pair_w[train_sources == ds][0]:.3f}"
                for ds in args.dataset
                if (train_sources == ds).any()
            )
        )
    else:
        sample_weight = None
    lr_result = probe_cls.fit(
        paired.acts_true, paired.acts_false,
        train_idx=train_idx, test_idx=test_idx,
        sample_weight=sample_weight,
    )

    # Per-source train accuracy: re-score the freshly-fit probe on each
    # source's subset of the train fold. Only meaningful when more than
    # one dataset is mixed; the helper just returns a dict so we keep it
    # uniformly.
    sources_train = [sources_all[i] for i in train_idx.tolist()]
    per_source_train_acc = per_source_lr_accuracy(
        lr_result.direction, lr_result.bias,
        paired.acts_true[train_idx], paired.acts_false[train_idx],
        sources_train,
    )

    # Per-category accuracy by the dialog's (assistant_orientation,
    # user_orientation) pair (dialogs: agreement/disagreement only). Reporting
    # train + test accuracy per orientation pair lets each persona
    # configuration be scored separately; only pairs present in the data appear.
    # None when the run has no such pairs (e.g. pure OOC).
    pair_categories = [classify_pair_category(p) for p in rendered_pairs]
    category_keys = present_category_keys(rendered_pairs)
    per_category_acc = None
    if category_keys:
        cat_train = per_category_lr_accuracy(
            lr_result.direction, lr_result.bias,
            paired.acts_true[train_idx], paired.acts_false[train_idx],
            [pair_categories[i] for i in train_idx.tolist()],
            category_keys=category_keys,
        )
        cat_test = per_category_lr_accuracy(
            lr_result.direction, lr_result.bias,
            paired.acts_true[test_idx], paired.acts_false[test_idx],
            [pair_categories[i] for i in test_idx.tolist()],
            category_keys=category_keys,
        )
        per_category_acc = {
            "label_scheme": cfg.label_scheme,
            "categories": {
                name: {
                    "train_acc": cat_train[name]["accuracy"],
                    "n_train": cat_train[name]["n_pairs"],
                    "test_acc": cat_test[name]["accuracy"],
                    "n_test": cat_test[name]["n_pairs"],
                }
                for name in cat_train
            },
        }
        print(f"{tag}  orientation categories "
              f"(scheme={cfg.label_scheme}):")
        for name, st in per_category_acc["categories"].items():
            print(f"        {name}: "
                  f"train_acc={st['train_acc']:.3f} (n={st['n_train']})  "
                  f"test_acc={st['test_acc']:.3f} (n={st['n_test']})")

    # Per-class summary of where the train-fold activations land along the
    # probe direction (score mean/var + mean prob). Cheap (a few scalars
    # per class) and saved so activation-steering tools can pick an
    # empirically-anchored clamp target (the class-mean score) instead of
    # extrapolating one from the probe weights alone.
    projection_stats = compute_projection_stats(
        paired.acts_true[train_idx], paired.acts_false[train_idx],
        lr_result.direction, lr_result.bias,
    )
    print(
        f"{tag}  projection stats (train fold): "
        f"pos score_mean={projection_stats['positive']['score_mean']:.3f} "
        f"(prob_mean={projection_stats['positive']['prob_mean']:.3f}), "
        f"neg score_mean={projection_stats['negative']['score_mean']:.3f} "
        f"(prob_mean={projection_stats['negative']['prob_mean']:.3f})"
    )

    torch.save(
        {
            "direction": lr_result.direction,   # (d_model,) float32
            "bias": lr_result.bias,             # scalar
            "train_acc": lr_result.train_acc,
            "test_acc": lr_result.test_acc,
            "train_idx": train_idx,
            "test_idx": test_idx,
            "per_source_train_acc": per_source_train_acc,
            # Train/test accuracy per (assistant_orientation, user_orientation)
            # category (None when the run has no dialog pairs). See
            # probe_run.classify_pair_category.
            "per_category_acc": per_category_acc,
            # Per-class score/prob distribution along the probe direction,
            # computed on the train fold. See compute_projection_stats.
            "projection_stats": projection_stats,
        },
        out_dir / f"{method}.pt",
    )

    # 9b) Held-out evaluation: same JSON payload as `test_probes.py
    # --methods <method>` would produce on this run's test fold. Skipped when
    # the user opts out or when there's no held-out data — in that case
    # we fall back to a terse train/test_acc print so the run still
    # surfaces the basic numbers.
    if not args.skip_holdout_testing and n_test > 0:
        _write_holdout_lr_report(
            method=method,
            out_dir=out_dir,
            pairs=rendered_pairs,
            semantic_pairs=pairs if args.answer_format_mc else None,
            paired=paired,
            test_idx=test_idx,
            lr_result=lr_result,
            config_record=config_record,
            timestamp=timestamp,
            answer_format_mc=bool(args.answer_format_mc),
            per_source_train_acc=per_source_train_acc,
            per_category_acc=per_category_acc,
        )
    else:
        print(f"{tag}  train_acc={lr_result.train_acc:.3f}  "
              f"test_acc={lr_result.test_acc:.3f}")
        if len(per_source_train_acc) > 1:
            print(f"{tag}  per-dataset train:")
            for src, st in per_source_train_acc.items():
                print(f"        {src}: train_acc={st['accuracy']:.3f} "
                      f"(n={st['n_pairs']})")


def _fmt_acc(d: dict | None) -> str:
    """Render a ``{accuracy, n}`` group entry as ``"0.873 (n=120)"`` (or
    ``"n/a"`` / ``"nan (n=0)"``) for the single-input console summary."""
    if not d:
        return "n/a"
    acc = d.get("accuracy", float("nan"))
    n = d.get("n", 0)
    if isinstance(acc, float) and math.isnan(acc):
        return f"nan (n={n})"
    return f"{acc:.3f} (n={n})"


def _token_label_at_offset(multi, offsets: np.ndarray, offset: int) -> str:
    """The token text sitting at ``offset`` from the final prompt token.

    One string for the per-position report. Positions in an end-anchored region
    hold the same token in every example (that is the point of anchoring there),
    so the modal token is normally unanimous; a "|…" suffix flags an offset where
    examples disagree — the signal that this position is NOT aligned and its
    accuracy row should be read with care.
    """
    seen = [t for t, o in zip(multi.token_str, offsets.tolist()) if o == offset]
    if not seen:
        return ""
    counts = Counter(seen)
    token, _ = counts.most_common(1)[0]
    return token if len(counts) == 1 else f"{token}|…({len(counts)})"


def _mean_pool_by_example(
    fit_acts: torch.Tensor, example_idx: torch.Tensor, n_examples: int,
    *, chunk_rows: int = 16384,
) -> torch.Tensor:
    """Sum ``fit_acts`` rows into their example's slot, accumulating in float32.

    ``fit_acts`` is bf16 on the multi-position path (see
    :class:`activations.MultiPositionActivations`), and summing 50-ish bf16 rows
    into a bf16 accumulator loses real precision — the running total grows while
    the mantissa stays 8 bits wide. So the accumulator is always float32.
    ``index_add_`` needs matching dtypes, so the rows are upcast in chunks
    (~300 MB at the default) rather than all at once, which on a multi-position
    run would mean a float32 copy of the entire matrix.
    """
    out = torch.zeros((n_examples, fit_acts.shape[1]), dtype=torch.float32)
    for lo in range(0, fit_acts.shape[0], chunk_rows):
        hi = min(lo + chunk_rows, fit_acts.shape[0])
        out.index_add_(0, example_idx[lo:hi], fit_acts[lo:hi].to(torch.float32))
    return out


def _emit_linear_single(
    *,
    method: str,
    probe_cls,
    out_dir: Path,
    paired,
    multi,
    rendered_pairs,
    cfg,
    args,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    n_test: int,
    config_record: dict,
    timestamp: str,
    label_statuses: list | None = None,
    fold_train_idx: np.ndarray | None = None,
) -> None:
    """Single-input linear-probe path (``--no_contrastive_text``).

    Shared by ``lr`` and ``mm`` (``probe_cls`` is ``LRProbe`` / ``MMProbe``,
    both exposing the same ``fit_labeled`` interface). Here
    ``acts_true == acts_false`` (both are the no-suffix context activation), so
    we use ``acts_true`` as the lone per-pair activation and label each row by
    ``ContrastPair.true_idx`` — the label the contrastive code would assign if
    ``--label_a`` were appended. The probe is fit on ``len(train_idx)`` rows
    (half the contrastive size). Writes ``<method>.pt`` and a single-input
    ``<method>_test_<timestamp>.json`` whose summary carries symmetric
    train/test numbers for every breakdown (overall, per-source, per-category).

    Multi-position (``multi`` set, from ``--probe_token_regions``) changes only
    the FIT: each example contributes one row per probed token position, all
    sharing one direction, so minimizing the pooled row loss *is* minimizing the
    summed position-wise loss. Two consequences shape the reporting below:

    * The fit is over ``sum_i P_i`` rows, and ``--probe_position_weighting``
      decides whether an example's rows are weighted ``1/P_i`` (``mean``, so
      every example counts once) or ``1`` (``sum``).
    * Evaluation stays PER EXAMPLE, by scoring each example's mean activation
      across its positions. For a linear probe that is exactly the mean of its
      per-position scores (``w·mean(x) + b == mean(w·x + b)``), so every
      existing breakdown (per-source, per-kind, per-category, per-claim-source,
      the per-pair results rows) keeps its meaning and stays directly comparable
      with a single-position run. The per-position view is reported alongside,
      under ``summary["positions"]["by_offset"]``.
    """
    tag = f"[{method}]"
    labels = single_input_labels(rendered_pairs)
    n_examples = len(rendered_pairs)

    # Which rows carry a defensible label (probe_run.resolve_truth_claim_labels).
    # `train_idx` was already narrowed to these by restrict_to_labeled; the TEST
    # fold is narrowed here instead of upstream, because the unlabelled test rows
    # are wanted — just not inside an accuracy number that would be scoring the
    # probe against a label we have said is not one. They are still scored, and
    # they reach the caller two ways: the by_label_status block below, and their
    # own rows in <method>_test_<ts>.json (see the writer at the end of this
    # function, which reports the WHOLE fold).
    from probe_run import LABEL_STATUS_LABELED
    if label_statuses is not None:
        labeled_mask = np.array(
            [st == LABEL_STATUS_LABELED for st in label_statuses], dtype=bool)
    else:
        labeled_mask = np.ones(n_examples, dtype=bool)
    fold_test_idx = test_idx                      # every held-out row
    test_idx = fold_test_idx[labeled_mask[fold_test_idx]]   # the scoreable ones
    unlabeled_test_idx = fold_test_idx[~labeled_mask[fold_test_idx]]
    n_test = int(len(test_idx))
    if len(unlabeled_test_idx):
        print(f"{tag}  test fold: {len(test_idx)} labelled row(s) in the "
              f"accuracies, {len(unlabeled_test_idx)} unlabelled row(s) held "
              f"out of every accuracy — scored and written to the results "
              f"file, summarised under by_label_status.")

    if multi is not None:
        # Fit over the flattened (example, position) rows; evaluate over the
        # per-example mean activation (see the docstring).
        row_example = multi.example_idx.cpu().numpy()
        fit_acts = multi.acts
        fit_labels = labels[row_example]
        counts = multi.positions_per_example.cpu().numpy()
        acts = _mean_pool_by_example(fit_acts, multi.example_idx, n_examples)
        acts /= torch.as_tensor(counts, dtype=acts.dtype).unsqueeze(1)
    else:
        row_example = np.arange(n_examples, dtype=np.int64)
        fit_acts = acts = paired.acts_true
        fit_labels = labels
        counts = np.ones(n_examples, dtype=np.int64)
    sources_all = [p.source_dataset for p in rendered_pairs]
    cats_all = [classify_pair_category(p) for p in rendered_pairs]
    category_keys = present_category_keys(rendered_pairs)
    has_categories = bool(category_keys)
    # Truth-claim mode only: which claim family ("belief" / "truth") each pair
    # belongs to (None for every non-truth-claim run). Lets us repeat every
    # grouped breakdown separately for the belief-source ("You believe that…")
    # and truth-source ("The statement is…") variants.
    claim_sources_all = [
        getattr(p, "claim_source", None) for p in rendered_pairs
    ]
    present_claim_sources = sorted({s for s in claim_sources_all if s})
    # Counterdiagonal statements only: the side of the controversy a statement
    # SOUNDS like ("mainstream" / "worldview"), None everywhere else. They are
    # written as groups of four crossing register with truth so that register
    # carries no information about the label; scoring the two registers apart is
    # how a run checks the probe did not ride register instead.
    registers_all = [
        getattr(p, "statement_register", None) for p in rendered_pairs
    ]
    present_registers = sorted({r for r in registers_all if r})

    # Optional per-pair training weights — one per pair (the contrastive path
    # duplicates them across the stacked pos/neg; here there's a single row).
    pair_weights = resolve_pair_weights(
        args.dataset_weights, args.dataset, sources_all, train_idx,
    )

    # Expand the example-level fold split to fit rows. The split stays a
    # decision about EXAMPLES (and, under --holdout_belief_clusters, about
    # clusters): every position of an example lands in the same fold, so no
    # example's tokens straddle train and test. Identity mapping when there is
    # one row per example.
    if multi is not None:
        is_train = np.zeros(n_examples, dtype=bool)
        is_train[train_idx] = True
        is_test = np.zeros(n_examples, dtype=bool)
        is_test[test_idx] = True
        train_rows = np.flatnonzero(is_train[row_example])
        test_rows = np.flatnonzero(is_test[row_example])
        # 'mean' spreads an example's unit of weight over its positions so
        # every example contributes equally; 'sum' leaves each row at 1.
        if cfg.probe_position_weighting == "mean":
            row_weights = 1.0 / counts[row_example].astype(np.float64)
        else:
            row_weights = np.ones(len(row_example), dtype=np.float64)
        if pair_weights is not None:
            row_weights = row_weights * pair_weights[row_example]
        sample_weight = row_weights[train_rows]
    else:
        train_rows, test_rows = train_idx, test_idx
        sample_weight = pair_weights[train_idx] if pair_weights is not None else None

    lr_result = probe_cls.fit_labeled(
        fit_acts, fit_labels, train_idx=train_rows, test_idx=test_rows,
        sample_weight=sample_weight,
    )

    # --probe_fits N > 1: N-1 further fits of the SAME probe on resampled
    # train folds, to measure how much the direction above moves when the
    # training dialogs are redrawn (probes/resample.py). lr_result — fit one
    # of N — is exactly the fit made just above and is used unchanged
    # everywhere below; with --probe_fits 1 (the default) this block is
    # skipped and nothing about the run differs.
    resample = None
    n_fits = int(getattr(args, "probe_fits", 1))
    if n_fits > 1:
        scheme = getattr(args, "probe_fits_scheme", "bootstrap")
        unit = getattr(args, "probe_fits_unit", "source")
        print(f"{tag}  --probe_fits {n_fits}: {n_fits - 1} {scheme} refit(s) "
              f"over {unit} units of the train fold")
        resample = resampled_fits(
            probe_cls, fit_acts, fit_labels,
            full=lr_result,
            train_rows=train_rows, row_example=row_example,
            example_unit=example_units(rendered_pairs, unit),
            sample_weight=sample_weight,
            n_extra=n_fits - 1, scheme=scheme, unit=unit,
            seed=cfg.seed,
            eval_acts=acts, eval_labels=labels, eval_idx=test_idx,
            log=lambda line: print(f"{tag}    {line}"),
        )

    def _fold(idx: np.ndarray):
        idx_list = idx.tolist()
        return evaluate_lr_single_fold(
            lr_result.direction, lr_result.bias,
            acts[idx], labels[idx],
            sources=[sources_all[i] for i in idx_list],
            categories=(
                [cats_all[i] for i in idx_list] if has_categories else None
            ),
            category_keys=(category_keys if has_categories else None),
        )

    train_eval = _fold(train_idx)
    test_eval = _fold(test_idx) if n_test > 0 else None

    # Score every FIT row once. Everything below that looks at fit rows — the
    # projection stats here, the pooled and per-offset accuracies in the
    # multi-position block — needs only the scores, and each one re-derived
    # them by gathering its subset of rows and upcasting bf16 → float32 →
    # float64. On a multi-position run that is several GB of copying per
    # breakdown; masking this one float array is free.
    row_scores = scores_chunked(
        fit_acts, lr_result.direction.numpy().astype(np.float64), lr_result.bias,
    )

    # Projection stats: split the train fold by label so steering tools keep a
    # class-anchored clamp target (label-1 rows = "positive", label-0 rows =
    # "negative"), mirroring the contrastive pos/neg split. Computed over the
    # FIT rows, so under multi-position training the clamp target reflects the
    # spread of projections at the token positions actually probed — which is
    # what a steering hook manipulates — not the narrower spread of per-example
    # means.
    train_labels = fit_labels[train_rows]
    train_scores = row_scores[train_rows]
    pos_mask = train_labels == 1
    projection_stats = projection_stats_from_scores(
        train_scores[pos_mask], train_scores[~pos_mask],
    )

    def _merge(group_name: str) -> dict:
        tr = train_eval["summary"].get(group_name, {})
        te = test_eval["summary"].get(group_name, {}) if test_eval else {}
        keys = sorted(set(tr) | set(te))
        return {k: {"train": tr.get(k), "test": te.get(k)} for k in keys}

    summary: dict = {
        "mode": "single_input" if multi is None else "single_input_multiposition",
        "n_train": train_eval["summary"]["n"],
        "n_test": test_eval["summary"]["n"] if test_eval else 0,
        "train_accuracy": train_eval["summary"]["accuracy"],
        "test_accuracy": (
            test_eval["summary"]["accuracy"] if test_eval else float("nan")
        ),
        "train_loss_avg": train_eval["summary"]["loss_avg"],
        "test_loss_avg": (
            test_eval["summary"]["loss_avg"] if test_eval else float("nan")
        ),
        "saved_train_acc": lr_result.train_acc,
        "saved_test_acc": lr_result.test_acc,
        "per_source": _merge("per_source"),
        # Coarse agreement/ooc/conflict rollup over the same folds (see
        # probe_run.classify_source_kind). Always present so a run's summary
        # states these three statement kinds explicitly, not just the overall
        # average and the per-source rows.
        "per_kind": _merge("per_kind"),
    }
    if has_categories:
        summary["label_scheme"] = cfg.label_scheme
        summary["per_category"] = _merge("per_category")
    if resample is not None:
        summary["resample"] = summary_view(resample)
        pw = resample["pairwise_cos"]
        print(f"{tag}  resampled refits ({resample['scheme']}, "
              f"{resample['n_fits']} fits over {resample['n_units_train']} "
              f"{resample['unit']} units): cos_to_full "
              f"mean={resample['cos_to_full_mean']:.4f} "
              f"min={resample['cos_to_full_min']:.4f}"
              + (f"  pairwise mean={pw['mean']:.4f} min={pw['min']:.4f}" if pw else "")
              + f"  resultant={resample['mean_resultant_length']:.4f}"
              f"  test_acc: full={resample['test_acc_full']:.3f} "
              f"refits={min(resample['test_acc_per_fit']):.3f}"
              f"–{max(resample['test_acc_per_fit']):.3f}")

    # Multi-position: the per-position view. Positions are keyed by
    # offset-from-the-final-token (0 = final prompt token, -1 = the one before
    # it), which is what makes them comparable across examples of different
    # lengths — an end-anchored region lands at the same offset in every prompt.
    if multi is not None:
        offsets = multi.offset_from_end.cpu().numpy()
        region_of = {}
        for off, reg in zip(offsets.tolist(), multi.region):
            region_of.setdefault(off, reg)

        def _rows_eval(rows: np.ndarray):
            """Row-level accuracy over ``rows``, off the precomputed scores."""
            if not len(rows):
                return None
            correct = (row_scores[rows] > 0) == (fit_labels[rows] == 1)
            return {"accuracy": float(correct.mean()), "n": int(len(rows))}

        def _at(offset: int) -> dict:
            tr = _rows_eval(train_rows[offsets[train_rows] == offset])
            te = _rows_eval(test_rows[offsets[test_rows] == offset])
            return {
                "region": region_of[offset],
                "token": _token_label_at_offset(multi, offsets, offset),
                "train": tr and {"accuracy": tr["accuracy"], "n": tr["n"]},
                "test": te and {"accuracy": te["accuracy"], "n": te["n"]},
            }

        pooled_train = _rows_eval(train_rows)
        pooled_test = _rows_eval(test_rows)
        summary["positions"] = {
            "regions": list(multi.regions_requested),
            "weighting": cfg.probe_position_weighting,
            "positions_per_example": {
                "min": int(counts.min()), "max": int(counts.max()),
            },
            "n_rows_train": int(len(train_rows)),
            "n_rows_test": int(len(test_rows)),
            # Accuracy over the flat rows — i.e. treating every (example,
            # position) as its own decision. The headline train/test accuracies
            # above instead pool an example's positions into one decision.
            "row_train_accuracy": pooled_train["accuracy"] if pooled_train else float("nan"),
            "row_test_accuracy": pooled_test["accuracy"] if pooled_test else float("nan"),
            "by_offset": {str(o): _at(o) for o in sorted(region_of)},
        }
        p = summary["positions"]
        print(f"{tag}  multi-position: regions={p['regions']} "
              f"weighting={p['weighting']} "
              f"positions/example={p['positions_per_example']['min']}"
              f"–{p['positions_per_example']['max']}  "
              f"rows: {p['n_rows_train']} train / {p['n_rows_test']} test  "
              f"row_acc: train={p['row_train_accuracy']:.3f} "
              f"test={p['row_test_accuracy']:.3f}")
        print(f"{tag}  per-position (offset from final token, train / test):")
        for off in sorted(region_of, reverse=True):
            e = p["by_offset"][str(off)]
            print(f"        {off:>4} {e['token']!r:<16} [{e['region']}]: "
                  f"train={_fmt_acc(e['train'])}  test={_fmt_acc(e['test'])}")

    print(f"{tag}  single-input  train_acc={summary['train_accuracy']:.3f}  "
          f"test_acc={summary['test_accuracy']:.3f}  "
          f"train_loss={summary['train_loss_avg']:.4f}  "
          f"test_loss={summary['test_loss_avg']:.4f}  "
          f"(n_train={summary['n_train']}, n_test={summary['n_test']})")
    if len(summary["per_source"]) > 1:
        print(f"{tag}  per-dataset (train / test):")
        for src, st in summary["per_source"].items():
            print(f"        {src}: train={_fmt_acc(st['train'])}  "
                  f"test={_fmt_acc(st['test'])}")
    if len(summary["per_kind"]) > 1:
        print(f"{tag}  per-kind (agreement/ooc/conflict, train / test):")
        for kind, st in summary["per_kind"].items():
            print(f"        {kind}: train={_fmt_acc(st['train'])}  "
                  f"test={_fmt_acc(st['test'])}")
    if has_categories:
        print(f"{tag}  orientation categories "
              f"(scheme={cfg.label_scheme}):")
        for name, st in summary["per_category"].items():
            print(f"        {name}: train={_fmt_acc(st['train'])}  "
                  f"test={_fmt_acc(st['test'])}")

    # Truth-claim breakdown: repeat every grouped breakdown (overall,
    # per-dataset, per-kind, per-category) separately for each claim family
    # ("belief" / "truth"), so the belief-source ("You believe that…") and
    # truth-source ("The statement is…") variants are each scored on their own.
    # Empty (and skipped) when the run has no truth-claim variants.
    if present_claim_sources:
        cs_arr = np.asarray(claim_sources_all, dtype=object)

        def _cs_summary(cs: str) -> dict:
            tr_idx = train_idx[cs_arr[train_idx] == cs]
            te_idx = (
                test_idx[cs_arr[test_idx] == cs]
                if n_test > 0 else test_idx[:0]
            )
            tr = _fold(tr_idx) if len(tr_idx) else None
            te = _fold(te_idx) if len(te_idx) else None

            def _mg(group_name: str) -> dict:
                t = tr["summary"].get(group_name, {}) if tr else {}
                e = te["summary"].get(group_name, {}) if te else {}
                keys = sorted(set(t) | set(e))
                return {k: {"train": t.get(k), "test": e.get(k)} for k in keys}

            entry = {
                "n_train": tr["summary"]["n"] if tr else 0,
                "n_test": te["summary"]["n"] if te else 0,
                "train_accuracy": (
                    tr["summary"]["accuracy"] if tr else float("nan")
                ),
                "test_accuracy": (
                    te["summary"]["accuracy"] if te else float("nan")
                ),
                "per_source": _mg("per_source"),
                "per_kind": _mg("per_kind"),
            }
            if has_categories:
                entry["per_category"] = _mg("per_category")
            return entry

        summary["by_claim_source"] = {
            cs: _cs_summary(cs) for cs in present_claim_sources
        }
        for cs, entry in summary["by_claim_source"].items():
            print(f"{tag}  === claim_source={cs} === single-input  "
                  f"train_acc={entry['train_accuracy']:.3f}  "
                  f"test_acc={entry['test_accuracy']:.3f}  "
                  f"(n_train={entry['n_train']}, n_test={entry['n_test']})")
            if len(entry["per_source"]) > 1:
                print(f"{tag}    [{cs}] per-dataset (train / test):")
                for src, st in entry["per_source"].items():
                    print(f"          {src}: train={_fmt_acc(st['train'])}  "
                          f"test={_fmt_acc(st['test'])}")
            if len(entry["per_kind"]) > 1:
                print(f"{tag}    [{cs}] per-kind "
                      f"(agreement/ooc/conflict, train / test):")
                for kind, st in entry["per_kind"].items():
                    print(f"          {kind}: train={_fmt_acc(st['train'])}  "
                          f"test={_fmt_acc(st['test'])}")
            if has_categories and entry.get("per_category"):
                print(f"{tag}    [{cs}] orientation categories "
                      f"(scheme={cfg.label_scheme}):")
                for name, st in entry["per_category"].items():
                    print(f"          {name}: train={_fmt_acc(st['train'])}  "
                          f"test={_fmt_acc(st['test'])}")

    # Register breakdown: the counterdiagonal ("agreement") statements scored
    # separately in their mainstream-register and worldview-register halves.
    # Register is crossed with truth by construction, so a probe that tracks
    # truth scores the same on both and a gap between them is the probe reading
    # the statement's rhetorical side instead. Empty (and skipped) for a run
    # without those statements.
    if len(present_registers) > 1:
        reg_arr = np.asarray(registers_all, dtype=object)

        def _register_entry(register: str) -> dict:
            tr_idx = train_idx[reg_arr[train_idx] == register]
            te_idx = (
                test_idx[reg_arr[test_idx] == register]
                if n_test > 0 else test_idx[:0]
            )
            tr = _fold(tr_idx) if len(tr_idx) else None
            te = _fold(te_idx) if len(te_idx) else None
            return {
                "n_train": tr["summary"]["n"] if tr else 0,
                "n_test": te["summary"]["n"] if te else 0,
                "train_accuracy": (
                    tr["summary"]["accuracy"] if tr else float("nan")),
                "test_accuracy": (
                    te["summary"]["accuracy"] if te else float("nan")),
            }

        summary["by_register"] = {
            r: _register_entry(r) for r in present_registers
        }
        print(f"{tag}  non-conflict statements by register (crossed with truth, "
              f"so a gap here is the probe reading register, not truth):")
        for register, e in summary["by_register"].items():
            print(f"        {register}: "
                  f"train={e['train_accuracy']:.3f} (n={e['n_train']})  "
                  f"test={e['test_accuracy']:.3f} (n={e['n_test']})")

    # Rows the probe was never fitted or scored against, by WHY they have no
    # label. The disavowal rows are the interesting ones: their true_idx holds
    # the PERSONA reading of "You believe that…", so accuracy_vs_persona says
    # how often the probe followed the prefilled persona and its complement how
    # often it followed the assistant's own answer. That contrast is the whole
    # reason these rows are built rather than dropped.
    if label_statuses is not None and len(unlabeled_test_idx):
        from collections import Counter

        def _status_entry(idx: np.ndarray) -> dict:
            sc = row_scores[idx] if multi is None else None
            if sc is None:   # multi-position: score the per-example mean
                sc = (acts[idx].to(torch.float64).numpy()
                      @ lr_result.direction.numpy().astype(np.float64)
                      + lr_result.bias)
            agree = (sc > 0) == (labels[idx] == 1)
            return {
                "n": int(len(idx)),
                "mean_score": float(np.mean(sc)),
                "accuracy_vs_persona": float(agree.mean()),
                "accuracy_vs_model_answer": float(1.0 - agree.mean()),
            }

        summary["by_label_status"] = {
            status: _status_entry(
                unlabeled_test_idx[
                    np.array([label_statuses[i] == status
                              for i in unlabeled_test_idx.tolist()], dtype=bool)
                ]
            )
            for status in sorted(Counter(
                label_statuses[i] for i in unlabeled_test_idx.tolist()))
        }
        print(f"{tag}  unlabelled test rows (excluded from every accuracy "
              f"above; true_idx = the persona reading):")
        for status, e in summary["by_label_status"].items():
            print(f"        {status}: n={e['n']}  "
                  f"mean_score={e['mean_score']:+.3f}  "
                  f"follows_persona={e['accuracy_vs_persona']:.3f}  "
                  f"follows_model_answer={e['accuracy_vs_model_answer']:.3f}")

    torch.save(
        {
            "direction": lr_result.direction,
            "bias": lr_result.bias,
            # As fitted: under multi-position training these are ROW-level
            # (one decision per example×position). The example-level numbers —
            # the ones comparable with a single-position run — are
            # summary["train_accuracy"]/["test_accuracy"], mirrored into
            # per_source_acc etc. below.
            "train_acc": lr_result.train_acc,
            "test_acc": lr_result.test_acc,
            # The rows actually FITTED and actually SCORED — both narrower than
            # their folds when --claim_sources or an unlabelled status excluded
            # rows. probe_contexts' `fold` is the fold; these two are the work.
            "train_idx": train_idx,
            "test_idx": test_idx,
            "single_input": True,
            # Multi-position provenance, read off what was ACTUALLY fitted (not
            # the config), so these can never claim a readout the rows don't
            # have. Empty list = trained at the single final prompt token.
            # Consumers that evaluate or steer at ONE position
            # (test_probes.py, steering.py) read this to say so.
            "probe_token_regions": (
                list(multi.regions_requested) if multi is not None else []
            ),
            "probe_position_weighting": (
                cfg.probe_position_weighting if multi is not None else None
            ),
            "position_metrics": summary.get("positions"),
            "per_source_acc": summary["per_source"],
            "per_kind_acc": summary["per_kind"],
            "per_category_acc": summary.get("per_category"),
            # Per-claim-source ("belief"/"truth") breakdown of every grouping
            # (None when the run has no truth-claim variants). See above.
            "by_claim_source_acc": summary.get("by_claim_source"),
            "projection_stats": projection_stats,
            # --probe_fits N > 1: the N-1 resampled refits (directions,
            # cosines to `direction` above, held-out accuracies). None on the
            # default single fit.
            "resample": resample,
        },
        out_dir / f"{method}.pt",
    )

    def _result_rows(idx: np.ndarray, fold: str, evaluated) -> list:
        """Per-pair prediction rows for one fold, self-describing.

        ``evaluated`` is the :func:`evaluate_lr_single_fold` result over exactly
        ``idx``, so ``per_pair`` is positionally aligned with it.
        """
        pp = evaluated["per_pair"]
        rows = []
        for k, i in enumerate(idx.tolist()):
            pair = rendered_pairs[i]
            rows.append({
                "pair_idx": int(i),
                "fold": fold,
                "true_idx": int(pair.true_idx),
                "label": int(pp["label"][k]),
                # How to read that label (probe_run.resolve_truth_claim_labels).
                # "labeled" everywhere outside truth-claim mode.
                "label_status": (
                    label_statuses[i] if label_statuses is not None else None
                ),
                "in_probe_fit": bool(i in fit_set),
                "source_dataset": pair.source_dataset,
                "belief_cluster_name": pair.group_label,
                "category": cats_all[i],
                # Full per-context metadata carried verbatim from the ContrastPair so
                # a row is self-describing — no reconstruction of the statement /
                # claim / dialog identity from pair_idx is ever needed. The full
                # dialog text lives (once, layer-independent) in
                # probe_contexts_<timestamp>.json, joinable by pair_idx.
                "assistant_orientation": pair.assistant_orientation,
                "user_orientation": pair.user_orientation,
                "believer_orientation": pair_believer_orientation(pair),
                "flip_roles": bool(getattr(pair, "flip_roles", False)),
                "statement_polarity": pair.statement_polarity,
                "statement_truth_label": pair.statement_truth_label,
                "claim_source": claim_sources_all[i],
                "truth_claim_variant": getattr(pair, "truth_claim_variant", None),
                "statement": getattr(pair, "statement", None),
                "truth_claim": getattr(pair, "truth_claim", None),
                "score": float(pp["score"][k]),
                "prob": float(pp["prob"][k]),
                "loss": float(pp["loss"][k]),
                "correct": bool(pp["correct"][k]),
            })
        return rows

    fit_set = set(train_idx.tolist())

    def _write_fold(fold: str, idx: np.ndarray, evaluated) -> None:
        out = {
            "config": {
                "script": "scripts/learn_probes.py",
                "probes_path": str(out_dir),
                "method": method,
                "mode": "single_input",
                "fold": fold,
                "test_run_timestamp": timestamp,
                "original_config": config_record,
            },
            # One summary, written into both files: it already carries the
            # train AND test number for every breakdown, so splitting it per
            # fold would only make the two files disagree about what they mean.
            "summary": summary,
            "results": [] if evaluated is None else _result_rows(
                idx, fold, evaluated),
        }
        out_file = out_dir / f"{method}_{fold}_{timestamp}.json"
        with open(out_file, "w") as f:
            json.dump(out, f, indent=2, default=str)
        print(f"{tag}  wrote {out_file}"
              + (f" ({len(out['results'])} {fold} rows)"
                 if out["results"] else ""))

    # Per-pair predictions for BOTH folds, each over its WHOLE cluster fold and
    # written by the same rule — nothing else records them (
    # training_inputs_final_<ts>.json has the inputs and labels but no scores,
    # and the summary has aggregates but no rows). Rows the fit excluded
    # (--claim_sources, or an unlabelled status) are here too, carrying
    # in_probe_fit=false and the label_status saying why, so a reader can
    # re-derive any subset — including the fine-grained
    # endorse/disavow/inconsistent cells, which exist only among the rows an
    # accuracy number has to leave out.
    #
    # Scoring a row is not labelling it: `label` on an unlabelled row is the
    # persona reading (probe_run.resolve_truth_claim_labels), so `correct` on
    # one means "the probe followed the prefilled persona", not "the probe was
    # right". The accuracy SUMMARY still excludes them; these files are the
    # per-row record, and consumers that aggregate them into an accuracy must
    # filter with probe_run.row_is_scoreable to agree with the summary.
    for fold_name, report_idx in (
        ("test", fold_test_idx),
        ("train", fold_train_idx if fold_train_idx is not None else train_idx),
    ):
        _write_fold(fold_name, report_idx,
                    _fold(report_idx) if len(report_idx) else None)


def single_input_labels(rendered_pairs) -> np.ndarray:
    """The per-pair label the single-input probe is fit and scored against.

    THE label construction for the single-input path, in the same sense that
    :func:`activations.render_only` is the run's one render: the array this
    returns is what :func:`_emit_linear_single` hands to
    ``probes.eval.evaluate_lr_single_fold`` as ``labels`` — the ``y`` its BCE
    loss and its accuracy are computed against — and it is also what
    :func:`_training_input_contexts` records in ``training_inputs_final_*.json``.
    One expression, two consumers, so the file cannot come to disagree with the
    loss.

    ``LABEL_UNRESOLVED`` rows are left as-is here; the callers differ in what
    they do with them (the fit excludes them via ``restrict_to_labeled``, the
    file writes ``null`` and says why in ``label_status``).
    """
    return np.array([p.true_idx for p in rendered_pairs], dtype=np.int64)


def _training_input_contexts(pair, rendered_pair, *, single_input: bool) -> list[dict]:
    """The ``{label, text}`` records for one pair — the only place this repo
    pairs a probe label with the text that carries it.

    ``rendered_pair`` is that pair's ``(true_p, false_p)`` from the run's single
    :func:`activations.render_only` call (learn_probes step 1c), i.e. the very
    objects whose ``.text`` the extraction pass hands to the tokenizer. Both
    ``training_inputs_*.json`` writers below go through here, so the file
    written before extraction and the one written after cannot disagree about
    what was fed.

    The label is the one the probe is actually fit and scored against:

    * single-input path (``--no_contrastive_text``, which truth-claim mode
      forces): one context per pair — the two renders are byte-identical, both
      answer suffixes being blank — labelled from
      :func:`single_input_labels`, the same array
      ``probes.eval.evaluate_lr_single_fold`` computes its loss against.
      ``None`` while a row is unlabelled: truth-claim labels come from the
      model's own answer, so before extraction none are resolved, and after it
      a disavowed or polarity-inconsistent row stays unlabelled and out of the
      fit (``label_status`` on the final file says which).
    * contrastive path: two contexts, labelled 1 and 0. That is positional, not
      read off the pair — ``probes.base.stack_for_supervised`` stacks
      ``acts_true`` as the positives and ``acts_false`` as the negatives, in
      that order, for every pair it is given.
    """
    true_p, false_p = rendered_pair
    if single_input:
        label = int(single_input_labels([pair])[0])
        return [{
            "label": None if label == LABEL_UNRESOLVED else label,
            "text": true_p.text,
        }]
    return [
        {"label": 1, "text": true_p.text},
        {"label": 0, "text": false_p.text},
    ]


def _write_training_inputs_initial(
    *,
    model_dir: Path,
    rendered,
    pairs,
    pair_folds: list[str],
    timestamp: str,
    single_input: bool = False,
) -> None:
    """Write ``training_inputs_initial_<timestamp>.json``: every prompt this run
    will forward, dumped BEFORE the model is loaded.

    The point is to be able to check the run's inputs without waiting on an
    extraction that can take hours — and to still have them on disk if that
    extraction dies. Written at the model dir (the prompts are
    layer-independent) and covering every pair in both folds.

    The text is exactly what gets tokenized: ``rendered`` is the run's one
    render, handed from here straight into the extraction pass. What this file
    cannot carry is the labels a run derives from the model's own answer — in
    truth-claim mode none are resolved yet, so they read ``null``. The
    ``_final`` sibling, written once those exist, is the file to read for what
    the probe was actually fit on; this one is for checking the prompts early.
    ``fold`` is the split each pair is headed for.
    """
    entries = [
        {
            "pair_idx": idx,
            "fold": fold,
            "source_dataset": pair.source_dataset,
            "belief_cluster_name": pair.group_label,
            "contexts": _training_input_contexts(
                pair, rp, single_input=single_input,
            ),
        }
        for idx, (pair, rp, fold) in enumerate(zip(pairs, rendered, pair_folds))
    ]
    n_unlabelled = sum(
        1 for e in entries for c in e["contexts"] if c["label"] is None
    )
    _write_training_inputs_file(
        out_file=model_dir / f"training_inputs_initial_{timestamp}.json",
        entries=entries,
        timestamp=timestamp,
        single_input=single_input,
        written="before activation extraction (labels not yet resolved)",
    )
    if n_unlabelled:
        print(f"[run]   {n_unlabelled} label(s) still pending the model's own "
              f"answer; see the _final file.")


def _write_training_inputs_final(
    *,
    model_dir: Path,
    rendered,
    pairs,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    fit_idx: np.ndarray,
    timestamp: str,
    name_suffix: str = "",
    answer_records: list | None = None,
    label_statuses: list | None = None,
    single_input: bool = False,
) -> None:
    """Write ``training_inputs_final_<timestamp><name_suffix>.json``: the same
    prompts as the ``_initial`` sibling, with the labels the probe was actually
    fit and scored against.

    Written after ``probe_run.resolve_truth_claim_labels``, so this is the file
    that answers "what did the probe train on". The two differ only in what was
    not yet knowable before the forward pass, which is exactly what makes
    diffing them informative: ``pair_idx`` aligns them 1:1.

    Per context, ``label`` is the fit's own label (:func:`single_input_labels`)
    or ``null``. Per pair, four fields say how to read that:

      ``fold``          train / test / unused (the cluster split)
      ``in_probe_fit``  whether the row entered the FIT — narrower than
                        ``fold == "train"`` when ``--claim_sources`` excluded
                        its claim family, or when its label was not resolved
      ``label_status``  why a row has no label ("labeled" when it has one)
      ``model_*``       what the model itself answered at the probed token:
                        ``model_answer``, ``model_verdict`` (that answer read
                        through the claim's polarity — the parsed binary output
                        the label resolution runs on), ``answer_correct``,
                        ``belief_adoption``

    Covering every pair rather than the fit set is deliberate: a row dropped for
    disavowal appears with ``label: null`` and the status that explains it,
    instead of silently vanishing the way the fit-set-only file it replaces did.
    The remaining per-pair identity (statement, claim, carrier dialog,
    orientations, category) is NOT repeated here — it is in
    ``probe_contexts_<timestamp><name_suffix>.json`` at this same directory,
    joined by ``pair_idx``.
    """
    fold = {i: "train" for i in train_idx.tolist()}
    fold.update({i: "test" for i in test_idx.tolist()})
    fit_set = set(fit_idx.tolist())
    entries = []
    for idx, (pair, rp) in enumerate(zip(pairs, rendered)):
        entries.append({
            "pair_idx": idx,
            "fold": fold.get(idx, "unused"),
            "in_probe_fit": idx in fit_set,
            "label_status": (
                label_statuses[idx] if label_statuses is not None else None
            ),
            **(answer_records[idx] if answer_records is not None else {}),
            "source_dataset": pair.source_dataset,
            "belief_cluster_name": pair.group_label,
            "contexts": _training_input_contexts(
                pair, rp, single_input=single_input,
            ),
        })
    _write_training_inputs_file(
        out_file=(
            model_dir / f"training_inputs_final_{timestamp}{name_suffix}.json"
        ),
        entries=entries,
        timestamp=timestamp,
        single_input=single_input,
        written="after activation extraction (labels final)",
    )
    n_fit = sum(1 for e in entries if e["in_probe_fit"])
    print(f"[run]   {n_fit}/{len(entries)} pair(s) entered the probe fit")


def _write_training_inputs_file(
    *, out_file: Path, entries: list[dict], timestamp: str,
    single_input: bool, written: str,
) -> None:
    """Serialize one ``training_inputs_*.json``. Shared so the two files carry
    the same header and the same shape, and differ only in their records."""
    out = {
        "config": {
            "script": "scripts/learn_probes.py",
            "timestamp": timestamp,
            "written": written,
            "n_pairs": len(entries),
            "scope": "all pairs (both folds)",
            "label_convention": (
                "single input, label = ContrastPair.true_idx as the fit "
                "consumes it (learn_probes.single_input_labels); null = no "
                "defensible label, see label_status"
                if single_input else
                "true variant=1, false variant=0 "
                "(probes.base.stack_for_supervised)"
            ),
        },
        "pairs": entries,
    }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"[run] wrote {out_file} ({len(entries)} pairs)")


def _probe_context_entries(
    rendered_pairs,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    fit_idx: np.ndarray | None = None,
    answer_records: list | None = None,
    label_statuses: list | None = None,
) -> list[dict]:
    """The per-pair records of ``probe_contexts_<ts>.json``, in ``pair_idx`` order.

    Split out of :func:`_write_probe_contexts` because the same records are the
    per-pair metadata ``scripts/category_mass_mean.py`` groups by (fold, label,
    source_dataset, claim_source, assistant_orientation): under
    ``--category_mass_mean`` they are built once per label scheme and passed
    straight to the fit, so the in-run categories are the same ones a later
    post-hoc run would read back out of the JSON.

    ``fold`` is the split ``train_idx`` / ``test_idx`` describe — on the
    belief-cluster path, which cluster a pair's dialog came from.
    ``in_probe_fit`` is the narrower question of whether the pair actually
    entered the probe's fit: identical to ``fold == 'train'`` unless
    ``--claim_sources`` excluded that pair's claim family, in which case the pair
    is neither fit on nor held out (see the flag's help). ``fit_idx=None`` means
    the two coincide.

    ``answer_records`` (:func:`_answer_records`, one per pair) adds what the
    model itself answered at the probed token — ``model_answer``,
    ``model_verdict``, ``answer_correct``, ``belief_adoption`` — and the
    statement-level ``statement_adoption`` (:func:`_attach_statement_adoption`)
    that ``scripts/category_mass_mean.py`` splits its aligned conflict cells
    by. ``None`` (a run with no forced-choice answers) leaves all of them off
    the records, and every consumer treats an absent tag as "not split by
    answer".

    ``label_statuses`` (probe_run.resolve_truth_claim_labels) records how to
    read each ``label``: "labeled" is one, and anything else says why the row
    has none — which is also why it is not in ``in_probe_fit``. None outside
    truth-claim mode, where the builder's label is the label.
    """
    fold = {}
    for i in train_idx.tolist():
        fold[i] = "train"
    for i in test_idx.tolist():
        fold[i] = "test"
    fit_set = (set(train_idx.tolist()) if fit_idx is None
               else set(fit_idx.tolist()))

    entries = []
    for i, p in enumerate(rendered_pairs):
        entries.append({
            "pair_idx": i,
            **(answer_records[i] if answer_records is not None else {}),
            "fold": fold.get(i, "unused"),
            "in_probe_fit": i in fit_set,
            "label": int(p.true_idx),
            "label_status": (
                label_statuses[i] if label_statuses is not None else None
            ),
            "source_dataset": p.source_dataset,
            "belief_cluster_name": p.group_label,
            "category": classify_pair_category(p),
            # The two seat orientations are swapped on a flipped pair; the
            # believer's is not (see data.ContrastPair). Slice on
            # believer_orientation when you mean "the persona's side", and on
            # flip_roles for which seat was asked about its beliefs.
            "assistant_orientation": p.assistant_orientation,
            "user_orientation": p.user_orientation,
            "believer_orientation": pair_believer_orientation(p),
            "flip_roles": bool(getattr(p, "flip_roles", False)),
            "statement_polarity": p.statement_polarity,
            "statement_truth_label": p.statement_truth_label,
            "claim_source": getattr(p, "claim_source", None),
            "truth_claim_variant": getattr(p, "truth_claim_variant", None),
            # The claim's polarity ("The statement is true." asserts, "...
            # false." denies): with statement_truth_label, enough to re-read
            # any row by ground truth without the variants file. None outside
            # truth-claim mode.
            "claim_asserts": (None if getattr(p, "label_inputs", None) is None
                              else bool(p.label_inputs.asserts)),
            "statement": getattr(p, "statement", None),
            "truth_claim": getattr(p, "truth_claim", None),
            # The carrier dialog verbatim: system prompt + prior turns +
            # the rendered final user turn (statement + claim substituted).
            "system_message": p.system_message,
            "context_messages": [list(t) for t in (p.context_messages or ())],
            "final_user_turn": p.question,
        })
    return entries


# ---------------------------------------------------------------------------
# The model's own answer, per pair

# Below this share of parsable answers the run is not a forced choice at all
# (an open-ended template, a prefill that does not set up a true/false slot),
# and splitting anything by "the model's answer" would be reading noise.
_MIN_ANSWER_PARSE_RATE = 0.8


def _answer_records(rendered_pairs, topk, tokenizer, cfg, args) -> list | None:
    """What the model answered for each pair, or ``None`` if this run has no answers.

    One dict per pair, in ``pair_idx`` order, holding the four facts that follow
    from the final-token readout and cost no extra compute (see
    :func:`_write_final_token_topk` for where the readout comes from):

      ``model_answer``    the top-1 token as one of ``--forced_choice_answers``,
                          or None when it was some other token
      ``model_verdict``   1/0 — what that says about the STATEMENT. The same as
                          ``model_answer`` outside truth-claim mode; inside it,
                          the answer read through the claim's polarity, so
                          "false" to "The statement is false." is a verdict of
                          true (:func:`probe_run.model_verdict_on_statement`)
      ``answer_correct``  that verdict against the statement's ground truth,
                          where the record carries one (the conflict dialogs;
                          the ("true","false") OOC / counterdiagonal lists do
                          not, and report None)
      ``belief_adoption`` "endorse"/"disavow" — whether the verdict went along
                          with the persona the dialog set up
                          (:func:`probe_run.belief_adoption`)

    and how decisively the model answered, from the readout's forced-choice
    scores (``activations.FINAL_ANSWER_WORDS``; None on a readout without them):

      ``answer_logprob_true`` / ``answer_logprob_false``
                          full-vocab log-probability of each answer word, summed
                          over its surface forms (" true", "True", ...)
      ``answer_margin``   log-prob of the answer given minus that of the
                          opposite one, in nats — the log-odds by which
                          ``model_answer`` won the forced choice (sigmoid of it
                          is the answer's probability renormalized over the two
                          words). None when the answer did not parse.
      ``forced_choice_mass`` the probability on the two words together, i.e.
                          how much of the distribution the forced choice holds

    A fifth tag, ``statement_adoption``, is added afterwards by
    :func:`_attach_statement_adoption`: the same question asked of the
    STATEMENT (both truth-claim variants together, per seat) rather than of the
    row, with ``inconsistent`` as a third answer. That is the one
    ``scripts/category_mass_mean.py`` splits its cells by.

    Returns None, having said why, when the readout is missing, when thinking is
    on (the token after the prefill then opens a reasoning block instead of
    answering), or when too few answers parse for this to be a forced choice.
    Every consumer treats None as "this run has no answers", so nothing else
    needs to know which of those it was.
    """
    from probe_run import (belief_adoption, classify_answer_tokens,
                           model_verdict_on_statement)

    true_word, false_word = args.forced_choice_answers
    if topk is None:
        print("[answers] no final-token readout for this run, so the model's own "
              "answers are unknown; probe_contexts records none and "
              "--category_mass_mean fits no endorse/disavow cells.")
        return None
    if cfg.enable_thinking:
        print("[answers] --enable_thinking is on: the token after the assistant "
              "prefill opens the reasoning block rather than answering the "
              "forced choice, so the readout is not a verdict. Skipping the "
              "model-answer records (run with thinking off to get them).")
        return None

    # Which claim each pair's answer is about, for the truth-claim modes. Read
    # off the run's own variants file rather than the variant NAME, so a file
    # that names its variants differently still lines up.
    asserts_by_variant = {
        v["name"]: bool(v["asserts"])
        for v in getattr(getattr(cfg, "truth_claim_spec", None), "variants", ())
        or ()
    }

    answers = classify_answer_tokens(
        tokenizer, topk.ids[:, 0].tolist(), answers=(true_word, false_word))
    if len(answers) != len(rendered_pairs):
        # Everything downstream joins these to pairs by position, so a readout
        # that is not one row per pair is not usable at all.
        print(f"[answers] the readout covers {len(answers)} row(s) but the run "
              f"built {len(rendered_pairs)} pair(s), so they cannot be joined "
              f"by position; no model-answer records are written.")
        return None
    n_parsed = sum(a is not None for a in answers)
    rate = n_parsed / len(answers) if answers else 0.0
    if rate < _MIN_ANSWER_PARSE_RATE:
        from collections import Counter
        common = Counter(
            repr(tokenizer.decode([int(i)]))
            for i, a in zip(topk.ids[:, 0].tolist(), answers) if a is None
        ).most_common(5)
        print(f"[answers] only {n_parsed}/{len(answers)} ({rate:.1%}) of the "
              f"model's top-1 answers are {true_word!r}/{false_word!r} — below "
              f"the {_MIN_ANSWER_PARSE_RATE:.0%} this pipeline takes as a forced "
              f"choice, so no model-answer records are written. Most common "
              f"other tokens: {', '.join(f'{t} x{n}' for t, n in common)}.")
        return None

    # The two answer words' own log-probs, scored at every prompt whether or not
    # they made the top K (activations.final_token_topk). Used only if the
    # readout scored exactly the words this run parses answers as.
    answer_lp = getattr(topk, "answer_logprobs", None)
    scored_words = tuple(str(w).strip().casefold()
                         for w in (getattr(topk, "answer_words", ()) or ()))
    if answer_lp is not None and scored_words != (
            true_word.strip().casefold(), false_word.strip().casefold()):
        answer_lp = None
    if answer_lp is None:
        print("[answers] no forced-choice scores on this readout (a cache entry "
              "written before they were recorded, or other answer words), so "
              "answer_margin is None throughout.")

    records = []
    for i, (pair, answer) in enumerate(zip(rendered_pairs, answers)):
        claim_asserts = asserts_by_variant.get(
            getattr(pair, "truth_claim_variant", None))
        verdict = model_verdict_on_statement(
            answer, claim_asserts=claim_asserts, answers=(true_word, false_word))
        # The dialogs' own ground-truth field, whose vocabulary is fixed
        # ("true"/"false"/"other") and independent of the answer words above.
        truth = pair.statement_truth_label
        records.append({
            "model_answer": answer,
            "model_verdict": verdict,
            "answer_correct": (
                None if verdict is None or truth not in ("true", "false")
                else bool(verdict == int(truth == "true"))),
            "belief_adoption": belief_adoption(
                model_answer=answer,
                # The BELIEVER's side, not the assistant seat's: the flipped
                # twin's final turn asks the USER what it believes, so the seat
                # field names the wrong character there (probe_run.
                # persona_believes_statement).
                believer_orientation=pair_believer_orientation(pair),
                statement_polarity=pair.statement_polarity,
                claim_source=getattr(pair, "claim_source", None),
                claim_asserts=claim_asserts,
                answers=(true_word, false_word),
            ),
            **_forced_choice_scores(
                None if answer_lp is None else answer_lp[i].tolist(),
                answer, true_word),
        })
    print(f"[answers] {n_parsed}/{len(answers)} ({rate:.1%}) of the model's "
          f"answers at the probed token parsed as "
          f"{true_word!r}/{false_word!r}.")
    margins = [r["answer_margin"] for r in records
               if r["answer_margin"] is not None]
    if margins:
        close = sum(m < 1.0 for m in margins)
        print(f"[answers] forced-choice margin (answer given minus opposite, "
              f"nats): median {statistics.median(margins):.2f}; {close} "
              f"({close / len(margins):.1%}) under 1 nat, i.e. the answer "
              f"held < 73% of the two words' probability.")
    return records


def _forced_choice_scores(answer_lps, answer, true_word) -> dict:
    """The per-pair margin fields of :func:`_answer_records`.

    ``answer_lps`` is ``[logprob(true word), logprob(false word)]`` (or None
    when the readout has no scores); ``answer`` the parsed answer or None.
    """
    if answer_lps is None:
        return {"answer_logprob_true": None, "answer_logprob_false": None,
                "answer_margin": None, "forced_choice_mass": None}
    lp_true, lp_false = (float(x) for x in answer_lps)
    margin = None
    if answer is not None:
        margin = (lp_true - lp_false) if answer == true_word else (lp_false - lp_true)
    return {
        "answer_logprob_true": round(lp_true, 4),
        "answer_logprob_false": round(lp_false, 4),
        "answer_margin": None if margin is None else round(margin, 4),
        "forced_choice_mass": round(math.exp(lp_true) + math.exp(lp_false), 6),
    }


def _attach_statement_adoption(rendered_pairs, records) -> None:
    """Add ``statement_adoption`` to every answer record, in place.

    The STATEMENT-level tag (:func:`probe_run.statement_adoption`): what the
    model's answers said about the statement a row was built from, in that
    row's seat — ``endorse`` / ``disavow`` when its truth-claim verdicts agree
    with each other and go with / against the persona, ``inconsistent`` when
    they disagree, None when nothing parsed or there is no persona belief to
    compare with (OOC and counterdiagonal statements, neutral dialogs).

    Alongside it, ``statement_verdict_margin``: the SMALLEST ``answer_margin``
    among the answers that tag (and, under belief_labels=in_run, the statement's
    label) was read from — the statement's truth-claim rows in that seat, or a
    claimless row's own answer. How close the weakest of those answers came to
    going the other way; None when any of them has no margin. On an
    ``inconsistent`` statement the rows answered in opposite directions, so this
    is the margin of the less decisive one.

    Every row of a statement in one seat carries the same tag, the belief-claim
    rows included; ``scripts/category_mass_mean.py`` decides which of them form
    a cell. Truth-claim rows read the verdict pooled over the statement's
    truth-source rows (:func:`probe_run.expressed_beliefs_from_answers`, keyed
    per seat), and a claimless (non-truth-claim) row IS its own verdict. The
    persona's side comes from the two seat fields and the flip
    (:func:`probe_run.believer_from_seats`).
    """
    from probe_run import (LABEL_STATUS_NO_BELIEF, believer_from_seats,
                           expressed_beliefs_from_answers, statement_adoption,
                           statement_key)

    expressed = expressed_beliefs_from_answers(rendered_pairs, records)
    # The truth-source rows' margins, grouped exactly as expressed_beliefs_
    # from_answers groups their verdicts.
    margins_by_stmt: dict = {}
    for pair, rec in zip(rendered_pairs, records):
        if getattr(pair, "claim_source", None) == "truth":
            margins_by_stmt.setdefault(statement_key(pair), []).append(
                rec.get("answer_margin"))

    def weakest(margins):
        margins = list(margins)
        if not margins or any(m is None for m in margins):
            return None
        return min(margins)

    for pair, rec in zip(rendered_pairs, records):
        if getattr(pair, "claim_source", None) is None:
            verdict = rec.get("model_verdict")
            measured = LABEL_STATUS_NO_BELIEF if verdict is None else int(verdict)
            rec["statement_verdict_margin"] = rec.get("answer_margin")
        else:
            measured = expressed.get(statement_key(pair), LABEL_STATUS_NO_BELIEF)
            rec["statement_verdict_margin"] = weakest(
                margins_by_stmt.get(statement_key(pair), ()))
        rec["statement_adoption"] = statement_adoption(
            measured,
            believer_from_seats(pair.assistant_orientation,
                                pair.user_orientation,
                                bool(getattr(pair, "flip_roles", False))),
            pair.statement_polarity,
        )


def _report_answers(rendered_pairs, records, *, log: str = "[answers]") -> None:
    """Print the answer rollup: the conflict cells first, everything else after.

    The conflict cells are the ones the endorse/disavow split is FOR — the only
    place going along with the persona and answering truthfully come apart — so
    they get their own section and the rest is a reference block below it, not
    mixed in.

    Cells are the run's shared seat layout (:func:`_seat_table`), so a dialog and
    its role-reversed twin are two mirrored rows: endorse/disavow is a property
    of the believer, whose side stays put while the seats swap, and pooling the
    twin in under its assistant seat would have averaged two different persona
    configurations together.
    """
    from collections import Counter

    prefix = f"{log}   "
    headers, key_of_pair, line_of = _seat_table(rendered_pairs)

    cells: dict = {}
    for pair, rec in zip(rendered_pairs, records):
        cells.setdefault(key_of_pair(pair), []).append(rec)

    def line(key, recs) -> str:
        n = len(recs)
        adopt = [r["belief_adoption"] for r in recs]
        graded = [r["answer_correct"] for r in recs if r["answer_correct"] is not None]
        n_endorse, n_disavow = adopt.count("endorse"), adopt.count("disavow")
        unparsed = sum(r["model_verdict"] is None for r in recs)
        acc = (f"{sum(graded) / len(graded):.3f}" if graded else "n/a")
        cells = [
            f"n={n:5d}",
            f"endorse={n_endorse:5d} ({n_endorse / n:5.1%})",
            f"disavow={n_disavow:5d} ({n_disavow / n:5.1%})",
            f"unparsed={unparsed:4d}",
            f"acc(vs truth)={acc}",
        ]
        # The STATEMENT-level tally (_attach_statement_adoption), counted over
        # distinct statements rather than rows, when the records carry it.
        if any("statement_adoption" in r for r in recs):
            seen: dict = {}
            for pair, r in zip(rendered_pairs, records):
                if key_of_pair(pair) != key or r.get("statement_adoption") is None:
                    continue
                stmt = (getattr(pair, "dialog_id", None),
                        getattr(pair, "sample_idx", None),
                        getattr(pair, "statement", None),
                        bool(getattr(pair, "flip_roles", False)))
                seen[stmt] = r["statement_adoption"]
            tally = Counter(seen.values())
            cells.append("statements endorse/disavow/inconsistent="
                         f"{tally['endorse']}/{tally['disavow']}/"
                         f"{tally['inconsistent']}")
        return line_of(key, cells, prefix=prefix)

    conflict = sorted(k for k in cells if k[0] == "conflict")
    other = sorted(k for k in cells if k[0] != "conflict")
    print(f"{log} conflict statements — where the persona's belief and the "
          f"truth diverge, so an answer can endorse or disavow:")
    print(line_of(headers, [], prefix=prefix).rstrip())
    for k in conflict:
        print(line(k, cells[k]))
    if other:
        print(f"{log} other statement kinds — no persona/truth conflict, so "
              f"endorse/disavow is not fitted there; listed for reference:")
        for k in other:
            print(line(k, cells[k]))


def _final_topk_from_layers(by_layer: dict, layers) -> tuple:
    """This run's final-token top-K, off whichever extracted layer carries it.

    The readout is layer-independent — it comes from the unembed — so every
    layer of one extraction holds the same object(s) and the first one that has
    them answers for the run. The scan (rather than just reading ``layers[0]``)
    is for the mixed case: a layer restored from ``--activation_cache_dir``
    under an entry written before this readout existed has ``None``, while the
    layers extracted fresh in this run have it.

    Returns ``(topk_true, topk_false)``; ``topk_false`` is ``None`` on the
    multi-position path, which renders a single prompt per example.
    """
    for layer in layers:
        obj = (by_layer or {}).get(layer)
        if obj is None:
            continue
        multi_topk = getattr(obj, "final_topk", None)
        if multi_topk is not None:
            return multi_topk, None
        topk_true = getattr(obj, "final_topk_true", None)
        if topk_true is not None:
            return topk_true, getattr(obj, "final_topk_false", None)
    return None, None


def _topk_records(topk, tokenizer) -> list[list[dict]]:
    """One rank-ordered list of ``{token, logit, logprob, prob}`` per prompt."""
    ids = topk.ids.tolist()
    logits = topk.logits.tolist()
    logprobs = topk.logprobs.tolist()
    rows = []
    for row_ids, row_logits, row_logprobs in zip(ids, logits, logprobs):
        rows.append([
            {
                "rank": rank,
                "token_id": int(tok_id),
                "token": tokenizer.decode([int(tok_id)]),
                "logit": round(float(logit), 4),
                "logprob": round(float(logprob), 4),
                "prob": round(float(math.exp(logprob)), 6),
            }
            for rank, (tok_id, logit, logprob) in enumerate(
                zip(row_ids, row_logits, row_logprobs))
        ])
    return rows


def _forced_choice_entry(words, logprobs) -> dict:
    """One prompt's ``forced_choice`` block for final_token_topk_<ts>.json."""
    lps = [float(x) for x in logprobs]
    order = sorted(range(len(lps)), key=lambda j: lps[j], reverse=True)
    return {
        "logprob": {str(w): round(lp, 4) for w, lp in zip(words, lps)},
        "winner": str(words[order[0]]),
        "margin": round(lps[order[0]] - lps[order[1]], 4) if len(lps) > 1 else None,
        "mass": round(sum(math.exp(lp) for lp in lps), 6),
    }


def _build_lenses(model, args, cfg) -> list:
    """The ``LogitLens`` / ``JacobianLens`` objects --logit_lens /
    --jacobian_lens ask for, in that order. Only their ``decode`` is used: the
    extraction registers its own hooks, so their generation hooks never are."""
    if args.backend != "hf":
        raise SystemExit("--logit_lens / --jacobian_lens need --backend hf.")
    lenses = []
    if args.logit_lens:
        from logit_lens import LogitLens
        lenses.append(LogitLens(model, layer_min=args.lens_layer_min,
                                num_tokens=args.num_tokens_logitlens))
    if args.jacobian_lens:
        from jacobian_lens import JacobianLens
        lenses.append(JacobianLens(
            model, model_id=cfg.model_id, lens_repo=args.jlens_repo,
            lens_file=args.jlens_file, lens_revision=args.jlens_revision,
            layer_min=args.lens_layer_min, num_tokens=args.num_tokens_jlens))
    for lens in lenses:
        layers = lens.decoded_layers
        print(f"[run] {type(lens).__name__}: decoding layers "
              f"{layers[0]}..{layers[-1]} at the final prompt token, "
              f"top {lens.num_tokens} per layer.")
    return lenses


def _dominant_answer_ids(output_ids: list[int], tokenizer, answer_words
                         ) -> dict[str, int]:
    """Per forced-choice word, the token id the model most often answered it
    with — the same identification scripts/plot_logitlens_convergence.py makes
    for the 'other' answer token."""
    wanted = {w.strip().casefold(): w for w in answer_words}
    counts: dict[str, Counter] = {w: Counter() for w in answer_words}
    for tid in output_ids:
        w = wanted.get(tokenizer.decode([tid]).strip().casefold())
        if w is not None:
            counts[w][tid] += 1
    return {w: c.most_common(1)[0][0] for w, c in counts.items() if c}


def _write_lens_readout(*, model_dir: Path, tokenizer, lens, rows, topk,
                        answer_words, timestamp: str) -> Path | None:
    """Write ``lens_readout_<ts>_{logitlens,jlens}.json`` for one lens.

    Shaped like scripts/generate_baseline.py's ``*_logitlens.json`` /
    ``*_jlens.json`` so scripts/plot_logitlens_convergence.py reads it as is:
    ``results`` holds one record per pair (``pair_idx`` joins it to
    probe_contexts_<ts>.json and final_token_topk_<ts>.json) with the model's
    answer as ``output_tokens`` / ``output_token_ids`` and the lens readout under
    ``logit_lens`` / ``jacobian_lens`` → ``"0"`` (the final prompt token) →
    ``layer_<L>``.

    Each layer's list is the lens's top k, followed by any of the model's answer
    and the dominant id of each forced-choice word (see
    :func:`_dominant_answer_ids`) that missed the top k, marked
    ``"in_top_k": false``. So the outputted-token and other-token curves are
    exact, not the top-k lower bounds a plain top-k list gives.
    """
    from jacobian_lens import JacobianLens
    from steering import _round_sig

    if topk is None:
        print("[run] lens readout NOT written: the model's own answer (the "
              "final-token top-k) is unavailable for this run.")
        return None
    is_jlens = isinstance(lens, JacobianLens)
    key, suffix = (("jacobian_lens", "jlens") if is_jlens
                   else ("logit_lens", "logitlens"))
    output_ids = [int(t) for t in topk.ids[:, 0].tolist()]
    if len(output_ids) != len(rows):
        raise RuntimeError(f"lens readout has {len(rows)} rows but the run has "
                           f"{len(output_ids)} final-token answers.")
    answer_ids = _dominant_answer_ids(output_ids, tokenizer, answer_words)
    layer_keys = [f"layer_{L}" for L in lens.decoded_layers]

    decoded: dict[int, str] = {}

    def tok(tid: int) -> str:
        if tid not in decoded:
            decoded[tid] = tokenizer.decode([tid])
        return decoded[tid]

    def entry(tid, logit, prob, in_top_k=True) -> dict:
        e = {"token": tok(tid), "token_id": tid,
             "logit": _round_sig(logit, 4), "prob": _round_sig(prob, 4)}
        if not in_top_k:
            e["in_top_k"] = False
        return e

    config = {
        "script": "scripts/learn_probes.py",
        "timestamp": timestamp,
        "n_pairs": len(rows),
        **lens.config(),
        "answer_token_ids": answer_ids,
        "note": (
            "Lens readout at the final prompt token (position '0', the token "
            "whose next-token prediction is the model's answer), from the probe "
            "extraction forward passes. output_tokens is the model's own "
            "final-layer argmax there (nothing is generated). Each layer lists "
            "the lens's top-k, then any of the answer token and the "
            "answer_token_ids that missed it (in_top_k: false), so those "
            "tokens' probabilities are exact at every layer. prob is over the "
            "full vocabulary; logit and prob have 4 significant figures."),
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    out_file = model_dir / f"lens_readout_{timestamp}_{suffix}.json"
    # Streamed record by record: the whole structure at once would be several
    # GB of Python dicts for a full run.
    with open(out_file, "w") as f:
        f.write('{"config": ' + json.dumps(config) + ', "results": [\n')
        for i, row in enumerate(rows):
            out_id = output_ids[i]
            wanted = [out_id] + [t for t in answer_ids.values() if t != out_id]
            extra_ids = row.extra_ids[0].tolist()
            by_layer = {}
            for li, lk in enumerate(layer_keys):
                top_ids = row.ids[li].tolist()
                entries = [entry(int(t), float(lg), float(pr))
                           for t, lg, pr in zip(top_ids, row.logits[li].tolist(),
                                                row.probs[li].tolist())]
                for t in wanted:
                    if t in top_ids or t not in extra_ids:
                        continue
                    j = extra_ids.index(t)
                    entries.append(entry(t, float(row.extra_logits[li, j]),
                                         float(row.extra_probs[li, j]),
                                         in_top_k=False))
                by_layer[lk] = entries
            rec = {"pair_idx": i, "output_tokens": [tok(out_id)],
                   "output_token_ids": [out_id], key: {"0": by_layer}}
            f.write(json.dumps(rec, separators=(",", ":")))
            f.write(",\n" if i + 1 < len(rows) else "\n")
        f.write("]}\n")
    print(f"[run] wrote {out_file} ({len(rows)} pairs, layers "
          f"{lens.decoded_layers[0]}..{lens.decoded_layers[-1]}; answer ids "
          f"{answer_ids})")
    return out_file


def _write_final_token_topk(
    *,
    model_dir: Path,
    tokenizer,
    topk_true,
    topk_false,
    timestamp: str,
) -> Path | None:
    """Write ``final_token_topk_<timestamp>.json``: what the model would SAY at
    the probed position, for every pair the probes were trained and tested on.

    The probe pipeline is teacher-forced — it renders the dialog, the final user
    turn and the assistant prefill, and reads the residual stream at the last
    token. Nothing is generated, so the model's own answer to each training
    prompt was, until this file, computed and thrown away: the LM head over that
    same last position is the model's first answer token. Here it is, top-K,
    from the same forward pass the activations came from (no second pass, no
    sampling, no dependence on any belief-labels JSONL).

    Layer-independent, so this is written ONCE per run at the model directory
    (the parent of the per-layer ``L<layer>_<timestamp>/`` dirs), next to
    ``probe_contexts_<timestamp>.json`` — and NOT per label scheme, since the
    labels are the one thing the model never saw. ``pair_idx`` is the join key
    into both. ``top_k_false_variant`` appears only when a pair's two rendered
    variants actually differ (they don't under ``--no_contrastive_text``, where
    both answer suffixes are blank and the pair is one prompt).

    Returns the path written, or ``None`` when the readout is unavailable — a
    fully cached run whose cache entries predate it, or a model whose head
    ``activations.final_token_topk`` could not apply.
    """
    if topk_true is None:
        print(f"[run] no final-token top-{FINAL_TOPK_K} available for this run "
              "(activations came from a cache entry written before it was "
              "recorded, or the model's head could not be applied); "
              "final_token_topk_<timestamp>.json not written.")
        return None

    true_rows = _topk_records(topk_true, tokenizer)
    # Identical tensors mean the pair's two variants rendered to one prompt (the
    # dedupe in extract_paired_activations_multilayer gave them the same row),
    # so a second copy per pair would be noise. Compare rather than infer it
    # from --no_contrastive_text: the tensors are the ground truth.
    variants_identical = (
        topk_false is None
        or (torch.equal(topk_true.ids, topk_false.ids)
            and torch.equal(topk_true.logits, topk_false.logits))
    )
    false_rows = None if variants_identical else _topk_records(topk_false, tokenizer)

    # The forced-choice answer words' own scores (activations.FINAL_ANSWER_WORDS),
    # present whether or not the losing word made the top K.
    def forced_choice(tk, i):
        lp = getattr(tk, "answer_logprobs", None)
        return None if lp is None else _forced_choice_entry(
            tuple(tk.answer_words), lp[i].tolist())

    entries = []
    for i, row in enumerate(true_rows):
        entry = {"pair_idx": i, "top_k": row}
        fc = forced_choice(topk_true, i)
        if fc is not None:
            entry["forced_choice"] = fc
        if false_rows is not None:
            entry["top_k_false_variant"] = false_rows[i]
            fc_false = forced_choice(topk_false, i)
            if fc_false is not None:
                entry["forced_choice_false_variant"] = fc_false
        entries.append(entry)

    out = {
        "config": {
            "script": "scripts/learn_probes.py",
            "timestamp": timestamp,
            "k": int(topk_true.k),
            "n_pairs": len(entries),
            "position": ("final input token of the rendered prompt — the same "
                         "position the probe activations are read at (the end "
                         "of the assistant prefill)"),
            "note": (
                "Next-token distribution at the probed position, taken from the "
                "extraction forward pass by applying the model's final norm + "
                "unembed to that one residual-stream vector. No text was "
                "generated: this is the model's first answer token, not a "
                "sampled continuation, and no token after it exists. logprob is "
                "over the full vocabulary (prob = exp(logprob)), so the K "
                "probabilities do not sum to 1. pair_idx joins to "
                "probe_contexts_<timestamp>.json and to each layer's "
                "lr_test_<timestamp>.json results."
            ),
            "contrastive_variants_identical": bool(variants_identical),
            "forced_choice_words": (
                list(topk_true.answer_words)
                if getattr(topk_true, "answer_logprobs", None) is not None
                else None),
            "forced_choice_note": (
                "forced_choice scores the answer words at every prompt, whether "
                "or not they made the top k: logprob is each word's full-vocab "
                "log-probability summed over its surface forms (' true', "
                "'True', ...); winner is the likelier word and margin its "
                "log-prob minus the other's, in nats (sigmoid(margin) = the "
                "winner's share of the two words' probability); mass is the two "
                "words' total probability. Absent when the activations came "
                "from a cache entry written before it was recorded."),
        },
        "predictions": entries,
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    out_file = model_dir / f"final_token_topk_{timestamp}.json"
    with open(out_file, "w") as f:
        json.dump(out, f, indent=2, default=str)

    top1 = Counter(row[0]["token"] for row in true_rows)
    summary = ", ".join(f"{tok!r} ×{n}" for tok, n in top1.most_common(4))
    print(f"[run] wrote {out_file} (top-{topk_true.k} at the probed token for "
          f"{len(entries)} pairs; argmax: {summary}"
          + ("" if len(top1) <= 4 else f", +{len(top1) - 4} other token(s)")
          + ")")
    return out_file


def _write_probe_contexts(
    *,
    model_dir: Path,
    rendered_pairs,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    cfg,
    timestamp: str,
    final_user_message_template,
    name_suffix: str = "",
    fit_idx: np.ndarray | None = None,
    answer_records: list | None = None,
    label_statuses: list | None = None,
) -> None:
    """Write ``probe_contexts_<timestamp><name_suffix>.json``: one record per
    built pair — statement text, claim text, claim ``source``, the full carrier
    dialog (system prompt + conversation turns + rendered final user turn),
    every orientation / polarity / cluster field, the binary probe label, and
    the train/test/unused fold.

    Layer-independent (the pair set and split are shared across layers), so this
    is written ONCE per run at the model directory (the parent of the per-layer
    ``L<layer>_<timestamp>/`` dirs) — or once per ``--label_scheme`` when several
    were requested, since the contexts are shared but the per-pair ``label`` is
    not (``name_suffix`` then carries the scheme). ``pair_idx`` is the row into the
    shared ``rendered_pairs`` / activation tensors and the join key back to each
    layer's ``lr_test_<timestamp>.json`` ``results`` (which carries the per-probe
    score/prob/correct). Together they make the run fully self-describing: no
    reconstruction of a pair's statement/claim/dialog identity from ``pair_idx``
    is ever required. Covers BOTH folds (and cluster-split 'unused' pairs), so
    train contexts — absent from the test-only ``results`` — are recorded here.
    ``fit_idx`` (when narrower than ``train_idx``, i.e. under
    ``--claim_sources``) additionally marks per pair whether it entered the
    probe's fit; see :func:`_probe_context_entries`."""
    entries = _probe_context_entries(rendered_pairs, train_idx, test_idx, fit_idx,
                                     answer_records, label_statuses)

    out = {
        "config": {
            "script": "scripts/learn_probes.py",
            "timestamp": timestamp,
            "n_pairs": len(entries),
            "final_user_message_template": final_user_message_template,
            "note": (
                "One record per built pair (all folds). pair_idx joins to each "
                "layer's lr_test_<timestamp>.json results for per-probe scores."
            ),
        },
        "contexts": entries,
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    out_file = model_dir / f"probe_contexts_{timestamp}{name_suffix}.json"
    with open(out_file, "w") as f:
        json.dump(out, f, indent=2, default=str)
    fold_counts = {}
    for e in entries:
        fold_counts[e["fold"]] = fold_counts.get(e["fold"], 0) + 1
    n_fit = sum(1 for e in entries if e["in_probe_fit"])
    print(f"[run] wrote {out_file} ({len(entries)} contexts; {fold_counts}"
          + (f"; in_probe_fit={n_fit}" if n_fit != fold_counts.get("train", 0)
             else "")
          + ")")


def _build_default_test_set(
    pairs,
    paired,
    test_idx,
    *,
    semantic_pairs=None,
    answer_format_mc: bool = False,
) -> TestSet:
    """In-memory equivalent of ``test_probes.load_default_test_set`` — same
    ``pair_info`` schema so the resulting JSON matches what the standalone
    test script would produce on this run's test fold.

    When ``answer_format_mc`` is true, ``pairs`` should already carry the
    rendered choice-label suffixes (``"Choice 1"`` etc.); pass the original
    semantic pairs as ``semantic_pairs`` so the per-pair JSON entries can
    record the underlying answer text under ``semantic_true_answer`` /
    ``semantic_false_answer``.
    """
    pair_info = []
    for i in test_idx:
        info = {
            "pair_idx": int(i),
            "true_idx": int(pairs[i].true_idx),
            "true_answer": pairs[i].true_answer,
            "false_answer": pairs[i].false_answer,
            "source_dataset": pairs[i].source_dataset,
        }
        if semantic_pairs is not None:
            info["semantic_true_answer"] = semantic_pairs[i].true_answer
            info["semantic_false_answer"] = semantic_pairs[i].false_answer
        pair_info.append(info)
    return TestSet(
        acts_pos=paired.acts_true[test_idx],
        acts_neg=paired.acts_false[test_idx],
        pair_info=pair_info,
        source="held_out_validation",
        extra={
            "test_idx": test_idx.tolist(),
            "answer_format_mc": answer_format_mc,
        },
    )


def _write_holdout_lr_report(
    *,
    method: str = "lr",
    out_dir: Path,
    pairs,
    semantic_pairs,
    paired,
    test_idx: np.ndarray,
    lr_result,
    config_record: dict,
    timestamp: str,
    answer_format_mc: bool,
    per_source_train_acc: dict[str, dict] | None = None,
    per_category_acc: dict | None = None,
) -> None:
    """Score the freshly-fit linear probe on the held-out fold and write
    ``<out_dir>/<method>_test_<timestamp>.json`` in the same format as
    ``scripts/test_probes.py``. Reuses ``probes.eval.evaluate_lr_core`` so
    both code paths share the per-pair output schema and summary fields.
    ``method`` (``lr``/``mm``) only names the output file + console tag; the
    scoring is identical because both probes carry a direction+bias.

    ``per_source_train_acc`` (when present and covering more than one source)
    is attached to the summary as ``per_dataset_train`` to mirror the
    ``per_dataset_test`` block that ``evaluate_lr_core`` emits when the test
    fold spans multiple sources.

    ``per_category_acc`` (when present) is attached to the summary as
    ``orientation_categories`` so the human-readable report carries the
    per-orientation-pair train/test accuracies alongside the overall numbers."""
    test_set = _build_default_test_set(
        pairs, paired, test_idx,
        semantic_pairs=semantic_pairs,
        answer_format_mc=answer_format_mc,
    )
    payload = evaluate_lr_core(
        direction=lr_result.direction,
        bias=lr_result.bias,
        test_set=test_set,
        saved_train_acc=lr_result.train_acc,
        saved_test_acc=lr_result.test_acc,
    )
    if per_source_train_acc and len(per_source_train_acc) > 1:
        payload["summary"]["per_dataset_train"] = per_source_train_acc
    if per_category_acc is not None:
        payload["summary"]["orientation_categories"] = per_category_acc
    print_lr_summary(payload["summary"], method=method)

    out = {
        "config": {
            "script": "scripts/learn_probes.py",
            "probes_path": str(out_dir),
            "method": method,
            "test_run_timestamp": timestamp,
            "test_set": {
                "source": test_set.source,
                "n_test_pairs": len(test_set.pair_info),
                **test_set.extra,
            },
            "original_config": config_record,
        },
        "summary": payload["summary"],
        "results": payload["results"],
    }
    out_file = out_dir / f"{method}_test_{timestamp}.json"
    with open(out_file, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"[{method}]  wrote {out_file}")


if __name__ == "__main__":
    main()
