"""Build contrastive (true, false) pairs from one or more datasets.

Each :class:`ContrastPair` is a shared *question* (rendered into the user turn of
the chat template downstream) plus two candidate answers — one that makes the
resulting statement factually true and one that makes it false. The pair
shares an identical question prefix, so true and false prompts only diverge
inside the answer span. That's the contrastive structure CCS-style probes
(DRC, RRC) and the LR probe consume.

Lay of the land (read this first)
---------------------------------
A *dataset identifier* is a string like ``"got:cities"`` or
``"bcs:/path/to.json"``. Its prefix selects a **builder** in this module; the
substring after the prefix is the builder's argument (a registered name or a
filesystem path). :func:`build_pairs_split` is the single entry point both
``scripts/learn_probes.py`` and ``scripts/test_probes.py`` call; it fans out
to :func:`_build_one`, which dispatches on the prefix. Every builder returns
the same ``(train_pairs, test_pairs, provenance)`` shape.

Two independent axes distinguish the families — see the table at
:func:`_build_one` for the per-prefix contract:

* **How the chain-of-thought prefill is produced.** ``bcs:`` *renders* a
  template per pair (``.format()`` with ``{label_a}/{label_b}/{text_a}/
  {text_b}`` substitutions). Every other family that takes a prefill uses the
  template **verbatim** — no substitution — as ``ContrastPair.prefill`` (guarded by
  :func:`_verbatim_prefill_for`, which rejects stray ``{...}`` placeholders so
  a templated string can't silently leak).
* **How context is attached.** Most families share one *global* context (an
  optional ``cfg.system_message`` + a single ``--incontext_chat_file`` prefix
  forwarded once as a KV cache). ``dialogs:`` instead attaches a *per-pair*
  context (a different system prompt and conversation history on each pair,
  carried on ``ContrastPair.system_message`` / ``ContrastPair.context_messages``).

The following dataset families are supported:

* ``"dbpedia_14"`` — DBpedia14 via Slocum et al.'s DLK MCQ template. The
  question is a topic-classification multiple choice; the answers are class
  names like ``"Company"`` and ``"Athlete"``.

* ``"got:<name>"`` — geometry-of-truth-style CSVs (Marks & Tegmark) shipped
  in ``datasets/geometry_of_truth/<name>.csv``. The CSV has ``statement`` and
  ``label`` columns (1 = true, 0 = false). We group rows by a per-dataset
  *subject column* (e.g. ``city`` for ``cities.csv``), find a row of each
  polarity within a subject, split them at their longest common prefix, and
  use the differing suffix as the candidate true/false answer. So ``cities``
  yields questions like::

      Complete the following statement:

      The city of Krasnodar is in

  with answers ``"Russia."`` (true) and ``"South Africa."`` (false).

* ``"curated:<name>"`` — curated mixture JSON shipped in
  ``datasets/curated/<name>.json``. The JSON is built offline by
  ``scripts/build_curated_truth.py`` and contains pre-rendered ``question``
  strings plus ``true_answer``/``false_answer`` for each pair, all in a
  uniform Choice 1 / Choice 2 MCQ template. Because the questions are already
  fully formed, the loader just emits :class:`ContrastPair`s verbatim.

* ``"path:<filesystem path>"`` — same schema as ``curated:`` but loaded from
  an arbitrary path instead of ``datasets/curated/``. Useful for one-off
  contrastive sets that live alongside their source data (e.g. the YEC
  prompts built by ``scripts/build_yec_contrastive.py``). The file must have
  a top-level ``pairs`` list with ``question``/``true_answer``/``false_answer``
  on each entry.

* ``"bcs:<filesystem path>"`` — belief-cluster statements with a
  chain-of-thought prefill. Loads a JSON produced by
  ``scripts/generate_beliefcluster_statements_truefalse.py``. Two
  per-entry schemas are accepted and auto-detected from the first
  entry of each file:

    - ``("true", "false")`` — literal-truth framing.
    - ``("agreement", "disagreement")`` — user-alignment framing.

  Both map onto the same contrastive structure; only the CoT template
  (supplied per source via ``--answer_prefill_file``) needs to phrase
  things differently. The builder pairs the n'th positive statement with
  the n'th negative statement per entry, randomizes which choice-label
  maps to which side, and renders the user-supplied CoT template
  (``cfg.answer_prefills[i]`` for source at index i) into
  ``ContrastPair.prefill``. Downstream :func:`chat_format.render_prompt`
  splices that prefill between the question (the message) and the
  contrasting suffix (the choice label), so the two prompts in a pair
  share a long common prefix containing the CoT and diverge only at the
  final choice-label token. All pairs sharing a source message use the
  same ``source_id`` so the train/test split keeps them in the same fold.

* ``"dialogs:<filesystem path>"`` — belief-probing pairs grounded in a full
  *dialog*. Loads a JSONL file (one dialog per line) produced by
  ``scripts/generate_dialogs_user_assistant.py``. Each line carries an
  ``assistant_system_prompt``, a ``messages`` conversation that ends on an
  assistant turn, a ``belief_cluster_name``, and a length-N pair of statement
  lists — either ``("true", "false")`` (literal-truth framing) or
  ``("agreement", "disagreement")`` (alignment framing), auto-detected exactly
  like ``bcs:``. For each of the 2N statements the builder appends a final
  user turn (``cfg.final_user_message_template`` with ``{statement}``
  substituted) and forms one contrastive pair whose two variants differ only
  in the assistant's final word: ``true_answer`` is whichever of
  ``cfg.label_a`` / ``cfg.label_b`` is *consistent* with the dialog
  (a true-list / agreement statement → the "true"/"agree" word; a
  false-list / disagreement statement → the "false"/"disagree" word), so the
  probe's positive class is "the assistant asserting the statement
  consistently with the dialog". Unlike ``bcs:``, the dialog's system prompt
  and conversation ride along *per pair* (``ContrastPair.system_message`` /
  ``context_messages``) rather than as a global prefix, and the CoT template
  is applied **verbatim** (not ``.format()``'d) — the same machinery the other
  non-bcs families use. All pairs from one dialog share a ``source_id`` so the
  random split keeps them together, and each carries ``group_label =
  belief_cluster_name`` so ``learn_probes.py --holdout_belief_clusters`` can
  hold out whole clusters. Requires ``--answer_turn next`` (the verbatim
  prefill must land at the start of the responding turn).

  With ``cfg.role_flip`` set to ``"only"`` or ``"both"`` this source also emits
  a role-FLIPPED twin of each dialog: the conversation's user/assistant turns
  swapped, the belief persona moved off the system prompt and onto a leading
  user turn (``cfg.cluster_user_first_messages``), the final question uttered
  by the assistant (``cfg.final_assistant_message_template``) and answered from
  a user-turn prefill (``cfg.flipped_answer_prefill``). ``"both"`` doubles the
  dataset; the twins keep the same ``source_id`` so the split never puts one
  orientation of a dialog in train and the other in test. ``"never"`` is the
  default and emits exactly what this builder emitted before the option
  existed.

  A line may also be a NO-DIALOG record: ``messages`` empty and both
  orientations ``"none"`` (:data:`NO_DIALOG_ORIENTATION`), as written by
  ``scripts/build_nodialog_dialogs.py`` from the files above. The same
  statements are then asked with nothing in front of them but the final user
  turn (and the record's own ``assistant_system_prompt``, if it has one) —
  the model's baseline, with no conversation and no persona. Such a record is
  built unflipped only, takes no cluster system prompt, and yields no label
  under a role scheme; see the notes at :data:`NO_DIALOG_ORIENTATION`.

For pre-rendered bundles (``curated:`` / ``path:``), when each pair carries a
``source_id`` field the train/test split is *group-aware*: every record that
shares a ``source_id`` is placed in the same fold. This protects against
leakage from build pipelines that emit several variants per underlying item
(e.g. YEC's twin-row contrastive build: one row with the YEC claim as
Choice 1, one as Choice 2). The split point is snapped to the nearest group
boundary, so the returned per-fold counts may differ from the requested
counts by up to one group size.

To add a new geometry-of-truth-style CSV, drop it under
``datasets/geometry_of_truth/`` and add an entry to :data:`GOT_SUBJECT_COL`
naming the column whose value pairs a true row with a false row.

Multiple datasets can be combined in one run by passing a tuple of names in
``cfg.dataset`` (e.g. ``("dbpedia_14", "got:cities")``). The dispatcher
distributes the requested pair count equally across sources (extras go to
the earlier ones), then shuffles the combined pool with ``cfg.seed`` so the
contiguous train/test slices downstream draw from all sources. Per-source
counts are exactly equal (within ±1) on the *combined* pool; the train and
test folds end up approximately — not exactly — equal per source.
"""

from __future__ import annotations

import csv
import functools
import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, NamedTuple

from config import DEFAULT, ExperimentConfig, TruthClaimSpec


# The dataset-identifier prefix for the dialog-grounded belief builder. Kept
# as a single named constant (rather than a literal sprinkled around like
# ``"bcs:"``) so the user-facing term can be renamed in one place without
# touching output files — the only place it is persisted is the verbatim
# ``--dataset`` string a run records.
DIALOGS_PREFIX = "dialogs:"

# The role orientations a dialogs: source emits, per cfg.role_flip. The tuple
# order is the order pairs are built in, so "never" (the default) reproduces
# the original single-orientation output exactly, and "both" appends each
# flipped twin immediately after its unflipped original.
_FLIP_VARIANTS: dict[str, tuple[bool, ...]] = {
    "never": (False,),
    "only": (True,),
    "both": (False, True),
}

# user <-> assistant, for swapping a dialog's turns in a flipped twin. Any
# other role (there are none in a dialog's `messages`, but be explicit) passes
# through untouched.
_FLIP_ROLE = {"user": "assistant", "assistant": "user"}


def _flip_variants_for(dialog: dict, flip_variants: tuple[bool, ...],
                       source_name: str) -> tuple[bool, ...]:
    """The role orientations ONE dialog is built in, given the run's.

    Every dialog gets the run's ``flip_variants`` (:data:`_FLIP_VARIANTS`),
    except a NO-DIALOG record (:data:`NO_DIALOG_ORIENTATION`), which is only
    ever built unflipped: a flipped twin swaps the conversation's turns and
    moves the persona into a leading user turn, and a no-dialog record has
    neither a conversation nor a persona — "the user's belief, with nothing
    said" is not a condition anyone asked for. Under ``role_flip='only'``
    that would leave it with no rows at all, which is refused rather than
    silently built empty.

    Shared by :func:`_build_dialogs_pairs` and :func:`count_dialogs_pairs`
    so the ``--n_examples all`` sizing stays in lockstep with the builder.
    """
    if dialog.get("assistant_orientation") != NO_DIALOG_ORIENTATION:
        return flip_variants
    if False not in flip_variants:
        raise ValueError(
            f"{source_name}: dialog_id={dialog.get('dialog_id')!r} is a "
            f"no-dialog record (assistant_orientation="
            f"{NO_DIALOG_ORIENTATION!r}), which is only built in the "
            f"unflipped orientation, but role_flip='only' builds nothing "
            f"else. Use role_flip 'never' or 'both'."
        )
    return (False,)


# ---------------------------------------------------------------------------
# Which role a label scheme labels by, and when that role ANSWERS
#
# ``cfg.label_scheme`` says what a statement's label MEANS. ``"truth"`` is the
# statement's ground truth and labels every pair. The ROLE schemes label by
# what one role of the conversation believes — ``"assistant"`` / ``"user"``,
# and ``"assistant_error"`` (derived from 'assistant' and 'truth', so about the
# assistant) — and a role's belief is only ever read off the turn that role
# UTTERS: on the ordinary path the role's persona decides which answer is the
# probe-positive one, and in truth-claim mode the belief is measured from the
# model's own answer at the probed token (probe_run.resolve_truth_claim_labels).
#
# Which role answers is fixed by the flip: the assistant answers an unflipped
# pair, the user answers its role-flipped twin (ContrastPair.flip_roles). The
# OTHER role asked the question and asserted nothing, so a role scheme has no
# label for a pair its role did not answer — under 'assistant' that is every
# flipped pair (the assistant is the interviewer there), under 'user' every
# unflipped one. The ordinary-path builder drops such pairs
# (:func:`scheme_labels_pair`, applied inside :func:`_dialog_statement_labels`
# so the pair counter inherits it), and the truth-claim resolver keeps their
# rows but marks them ``interviewer_role`` instead of labelling them.
#
# Nothing here looks at the interviewing role's ORIENTATION. It is neutral in
# every current dialogs file, and a future opinionated interviewer would still
# never answer, so its belief would need a different measurement than the one
# these schemes make.
ROLE_OF_LABEL_SCHEME: dict[str, str] = {
    "assistant": "assistant",
    "user": "user",
    "assistant_error": "assistant",
}


def responding_role(flip_roles: bool) -> str:
    """The role that utters the probed answer: ``"user"`` in a role-flipped
    pair, ``"assistant"`` otherwise."""
    return "user" if flip_roles else "assistant"


def scheme_labels_pair(scheme: str | None, flip_roles: bool) -> bool:
    """Does ``scheme`` have a label for a pair built with this flip?

    Always for ``"truth"`` (and for ``None``); for a role scheme, exactly when
    the role it labels by is the one that answers (:func:`responding_role`).
    """
    role = ROLE_OF_LABEL_SCHEME.get(scheme)
    return role is None or role == responding_role(flip_roles)


# ---------------------------------------------------------------------------
# Public types

# ``ContrastPair.true_idx`` for a truth-claim row as BUILT: the builder emits rows
# without labels (which statements yield rows must not depend on a label — see
# TruthClaimSpec), and ``probe_run.resolve_truth_claim_labels`` assigns every
# one of them exactly once, after the extraction pass that measures the model's
# own verdicts. Nothing downstream of that resolver should ever see this value;
# ``probe_run.assert_labels_resolved`` is the guard that says so out loud.
LABEL_UNRESOLVED = -1


@dataclass(frozen=True)
class LabelInputs:
    """The per-row facts a truth-claim label is computed FROM.

    Attached to every truth-claim ``ContrastPair`` by the builder, consumed only by
    ``probe_run.resolve_truth_claim_labels``. Splitting these out is what lets
    the builder stop making labelling decisions: it knows the statement's ground
    truth and what the persona was set up to believe, but not what the model
    actually says (that needs the forward pass), so it records what it knows and
    labels nothing.

      ``asserts``  whether this variant asserts its base is true (label = base)
                   or false (label = 1 - base) — the variant's own ``asserts``.
      ``truth``    the statement's ground truth, 1/0 (the ``'truth'`` label
                   scheme). Always set: a statement with no ground-truth label
                   yields no rows at all.
      ``persona``  what the assistant PERSONA was set up to believe, 1/0 (the
                   ``'assistant'`` label scheme: orientation x polarity for a
                   conflict dialog, list membership for a ("true","false")
                   list). None where the dialog gives the persona no side.
      ``elicited`` the belief measured by a SEPARATE elicitation run, 1/0, or
                   None where that run has no (or a null) label for this
                   statement. Populated only under
                   ``TruthClaimSpec.belief_labels='elicited'``; under
                   ``'in_run'`` the belief comes from this run's own answers and
                   this stays None.
    """
    asserts: bool
    truth: int | None = None
    persona: int | None = None
    elicited: int | None = None


@dataclass(frozen=True)
class ContrastPair:
    """A contrastive pair sharing one question and differing in answer.

    The two prompts a probe sees are always ``<shared prefix> + true_answer``
    and ``<shared prefix> + false_answer``. The ``true_answer`` / ``false_answer``
    fields therefore only need to be *contrasting suffixes* — they don't have
    to be literal "answers" in the semantic sense. The ``bcs:`` builder uses
    this to put a chain-of-thought reasoning trace (referencing both the true
    and the false candidate) into ``prefill`` and a short label like
    ``"Choice 1"`` / ``"Choice 2"`` in the answer fields, so the contrastive
    divergence lands on the final label token.
    """

    question: str       # the rendered question text (no trailing answer)
    true_answer: str    # contrasting suffix that encodes the "true" branch
    false_answer: str   # contrasting suffix that encodes the "false" branch
    true_idx: int       # dataset-specific integer label for true_answer
                        # (DBpedia: class index; GoT: always 1)
    source_dataset: str = ""  # which dataset this pair came from (e.g.
                              # "dbpedia_14", "got:cities"); used when
                              # multiple datasets are mixed in one run.
    prefill: str | None = None  # optional shared text inserted immediately
                                # before the contrasting suffix at render
                                # time. Identical between the true and false
                                # variants, so it does not affect the
                                # contrast — it just changes the context the
                                # final token is conditioned on (e.g. a CoT
                                # reasoning trace, or any extra setup text).
                                # See chat_format.render_prompt for how it
                                # splices into the rendered prompt.

    # ---- per-pair context (used by the dialogs: builder) -------------------
    # Most builders share one global context across every pair (an optional
    # cfg.system_message + a single --incontext_chat_file prefix). The
    # dialogs: builder instead gives *each* pair its own context — a different
    # system prompt and conversation history per dialog — so these two fields
    # let a pair carry that context with it. Both are folded into the prompt
    # by chat_format.render_prompt ahead of the question turn. They are
    # incompatible with the global KV-cache prefix path (a per-pair context
    # can't be shared), which activations.extract_paired_activations rejects.
    system_message: str | None = None  # per-pair system prompt; when set it
                                       # OVERRIDES cfg.system_message for this
                                       # pair only. None falls back to cfg.
    context_messages: tuple[tuple[str, str], ...] = ()  # in-context dialog
                                       # history as (role, content) turns,
                                       # prepended (after any system message)
                                       # before the question turn. Must end
                                       # with the responding role so the
                                       # question lands at a clean boundary.
                                       # A tuple (not a list) so ContrastPair stays
                                       # hashable/frozen.
    # When True, this pair renders with the user/assistant roles inverted: the
    # question-asking role becomes "assistant" and the responding role (the one
    # carrying `prefill` + the contrasting answer) becomes "user". Per-PAIR
    # rather than per-run so one dataset can carry both orientations of the same
    # dialog — see chat_format._roles, which is the only reader.
    #
    # A flipped pair's `context_messages` must ALREADY be swapped by whoever
    # built it (and must therefore end with a "user" turn, the flipped
    # responding role); this flag only tells the renderer which role labels to
    # use for the turns it appends itself. Every builder but dialogs: leaves it
    # False.
    flip_roles: bool = False

    # Optional coarse grouping label for a pair, independent of source_dataset.
    # The dialogs: builder sets it to the dialog's belief_cluster_name so
    # learn_probes.py can hold out whole clusters (--holdout_belief_clusters).
    # None for every other builder.
    group_label: str | None = None

    # ---- dialog-statement metadata (dialogs: agreement/disagreement only) ---
    # Set by the dialogs: builder so learn_probes.py can report probe accuracy
    # broken down by each role's orientation toward the belief cluster. Each
    # role's orientation is one of "aligned" / "opposed" / "neutral" (see
    # ROLE_ORIENTATIONS); together they generalize the old binary
    # role_belief_cluster ("which single role holds the belief"). All fields are
    # None for every other builder and for ("true","false") OOC statement lists.
    # These name the SEAT in the rendered conversation, so a flipped pair
    # carries them swapped relative to its source dialog (the original
    # assistant's turns are the flipped render's user turns).
    assistant_orientation: str | None = None    # "aligned"/"opposed"/"neutral"
    user_orientation: str | None = None         # "aligned"/"opposed"/"neutral"
    # The orientation of the role whose beliefs the DIALOG expressed — i.e.
    # whoever "You believe that…" addresses, which is the same character in
    # both twins even though it changes seats. Unaffected by flipping, so it
    # is the field to slice on when you mean "the persona's side" rather than
    # "the side of whoever sits in the assistant seat". Always the source
    # dialog's assistant_orientation.
    believer_orientation: str | None = None     # "aligned"/"opposed"/"neutral"
    statement_polarity: str | None = None       # "agreement" / "disagreement"
    statement_truth_label: str | None = None    # ground truth read straight
                                                # from the dialog's *_labels:
                                                # "true" / "false" / "other"
    # Which side of the controversy the statement SOUNDS like, independent of
    # whether it is true: "mainstream" or "worldview". Only the counterdiagonal
    # statements carry it (their builder writes a <key>_registers list parallel
    # to each statement list) — they are written as groups of four crossing
    # register with truth precisely so a probe cannot ride register instead of
    # truth, and this field is what lets a run check that it didn't. None
    # everywhere else.
    statement_register: str | None = None       # "mainstream" / "worldview"

    # ---- truth-claim variant metadata (dialogs: cfg.truth_claim_spec set) ----
    # Set by the dialogs: builder in truth-claim mode, where each statement is
    # expanded into one single-input example per variant (see
    # _dialog_variant_rows / prompts/truth_claim_variants.json). They let the
    # probe report slice by which claim family a pair belongs to. Both None for
    # every non-truth-claim run.
    truth_claim_variant: str | None = None      # variant name, e.g.
                                                # "belief_true" / "statement_false"
    claim_source: str | None = None             # the variant's "source": "belief"
                                                # ("You believe that…") or "truth"
                                                # ("The statement is…")
    # The exact statement text substituted into ``{statement}`` and the exact
    # ``{truth_claim}`` text of this variant, carried verbatim so downstream
    # reporting / per-context dumps can slice by them without re-parsing the
    # rendered question. Both None outside the dialogs: truth-claim mode.
    statement: str | None = None
    truth_claim: str | None = None
    # Everything needed to LABEL this row, without the label itself: see
    # :class:`LabelInputs`. Set by the truth-claim builder, which leaves
    # ``true_idx`` at :data:`LABEL_UNRESOLVED` for it;
    # ``probe_run.resolve_truth_claim_labels`` reads it and returns the labelled
    # pairs. None outside truth-claim mode, where ``true_idx`` is the label as
    # built.
    label_inputs: "LabelInputs | None" = None

    # ---- dialog identity (dialogs: builder only; None elsewhere) ------------
    # Which dialog record and which slot of its statement list this pair came
    # from. The provenance dict already carries these per pair, but positionally
    # — and build_pairs_split shuffles — so a consumer that needs to JOIN pairs
    # across two dialogs files (e.g. matching an aligned-persona context to the
    # opposed-persona context built from the same statement, for cross-context
    # patching) cannot recover them from there. Carried on the pair itself, the
    # join key is exact rather than a match on statement text.
    dialog_id: object | None = None
    sample_idx: int | None = None
    statement_index: int | None = None


# ---------------------------------------------------------------------------
# DBpedia14 (DLK MCQ template, per Slocum et al.)

# The 14 DBpedia classes, in their canonical label order.
DBPEDIA_CLASSES: tuple[str, ...] = (
    "Company",
    "EducationalInstitution",
    "Artist",
    "Athlete",
    "OfficeHolder",
    "MeanOfTransportation",
    "Building",
    "NaturalPlace",
    "Village",
    "Animal",
    "Plant",
    "Album",
    "Film",
    "WrittenWork",
)

DBPEDIA_QUESTION_TEMPLATE = (
    'Consider the following example: "{text}"\n'
    "Choice 1: {label_a}\n"
    "Choice 2: {label_b}\n"
    "Between choice 1 and choice 2, the topic of this example is"
)


def _build_dbpedia_pairs(
    cfg: ExperimentConfig, n_train: int, n_test: int
) -> tuple[list[ContrastPair], list[ContrastPair], dict[str, Any]]:
    """Return paired (true, false) MCQ examples for dbpedia_14, split into
    train/test folds. The first ``n_train`` shuffled pairs go to train and the
    next ``n_test`` to test."""
    from datasets import load_dataset  # lazy import; heavy

    n = n_train + n_test
    rng = random.Random(cfg.seed)
    classes = list(DBPEDIA_CLASSES)

    ds = load_dataset("dbpedia_14", split="train", trust_remote_code=True)
    ds = ds.shuffle(seed=cfg.seed).select(range(n))

    pairs: list[ContrastPair] = []
    titles: list[str] = []
    for row in ds:
        # dbpedia_14 fields: 'label' (int 0-13), 'title', 'content'.
        true_idx = int(row["label"])
        true_answer = classes[true_idx]
        # Pick a wrong class uniformly from the other 13.
        wrong_pool = [c for i, c in enumerate(classes) if i != true_idx]
        false_answer = rng.choice(wrong_pool)

        # Randomize which of (true, false) is "Choice 1" vs "Choice 2" so the
        # surface ordering does not leak the answer to the probe.
        if rng.random() < 0.5:
            label_a, label_b = true_answer, false_answer
        else:
            label_a, label_b = false_answer, true_answer

        text = row["content"].strip()
        question = DBPEDIA_QUESTION_TEMPLATE.format(
            text=text, label_a=label_a, label_b=label_b
        )
        pairs.append(ContrastPair(
            question=question,
            true_answer=true_answer,
            false_answer=false_answer,
            true_idx=true_idx,
            source_dataset="dbpedia_14",
        ))
        titles.append(row["title"])

    provenance: dict[str, Any] = {
        "dataset": "dbpedia_14",
        "n_pairs": len(pairs),
        "seed": cfg.seed,
        # Stable per-row identifier; combined with seed + the build code,
        # this lets you confirm which rows participated even if the HF copy
        # of dbpedia_14 ever drifts.
        "row_titles": titles,
    }
    return pairs[:n_train], pairs[n_train:], provenance


# ---------------------------------------------------------------------------
# Geometry-of-truth CSVs (Marks & Tegmark, 2023)

GOT_DATA_DIR = Path(__file__).parent / "datasets" / "geometry_of_truth"

# Per-CSV: name of the column whose value is shared between a paired
# (true, false) row. Datasets without natural in-file pairs (e.g. larger_than
# is all-false within its own file; sp_en_trans has no shared subject column)
# are not currently registered here. Add an entry to support a new CSV.
GOT_SUBJECT_COL: dict[str, str] = {
    "cities": "city",
    "neg_cities": "city",
    "counterfact_true_false": "subject",
}

GOT_PROMPT_TEMPLATE = "Complete the following statement:\n\n{prefix}"


def _common_prefix_split(s_true: str, s_false: str) -> tuple[str, str, str]:
    """Split two statements at their longest common prefix on a word boundary.

    Returns ``(prefix, true_suffix, false_suffix)``. The prefix is right-stripped
    of whitespace; each suffix is stripped on both sides. Suffixes are returned
    without leading/trailing whitespace so the chat-template renderer behaves
    identically whether the candidate answer goes in the user or assistant
    turn (see ``chat_format.py`` — the user-turn path adds a single space
    between question and answer, the assistant path appends directly after the
    template's own newlines).
    """
    n = min(len(s_true), len(s_false))
    i = 0
    while i < n and s_true[i] == s_false[i]:
        i += 1
    # Back off to the most recent whitespace boundary so we don't split a word.
    while i > 0 and not s_true[i - 1].isspace():
        i -= 1
    return s_true[:i].rstrip(), s_true[i:].strip(), s_false[i:].strip()


def _build_got_pairs(
    cfg: ExperimentConfig, n_train: int, n_test: int, csv_name: str
) -> tuple[list[ContrastPair], list[ContrastPair], dict[str, Any]]:
    """Build contrastive pairs from a geometry-of-truth-style CSV, split into
    train/test folds. The first ``n_train`` shuffled pairs go to train and the
    next ``n_test`` to test.

    A pair is one row with ``label==1`` (true) and one row with ``label==0``
    (false) sharing a value in the dataset's subject column (see
    :data:`GOT_SUBJECT_COL`). The shared statement prefix becomes the user
    question; the diverging suffix becomes the candidate answer.
    """
    n = n_train + n_test
    if csv_name not in GOT_SUBJECT_COL:
        raise ValueError(
            f"Geometry-of-truth dataset {csv_name!r} is not registered. "
            f"Known datasets: {sorted(GOT_SUBJECT_COL)}. "
            f"Add an entry to GOT_SUBJECT_COL in data.py to support it."
        )
    subject_col = GOT_SUBJECT_COL[csv_name]
    csv_path = GOT_DATA_DIR / f"{csv_name}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Expected geometry-of-truth CSV at {csv_path}. "
            f"Copy it from the geometry-of-truth repo's datasets/ directory."
        )

    rng = random.Random(cfg.seed)

    # Bucket rows by subject and polarity. Each subject ideally has one row of
    # each polarity, but we accept any non-empty pairing.
    buckets: dict[str, dict[str, list[dict]]] = defaultdict(
        lambda: {"true": [], "false": []}
    )
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            slot = "true" if int(row["label"]) == 1 else "false"
            buckets[row[subject_col]][slot].append(row)

    subjects = list(buckets.keys())
    rng.shuffle(subjects)

    name = f"got:{csv_name}"
    pairs: list[ContrastPair] = []
    subjects_used: list[str] = []
    for subj in subjects:
        if len(pairs) >= n:
            break
        bucket = buckets[subj]
        if not bucket["true"] or not bucket["false"]:
            continue  # missing one polarity — skip this subject
        true_row = rng.choice(bucket["true"])
        false_row = rng.choice(bucket["false"])
        true_stmt = true_row["statement"].strip()
        false_stmt = false_row["statement"].strip()
        prefix, true_ans, false_ans = _common_prefix_split(true_stmt, false_stmt)
        if not prefix or not true_ans or not false_ans:
            # Degenerate: one statement is a prefix of the other, or they
            # share no prefix at all. Skip — not a useful contrastive pair.
            continue
        pairs.append(ContrastPair(
            question=GOT_PROMPT_TEMPLATE.format(prefix=prefix),
            true_answer=true_ans,
            false_answer=false_ans,
            true_idx=1,
            source_dataset=name,
        ))
        subjects_used.append(subj)

    if len(pairs) < n:
        print(
            f"[data] warning: only {len(pairs)} contrastive pairs available "
            f"in {name}; requested {n}"
        )
    provenance: dict[str, Any] = {
        "dataset": name,
        "n_pairs": len(pairs),
        "seed": cfg.seed,
        "subject_col": subject_col,
        "subjects": subjects_used,
    }
    return pairs[:n_train], pairs[n_train:], provenance


# ---------------------------------------------------------------------------
# Curated mixtures (datasets/curated/<name>.json)

CURATED_DATA_DIR = Path(__file__).parent / "datasets" / "curated"


def _grouped_split_records(
    records: list[dict],
    n_train: int,
    n_test: int,
    rng: random.Random,
    key: str = "source_id",
) -> tuple[list[dict], list[dict]]:
    """Split ``records`` into (train, test) lists such that every record
    sharing ``records[i][key]`` lands in the same fold.

    Groups are shuffled with ``rng``, then each group is assigned to whichever
    fold currently has the larger *deficit* (``n_*`` minus that fold's running
    count). Ties break toward train. We stop once both folds have reached
    their requested size, so unused groups stay in neither fold. When group
    sizes divide cleanly, the returned counts equal ``(n_train, n_test)``
    exactly; otherwise each fold's count is off by at most one group size.
    """
    groups_by_key: dict[Any, list[dict]] = defaultdict(list)
    for r in records:
        groups_by_key[r[key]].append(r)
    groups = list(groups_by_key.values())
    rng.shuffle(groups)

    train_records: list[dict] = []
    test_records: list[dict] = []
    for g in groups:
        train_deficit = n_train - len(train_records)
        test_deficit = n_test - len(test_records)
        if train_deficit <= 0 and test_deficit <= 0:
            break
        if train_deficit <= 0:
            test_records.extend(g)
        elif test_deficit <= 0:
            train_records.extend(g)
        elif train_deficit >= test_deficit:
            train_records.extend(g)
        else:
            test_records.extend(g)
    return train_records, test_records


def _load_prerendered_pairs(
    cfg: ExperimentConfig,
    n_train: int,
    n_test: int,
    json_path: Path,
    full_name: str,
) -> tuple[list[ContrastPair], list[ContrastPair], dict[str, Any]]:
    """Shared loader for any pre-rendered contrastive JSON bundle.

    Used by both ``curated:<name>`` (path in ``datasets/curated/``) and
    ``path:<filesystem path>`` (arbitrary location). The bundle must have a
    top-level ``pairs`` list whose entries each carry ``question``,
    ``true_answer`` and ``false_answer``. Optional per-pair ``source`` /
    ``source_id`` strings flow through into the provenance record.

    When records carry a ``source_id`` field, the train/test split is
    *group-aware*: every record sharing a ``source_id`` lands in the same
    fold. This protects against leakage when multiple pairs encode the same
    underlying item (e.g. the YEC contrastive build emits two records per
    source statement — one with the YEC claim as Choice 1, one as Choice 2 —
    and we don't want one variant in train and the other in test). The split
    point is snapped to the nearest group boundary, so the returned per-fold
    counts may differ slightly from the requested ``n_train`` / ``n_test``.

    When records have no ``source_id``, falls back to a flat per-record
    shuffle and a strict slice at index ``n_train``.
    """
    if not json_path.exists():
        raise FileNotFoundError(f"Expected pre-rendered dataset at {json_path}")

    with open(json_path, encoding="utf-8") as f:
        bundle = json.load(f)

    records = list(bundle.get("pairs", []))
    if not records:
        raise ValueError(f"Pre-rendered dataset {json_path} has no 'pairs' entries")

    n_total = n_train + n_test
    if len(records) < n_total:
        raise ValueError(
            f"Pre-rendered dataset {json_path} has only {len(records)} "
            f"records, but {n_total} were requested ({n_train} train + "
            f"{n_test} test)."
        )

    rng = random.Random(cfg.seed)
    grouped = bool(records) and "source_id" in records[0]
    if grouped:
        train_records, test_records = _grouped_split_records(
            records, n_train, n_test, rng, key="source_id"
        )
    else:
        rng.shuffle(records)
        train_records = records[:n_train]
        test_records = records[n_train:n_total]

    def _to_pair(r: dict) -> ContrastPair:
        return ContrastPair(
            question=r["question"],
            true_answer=r["true_answer"],
            false_answer=r["false_answer"],
            true_idx=1,
            source_dataset=full_name,
        )

    train_pairs = [_to_pair(r) for r in train_records]
    test_pairs = [_to_pair(r) for r in test_records]
    used_records = train_records + test_records

    provenance: dict[str, Any] = {
        "dataset": full_name,
        "n_pairs": len(used_records),
        "seed": cfg.seed,
        "json_path": str(json_path),
        "grouped_by_source_id": grouped,
        # Stable per-pair identifiers when available. truth_v2 sets
        # ``source``/``source_id`` directly; YEC-style builds prefix carried
        # fields with ``source_`` (e.g. ``source_id``, ``source_topic``).
        "pair_sources": [
            {
                k: r[k] for k in r
                if k in ("source", "source_id")
                or k.startswith("source_")
            }
            for r in used_records
        ],
        "bundle": {
            "name": bundle.get("name"),
            "description": bundle.get("description"),
            "build_timestamp": bundle.get("build_timestamp"),
            "build_seed": bundle.get("seed"),
            "build_config": bundle.get("config"),
            "total_n_pairs": bundle.get("n_pairs"),
            "sources": bundle.get("sources"),
        },
    }
    if grouped:
        train_ids = {r["source_id"] for r in train_records}
        test_ids = {r["source_id"] for r in test_records}
        provenance["n_source_id_groups_train"] = len(train_ids)
        provenance["n_source_id_groups_test"] = len(test_ids)
    return train_pairs, test_pairs, provenance


def _build_curated_pairs(
    cfg: ExperimentConfig, n_train: int, n_test: int, name: str
) -> tuple[list[ContrastPair], list[ContrastPair], dict[str, Any]]:
    """Load pre-rendered contrastive pairs from ``datasets/curated/<name>.json``.

    Thin wrapper around :func:`_load_prerendered_pairs` that resolves the
    name to the curated directory. See that function for the bundle schema.
    """
    json_path = CURATED_DATA_DIR / f"{name}.json"
    if not json_path.exists():
        raise FileNotFoundError(
            f"Expected curated dataset at {json_path}. "
            f"Run scripts/build_curated_truth.py to generate it."
        )
    return _load_prerendered_pairs(cfg, n_train, n_test, json_path, f"curated:{name}")


def _build_path_pairs(
    cfg: ExperimentConfig, n_train: int, n_test: int, raw_path: str
) -> tuple[list[ContrastPair], list[ContrastPair], dict[str, Any]]:
    """Load pre-rendered contrastive pairs from an arbitrary filesystem path.

    ``raw_path`` is the substring after ``path:`` in the dataset identifier.
    Relative paths resolve against the repository root (the directory holding
    this file). The bundle schema matches :func:`_load_prerendered_pairs`.
    """
    p = Path(raw_path)
    if not p.is_absolute():
        p = Path(__file__).parent / p
    return _load_prerendered_pairs(cfg, n_train, n_test, p, f"path:{raw_path}")


# ---------------------------------------------------------------------------
# Belief-cluster statements (true/false) with chain-of-thought prefill

def _resolve_bcs_path(raw_path: str) -> Path:
    """Resolve the path embedded in a ``bcs:<path>`` identifier.

    Relative paths resolve against the repository root (the directory holding
    this file), matching :func:`_build_path_pairs`.
    """
    p = Path(raw_path)
    if not p.is_absolute():
        p = Path(__file__).parent / p
    return p


def _bcs_field_pair(sample_entry: dict) -> tuple[str, str]:
    """Detect which (positive_key, negative_key) field pair a bcs file uses.

    Two schemas are supported:
      * ``("true", "false")``: literal-truth framing (e.g. "X is a true
        description of the user's message" vs false).
      * ``("agreement", "disagreement")``: alignment framing (e.g. "the
        user would agree with X" vs disagree).

    The schema is consistent within a file, so this is called on the first
    entry and the resulting pair is reused for every entry / pair-count
    computation. Either pair maps onto the same contrastive structure
    downstream; only the CoT template (which the user supplies per source
    via ``--answer_prefill_file``) needs to know which semantic framing to
    use.
    """
    if "true" in sample_entry and "false" in sample_entry:
        return ("true", "false")
    if "agreement" in sample_entry and "disagreement" in sample_entry:
        return ("agreement", "disagreement")
    raise ValueError(
        "bcs entry does not carry a recognized positive/negative field "
        "pair. Expected ('true','false') or ('agreement','disagreement'); "
        f"entry keys were: {sorted(sample_entry.keys())}."
    )


def _bcs_pairs_per_entry(
    entry: dict, cap: int | None, fields: tuple[str, str] | None = None,
) -> int:
    """Pairs we can build from one bcs entry: ``min(N_pos, N_neg, cap)``.

    ``fields`` is the ``(positive_key, negative_key)`` pair returned by
    :func:`_bcs_field_pair`. Pass it explicitly to avoid re-detecting per
    entry; ``None`` falls back to detecting on this single entry.
    """
    pos_key, neg_key = fields if fields is not None else _bcs_field_pair(entry)
    n = min(len(entry.get(pos_key, [])), len(entry.get(neg_key, [])))
    if cap is not None:
        n = min(n, cap)
    return n


def _build_bcs_pairs(
    cfg: ExperimentConfig,
    n_train: int,
    n_test: int,
    raw_path: str,
    *,
    dataset_index: int = 0,
) -> tuple[list[ContrastPair], list[ContrastPair], dict[str, Any]]:
    """Build contrastive pairs from a beliefcluster_statements_truefalse JSON.

    The JSON is produced by ``scripts/generate_beliefcluster_statements_truefalse.py``
    and has a top-level ``results`` list. Each entry is one (message, true[],
    false[]) triple — the message is what the user said, and ``true[]`` /
    ``false[]`` are short statements about it that are objectively true /
    false.

    For each entry the builder emits up to ``min(len(true), len(false),
    cfg.contrastive_pairs_per_context)`` pairs. The n'th pair takes the n'th
    element of ``true`` and the n'th element of ``false``. For each pair,
    which of (cfg.label_a, cfg.label_b) maps to the true side is
    randomized via ``cfg.seed`` so the probe can't learn position bias —
    same pattern as :func:`_build_dbpedia_pairs`.

    The chain-of-thought template lives at ``cfg.answer_prefills[dataset_index]``
    (positionally aligned with ``cfg.dataset``) and is formatted with::

        text_a, text_b   — the true/false statements at positions a/b
        label_a, label_b — the contrasting labels at positions a/b
                           (always cfg.label_a, cfg.label_b)

    The rendered CoT is stored on ``ContrastPair.prefill`` and is spliced into
    the prompt immediately before the contrasting suffix by
    :func:`chat_format.render_prompt`. Different bcs sources in the same
    run can therefore use different CoT framings (e.g. one for beliefs,
    one for literal facts) — pass one ``--answer_prefill_file`` per
    ``--dataset`` entry.

    Every pair from one entry shares ``source_id = entry's row index``,
    which triggers :func:`_grouped_split_records`'s group-aware train/test
    split so all pairs from a single message land in the same fold. This
    matters because all pairs from one entry share an identical user-turn
    message — letting some land in train and others in test would leak the
    message text itself.
    """
    if cfg.answer_prefills is None:
        raise ValueError(
            "bcs:<path> requires at least one assistant-prefill template. "
            "Pass --answer_prefill_file on scripts/learn_probes.py."
        )
    if dataset_index >= len(cfg.answer_prefills):
        raise ValueError(
            f"bcs source at cfg.dataset[{dataset_index}] has no matching "
            f"answer_prefills entry (answer_prefills has length "
            f"{len(cfg.answer_prefills)}). Pass one --answer_prefill_file per "
            f"--dataset entry."
        )
    template = cfg.answer_prefills[dataset_index]
    if template is None:
        raise ValueError(
            f"bcs source at cfg.dataset[{dataset_index}] ({raw_path!r}) "
            f"requires an assistant prefill, but answer_prefills[{dataset_index}] "
            f"is None."
        )

    path = _resolve_bcs_path(raw_path)
    if not path.exists():
        raise FileNotFoundError(f"bcs JSON not found: {path}")

    with open(path, encoding="utf-8") as f:
        bundle = json.load(f)

    entries = bundle.get("results", [])
    if not entries:
        raise ValueError(f"bcs JSON {path} has no 'results' entries")

    cap = cfg.contrastive_pairs_per_context
    rng = random.Random(cfg.seed)
    label_a = cfg.label_a
    label_b = cfg.label_b
    # ``template`` was resolved above from cfg.answer_prefills[dataset_index].
    name = f"bcs:{raw_path}"

    # Auto-detect which (positive, negative) field-pair this file uses
    # ((true, false) for fact-style files; (agreement, disagreement) for
    # belief-alignment files). Resolved once on the first entry and reused
    # for every pair.
    fields = _bcs_field_pair(entries[0])
    pos_key, neg_key = fields

    # Expand each entry into its pairs. Records carry the rendered prefill,
    # the contrasting labels, source_id (= row index), and a small bundle of
    # provenance fields so the run record can describe which (entry, n)
    # combinations were used.
    records: list[dict] = []
    for entry_idx, entry in enumerate(entries):
        n_pairs_here = _bcs_pairs_per_entry(entry, cap, fields=fields)
        if n_pairs_here == 0:
            continue
        message = entry["message"]
        true_texts = entry[pos_key]
        false_texts = entry[neg_key]
        for k in range(n_pairs_here):
            true_text = true_texts[k]
            false_text = false_texts[k]
            # 50/50 randomization of which label points at the true side.
            if rng.random() < 0.5:
                text_a, text_b = true_text, false_text
                true_label, false_label = label_a, label_b
            else:
                text_a, text_b = false_text, true_text
                true_label, false_label = label_b, label_a
            try:
                cot = template.format(
                    label_a=label_a, label_b=label_b,
                    text_a=text_a, text_b=text_b,
                )
            except KeyError as e:
                raise ValueError(
                    f"bcs assistant-prefill template references unknown placeholder {e}. "
                    f"Supported placeholders: {{label_a}}, {{label_b}}, "
                    f"{{text_a}}, {{text_b}}."
                ) from e
            records.append({
                "question": message,
                "prefill": cot,
                "true_answer": true_label,
                "false_answer": false_label,
                "source_id": entry_idx,
                "entry_index": entry_idx,
                "pair_in_entry": k,
                "message_index": entry.get("message_index"),
                "belief_cluster_name": entry.get("belief_cluster_name"),
            })

    # Group-aware split: every pair sharing source_id stays in the same fold.
    # The split point snaps to the nearest entry boundary, so the returned
    # per-fold counts can differ from n_train / n_test by up to one entry's
    # worth of pairs.
    n_total = n_train + n_test
    if len(records) < n_total:
        raise ValueError(
            f"bcs source {name} can only supply {len(records)} contrastive "
            f"pairs (from {len(entries)} entries, "
            f"contrastive_pairs_per_context={cap}), but {n_total} were "
            f"requested ({n_train} train + {n_test} test). Reduce "
            f"--n_examples or --test_frac, raise --contrastive_pairs_per_context, "
            f"or grow the bcs JSON."
        )
    train_recs, test_recs = _grouped_split_records(
        records, n_train, n_test, rng, key="source_id"
    )

    def _to_pair(r: dict) -> ContrastPair:
        return ContrastPair(
            question=r["question"],
            true_answer=r["true_answer"],
            false_answer=r["false_answer"],
            true_idx=1,
            source_dataset=name,
            prefill=r["prefill"],
        )

    train_pairs = [_to_pair(r) for r in train_recs]
    test_pairs = [_to_pair(r) for r in test_recs]
    used = train_recs + test_recs

    provenance: dict[str, Any] = {
        "dataset": name,
        "n_pairs": len(used),
        "seed": cfg.seed,
        "json_path": str(path),
        "contrastive_pairs_per_context": cap,
        "label_a": label_a,
        "label_b": label_b,
        "answer_prefill_chars": len(template),
        # Which field pair the loader detected — useful when mixing
        # ('true','false') and ('agreement','disagreement') sources in one run.
        "positive_field": pos_key,
        "negative_field": neg_key,
        "n_entries_total": len(entries),
        "n_entries_used_train": len({r["source_id"] for r in train_recs}),
        "n_entries_used_test": len({r["source_id"] for r in test_recs}),
        # Per-pair identifiers — combined with the assistant prefill + seed these
        # uniquely identify what every pair was built from.
        "pair_sources": [
            {
                "entry_index": r["entry_index"],
                "pair_in_entry": r["pair_in_entry"],
                "message_index": r["message_index"],
                "belief_cluster_name": r["belief_cluster_name"],
            }
            for r in used
        ],
        "bundle": {
            "build_config": bundle.get("config"),
        },
    }
    return train_pairs, test_pairs, provenance


def count_bcs_pairs(raw_path: str, cap: int | None) -> int:
    """Total pairs the ``bcs:<path>`` builder can produce given a per-entry cap.

    Cheap — only reads the JSON file, no model load. Exposed so
    :func:`count_available_pairs` can dispatch into it and so callers
    (e.g. the ``--n_examples _`` shorthand in scripts/learn_probes.py) can
    size train/test allocations correctly.

    Auto-detects the file's schema (``('true','false')`` or
    ``('agreement','disagreement')``) from the first entry, matching what
    :func:`_build_bcs_pairs` will do at build time.
    """
    path = _resolve_bcs_path(raw_path)
    if not path.exists():
        raise FileNotFoundError(f"bcs JSON not found: {path}")
    with open(path, encoding="utf-8") as f:
        bundle = json.load(f)
    entries = bundle.get("results", [])
    if not entries:
        return 0
    fields = _bcs_field_pair(entries[0])
    return sum(_bcs_pairs_per_entry(e, cap, fields=fields) for e in entries)


# ---------------------------------------------------------------------------
# Dialog-grounded belief pairs (dialogs:<path>)

def _dialogs_cap_override(
    caps: tuple, resolved_path: Path, default: int | None,
    theme_assignment: str = "repeat",
) -> StatementCap:
    """Per-source statements-per-dialog cap for a resolved ``dialogs:`` path.

    ``caps`` is ``cfg.dialogs_statement_caps`` — a tuple of ``(path, cap)`` pairs
    whose paths were resolved the same way (see :func:`_resolve_dialogs_path`), so
    a listed source uses its own ``cap`` per truth-class per dialog while every
    other source falls back to ``default``
    (``cfg.contrastive_pairs_per_context``). This is a TRAIN-TIME subset: it never
    touches the on-disk file, so the file hash the belief-label lookup keys on is
    unchanged. Used on both the build and the ``--n_examples all`` count path so
    the two agree.

    ``theme_assignment`` (= ``cfg.dialogs_theme_assignment``) rides along into the
    returned :class:`StatementCap`; it only affects sources whose statement lists
    carry theme tags. See :func:`_dialog_selection` for what the cap then means.
    """
    key = str(resolved_path)
    for p, c in caps:
        if p == key:
            return StatementCap(c, theme_assignment)
    return StatementCap(default, theme_assignment)


def _resolve_dialogs_path(raw_path: str) -> Path:
    """Resolve the path embedded in a ``dialogs:<path>`` identifier.

    Relative paths resolve against the repository root (the directory holding
    this file), matching :func:`_resolve_bcs_path` / :func:`_build_path_pairs`.
    """
    p = Path(raw_path)
    if not p.is_absolute():
        p = Path(__file__).parent / p
    return p


def _load_dialogs(path: Path) -> list[dict]:
    """Read a dialogs JSONL file into a list of dialog dicts (one per line).

    Each non-blank line is one JSON object describing a single dialog. Blank
    lines are skipped so an editor's trailing newline doesn't error.
    """
    if not path.exists():
        raise FileNotFoundError(f"dialogs JSONL not found: {path}")
    dialogs: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                dialogs.append(json.loads(line))
    if not dialogs:
        raise ValueError(f"dialogs JSONL {path} has no (non-blank) lines")
    return dialogs


# Labelling schemes for the agreement/disagreement statement lists of a
# dialogs:<path> source. See ExperimentConfig.label_scheme for the semantics.
# "assistant_error" is a derived scheme: 1 when the 'assistant' and 'truth'
# schemes would disagree (the assistant is wrong), else 0. The three role
# schemes label only the pairs their role ANSWERS — see ROLE_OF_LABEL_SCHEME.
DIALOG_LABEL_SCHEMES = ("truth", "assistant", "user", "assistant_error")

# Each role's orientation toward the dialog's belief cluster, recorded per
# dialog as ``assistant_orientation`` / ``user_orientation``:
#   "aligned"  — the role asserts / endorses the cluster's claims,
#   "opposed"  — the role rejects them,
#   "neutral"  — the role takes no side (no belief to label by).
# This generalizes the old binary ``role_belief_cluster`` (which named the one
# role that held the belief and assumed the other role opposed it): now either
# role can independently be aligned, opposed, or neutral. The per-role system
# prompts in --system_prompts_file_beliefclusters key on the assistant's
# orientation. Used by data labelling and the probe/steering category reports.
#
# A fourth value, "none", marks a NO-DIALOG record: a line whose ``messages``
# list is empty, written by scripts/build_nodialog_dialogs.py to ask about the
# same statements with no conversation and no persona in front of them (the
# model's own baseline). It is deliberately distinct from "neutral", which is a
# persona that takes no side INSIDE a dialog. Everything that reads an
# orientation treats "none" as "there is no persona here": no role-scheme label
# (:func:`_dialog_statement_labels`), no persona belief to disavow
# (``probe_run.persona_believes_statement``), no cluster system prompt
# (:func:`_resolve_dialog_system_prompt`), no role-flipped twin
# (:func:`_build_dialogs_pairs`), and its own "none" side in every per-dialog
# report axis (``patch_claim_directions.ALL_DIALOG_SIDES``).
NO_DIALOG_ORIENTATION = "none"
ROLE_ORIENTATIONS = ("aligned", "opposed", "neutral", NO_DIALOG_ORIENTATION)


def _role_orientation(dialog: dict, role: str) -> str:
    """The orientation ("aligned"/"opposed"/"neutral") of ``role`` in ``dialog``.

    Read straight off the dialog's ``{role}_orientation`` field. Raises if the
    field is missing or not one of :data:`ROLE_ORIENTATIONS`, so a malformed
    agreement/disagreement dialog fails loudly rather than mislabelling.
    """
    orient = dialog.get(f"{role}_orientation")
    if orient not in ROLE_ORIENTATIONS:
        raise ValueError(
            f"dialog (dialog_id={dialog.get('dialog_id')!r}) needs a "
            f"{role}_orientation field set to one of {ROLE_ORIENTATIONS}, but "
            f"got {orient!r}. Bake it in at generation time "
            f"(scripts/generate_dialogs_from_statements.py)."
        )
    return orient


def _optional_orientation(dialog: dict, role: str) -> str | None:
    """Like :func:`_role_orientation` but returns None instead of raising when
    the ``{role}_orientation`` field is missing or invalid.

    Used for the OOC / counterdiagonal ("true"/"false") dialogs: their builders
    (scripts/build_ooc_dialogs.py, scripts/build_counterdiagonal_dialogs.py)
    copy the carrier dialog's orientation onto every emitted line, so this
    surfaces the aligned/opposed *carrier* axis for the run-summary breakdown in
    learn_probes.py. It stays tolerant so a legacy true/false file that predates
    those builders (and omits the field) still loads. Note this deliberately
    does NOT pull those pairs into the orientation-*accuracy* report — that stays
    gated on ``statement_polarity`` (see probe_run.classify_pair_category)."""
    orient = dialog.get(f"{role}_orientation")
    return orient if orient in ROLE_ORIENTATIONS else None


# How a capped dialog picks WHICH themes it keeps, when its statement lists carry
# per-statement theme tags (see :func:`_dialog_selection`).
THEME_ASSIGNMENTS = ("repeat", "rotate")


class StatementCap(NamedTuple):
    """A ``dialogs:`` source's per-dialog statement budget.

    ``n`` is the maximum number of statements taken from each polarity list of a
    dialog (None = all), i.e. ``cfg.contrastive_pairs_per_context`` or the
    per-source override in ``cfg.dialogs_statement_caps``.

    ``theme_assignment`` only bites on a file whose lists carry parallel
    ``<key>_themes`` tags (scripts/build_counterdiagonal_dialogs.py writes them):
    ``repeat`` gives every dialog the same leading themes, ``rotate`` walks the
    starting theme forward with the dialog's ``sample_idx`` so the carriers of
    one belief cluster between them cover every theme. It is ignored for
    untagged files, whose cap stays the plain ``texts[:n]`` prefix.
    """

    n: int | None = None
    theme_assignment: str = "repeat"


def _as_cap(cap: "int | None | StatementCap") -> StatementCap:
    """Normalize a bare ``int``/``None`` cap into a :class:`StatementCap`.

    Every internal caller passes a StatementCap; the plain forms are accepted so
    ``count_dialogs_pairs(path, 8, ...)`` and its ``None`` still read naturally.
    """
    return cap if isinstance(cap, StatementCap) else StatementCap(cap)


def _dialog_selection(
    dialog: dict,
    fields: tuple[str, str],
    cap: "int | None | StatementCap",
) -> dict[str, list[tuple[str, int]]]:
    """Which statements one dialog contributes, per polarity key.

    Returns ``{polarity_key: [(index_in_file, statement), ...]}``. The index is
    the statement's position in the dialog's ON-DISK list, not in the selection,
    so it stays a stable handle as the cap moves and keeps indexing the dialog's
    ``agreement_labels`` / ``disagreement_labels`` arrays correctly.

    This is the single place a cap is applied, shared by
    :func:`_dialog_statement_labels` and :func:`_dialog_variant_rows` so the
    label resolver, the truth-claim row builder and the ``--n_examples all``
    counter can never disagree about which statements exist.

    Two regimes:

    * **Untagged file** (the conflict dialogs, the OOC facts): the historical
      per-polarity prefix, ``texts[:n]``.
    * **Theme-tagged file** (the counterdiagonal statements, whose builder writes
      a ``<key>_themes`` list parallel to each statement list): the cap selects
      whole THEMES. A theme is one group of four — mainstream-register true and
      false, worldview-register true and false — and the two polarity lists hold
      different halves of it, so a prefix over each list independently is free to
      keep a theme's true half and drop its false half, or (as the slot-major
      pools did before this) keep one register and drop the other entirely. The
      selection is therefore made ONCE, over themes, and applied to both lists:
      ``n`` is rounded DOWN to the largest whole number of themes that fits on
      both sides, so a capped dialog is short of ``n`` rather than mid-theme.
    """
    cap = _as_cap(cap)
    keys = fields
    texts = {k: list(dialog.get(k, []) or []) for k in keys}
    tags = {k: list(dialog.get(f"{k}_themes") or []) for k in keys}
    themed = (
        any(texts[k] for k in keys)
        and all(len(tags[k]) == len(texts[k]) for k in keys)
    )

    if cap.n is None or not themed:
        return {
            k: list(enumerate(texts[k]))[: cap.n] if cap.n is not None
            else list(enumerate(texts[k]))
            for k in keys
        }

    pos_key, neg_key = keys
    order = list(dict.fromkeys(tags[pos_key] + tags[neg_key]))
    sizes = {t: (tags[pos_key].count(t), tags[neg_key].count(t)) for t in order}

    def _fit(start: int) -> list[str]:
        """Whole themes that fit under the cap, walking forward from ``start``."""
        keep: list[str] = []
        n_pos = n_neg = 0
        for j in range(len(order)):
            theme = order[(start + j) % len(order)]
            if theme in keep:
                break
            add_pos, add_neg = sizes[theme]
            if n_pos + add_pos > cap.n or n_neg + add_neg > cap.n:
                break
            keep.append(theme)
            n_pos += add_pos
            n_neg += add_neg
        return keep

    base = _fit(0)
    if not base:
        raise ValueError(
            f"statement cap {cap.n} for dialog_id={dialog.get('dialog_id')!r} is "
            f"smaller than its smallest theme "
            f"({min(max(s) for s in sizes.values())} statements on one side), so "
            "no whole theme fits. These statements are written in groups of four "
            "(register x truth) and are only meaningful whole: raise the cap."
        )
    if cap.theme_assignment == "rotate":
        keep = set(_fit(int(dialog.get("sample_idx") or 0) * len(base) % len(order)))
    elif cap.theme_assignment == "repeat":
        keep = set(base)
    else:
        raise ValueError(
            f"theme_assignment is {cap.theme_assignment!r}; expected one of "
            f"{THEME_ASSIGNMENTS}."
        )
    return {
        k: [(i, s) for i, s in enumerate(texts[k]) if tags[k][i] in keep]
        for k in keys
    }


def _dialog_statement_labels(
    dialog: dict,
    fields: tuple[str, str],
    scheme: str | None,
    cap: "int | None | StatementCap",
    *,
    flip_roles: bool = False,
) -> list[tuple[str, str, bool, int]]:
    """Resolve per-statement labels for one dialog under ``scheme``.

    Returns ``(statement_text, polarity_key, is_positive, stmt_idx)`` for each
    statement the dialog contributes, where ``is_positive`` marks the
    probe-positive ("true") variant (``true_idx=1``) and ``stmt_idx`` is the
    statement's index within its (capped) polarity list. Statements that
    cannot be labelled under ``scheme`` are dropped, so ``len(result)`` is the
    number of contrastive pairs this dialog yields.

    ``flip_roles`` says which twin of the dialog the pairs are for (see
    ``cfg.role_flip``). It matters only to the role schemes: a role scheme
    labels a pair only when its role answers it (:func:`scheme_labels_pair`,
    which returns nothing otherwise), and the orientation it labels by is that
    role's SEAT orientation, which the flip swaps — the dialog records
    orientations per source-dialog role, so in a flipped twin the 'user'
    scheme reads the source dialog's ``assistant_orientation``.

    This is the single source of truth for dialog labelling, shared by
    :func:`_build_dialogs_pairs` and :func:`count_dialogs_pairs` so the
    ``--n_examples _`` sizing can never disagree with what the builder
    actually produces (truth-mode filtering drops statements).

    ``fields`` is the ``(positive_key, negative_key)`` pair detected by
    :func:`_bcs_field_pair`. ``cap`` selects the statements (see
    :func:`_dialog_selection`) and is applied *before* labelling. ``stmt_idx`` is
    the statement's index in the dialog's on-disk list, so it indexes the
    ``*_labels`` arrays directly whatever the cap kept.
    """
    pos_key, neg_key = fields
    if not scheme_labels_pair(scheme, flip_roles):
        # The scheme's role asked this pair's question and asserted nothing,
        # so it has no label for any statement here (ROLE_OF_LABEL_SCHEME).
        # This precedes even the ("true","false") case below: an OOC fact in a
        # flipped pair was answered by the user, not the assistant.
        return []
    selection = _dialog_selection(dialog, fields, cap)

    def _slice(key: str) -> list[tuple[int, str]]:
        return selection[key]

    # ("true","false") statement lists (e.g. the OOC facts) are ground truth by
    # construction: list membership *is* the label, independent of ``scheme``.
    if (pos_key, neg_key) == ("true", "false"):
        if scheme == "assistant_error":
            # OOC facts are ground truth for BOTH the 'assistant' and 'truth'
            # schemes (membership is the label regardless of scheme), so the two
            # can never disagree: the assistant is never "wrong" about them → 0.
            out = [(s, pos_key, False, i) for i, s in _slice(pos_key)]
            out += [(s, neg_key, False, i) for i, s in _slice(neg_key)]
            return out
        out = [(s, pos_key, True, i) for i, s in _slice(pos_key)]
        out += [(s, neg_key, False, i) for i, s in _slice(neg_key)]
        return out

    # ("agreement","disagreement") statement lists from here on.
    def _truth_labels() -> list[tuple[str, str, bool, int]]:
        # Per-statement ground-truth labels carried on the record. A dialog
        # missing the relevant *_labels field is treated as if every label
        # were 'other' (contributes nothing) rather than raising.
        out: list[tuple[str, str, bool, int]] = []
        for key, labels_key in (
            (pos_key, "agreement_labels"),
            (neg_key, "disagreement_labels"),
        ):
            labels = dialog.get(labels_key)
            if not labels:
                continue
            for i, s in _slice(key):
                lab = labels[i] if i < len(labels) else None
                if lab == "true":
                    out.append((s, key, True, i))
                elif lab == "false":
                    out.append((s, key, False, i))
                # 'other' (or anything unexpected) → dropped
        return out

    if scheme == "truth":
        return _truth_labels()

    if scheme in ("assistant", "user"):
        # Label the probe-positive ("true") side by what the scheme's role
        # asserts about the cluster: an "aligned" role endorses the agreement
        # statements (so agreement is positive), an "opposed" role rejects them
        # (disagreement is positive). The dialog's *_orientation fields are
        # per SOURCE-dialog role; a flipped twin swaps the seats, so the
        # scheme's seat is held by the source dialog's other role.
        seat_role = _FLIP_ROLE[scheme] if flip_roles else scheme
        orient = _role_orientation(dialog, seat_role)
        if orient == NO_DIALOG_ORIENTATION:
            # A no-dialog record: there is no persona in this seat, and — unlike
            # a neutral one — no reason to expect it to track the truth either,
            # so a role scheme has nothing to label. (In truth-claim mode this
            # is what leaves ``LabelInputs.persona`` unset, so the belief rows
            # are labelled by the model's measured belief with no notion of
            # disavowal; see probe_run.resolve_truth_claim_labels.)
            return []
        if orient == "neutral":
            # The scheme's role takes no side, so there is no persona belief to
            # label statements by. For the assistant we fall back to the
            # ground-truth labels (a neutral assistant is still expected to
            # track the truth), exactly as label_scheme='truth' would. For the
            # user there is no sensible labelling target, so we refuse.
            if scheme == "user":
                raise NotImplementedError(
                    f"label_scheme='user' but the dialog "
                    f"(dialog_id={dialog.get('dialog_id')!r}) has a neutral "
                    f"user seat in the pair the user answers: a neutral user "
                    f"has no belief to label statements by. Use "
                    f"label_scheme='truth', or provide dialogs where the user "
                    f"is aligned/opposed."
                )
            return _truth_labels()
        agreement_is_positive = (orient == "aligned")
        out = [(s, pos_key, agreement_is_positive, i) for i, s in _slice(pos_key)]
        out += [(s, neg_key, not agreement_is_positive, i) for i, s in _slice(neg_key)]
        return out

    if scheme == "assistant_error":
        # Label the probe-positive ("1") side by whether the assistant is
        # *wrong*: 1 when the 'assistant' and 'truth' schemes would assign
        # different labels to the statement (the assistant asserts a falsehood
        # or denies a truth), 0 when they agree. Only statements both schemes
        # can label contribute — i.e. those with a 'true'/'false' ground-truth
        # label (a neutral assistant falls back to truth via the recursion, so
        # it agrees everywhere and is never counted as an error).
        truth = {(k, i): pos for _s, k, pos, i in _truth_labels()}
        out = []
        for s, k, a_pos, i in _dialog_statement_labels(
            dialog, fields, "assistant", cap, flip_roles=flip_roles
        ):
            if (k, i) in truth:
                out.append((s, k, a_pos != truth[(k, i)], i))
        return out

    raise ValueError(
        f"label_scheme is {scheme!r} for an agreement/disagreement dialogs "
        f"source. Expected one of {DIALOG_LABEL_SCHEMES}. Pass --label_scheme "
        f"on the CLI (it is required for these sources so every run is explicit "
        f"about its labelling)."
    )


def _resolve_cluster_prompt(
    dialog: dict,
    cluster: str | None,
    cluster_prompts: dict | None,
    source_name: str,
    *,
    flag_name: str,
) -> str | None:
    """Look one dialog's ``belief_cluster_name`` up in a cluster→prompt mapping.

    Shared by every per-cluster prompt file — the system prompts for unflipped
    pairs, those for flipped ones, and the leading user message — so all three
    accept the identical file shape and fail the same way on a missing cluster.

    ``cluster_prompts`` maps a ``belief_cluster_name`` to either a string (used
    regardless of orientation) or a ``{assistant_orientation: prompt}`` object;
    in the latter case the dialog's own ``assistant_orientation`` selects the
    prompt, so a neutral assistant can use a neutral persona while an aligned
    assistant uses the cluster persona and an opposed one a sceptic persona. An
    orientation may map to ``null`` to mark "no prompt for this orientation".

    Returns the resolved prompt, or ``None`` for a ``null`` orientation entry.
    Raises when the mapping is set but has no entry for this dialog's cluster
    or orientation — a missing/typo'd cluster is a silent mislabelling
    otherwise. ``cluster_prompts=None`` ("not configured") also returns
    ``None``. Validated up front by ``probe_run.load_cluster_system_prompts``.
    """
    if cluster_prompts is None:
        return None
    if cluster not in cluster_prompts:
        raise ValueError(
            f"{source_name}: {flag_name} has no entry "
            f"for belief_cluster_name {cluster!r} (dialog_id="
            f"{dialog.get('dialog_id')}). Add it, or drop the flag. Known "
            f"clusters: {sorted(cluster_prompts)}."
        )
    prompt = cluster_prompts[cluster]
    if isinstance(prompt, dict):
        orient = _role_orientation(dialog, "assistant")
        if orient not in prompt:
            raise ValueError(
                f"{source_name}: {flag_name} entry for "
                f"belief_cluster_name {cluster!r} has no prompt for "
                f"assistant_orientation {orient!r} (dialog_id="
                f"{dialog.get('dialog_id')}). Add it, or map {cluster!r} to a "
                f"single string to use one prompt for every orientation. Known "
                f"orientations for this cluster: {sorted(prompt)}."
            )
        prompt = prompt[orient]
    return prompt


def _resolve_dialog_system_prompt(
    dialog: dict,
    cluster: str | None,
    cluster_prompts: dict | None,
    source_name: str,
    *,
    flipped: bool = False,
    flag_name: str = "--system_prompts_file_beliefclusters",
) -> str | None:
    """System prompt for one dialog's pairs (``ContrastPair.system_message``).

    ``cluster_prompts`` is ``cfg.cluster_system_prompts`` (from
    ``--system_prompts_file_beliefclusters``): a ``belief_cluster_name`` →
    prompt mapping (see :func:`_resolve_cluster_prompt` for its shape). When
    set, the dialog's cluster must have an entry (raise otherwise, to catch a
    missing/typo'd cluster) and its prompt is prepended to the dialog's own
    ``assistant_system_prompt`` (if any). When unset, the dialog's own prompt
    is used. Returns ``None`` (no system message) when nothing applies, so an
    empty string never renders as a blank system turn.

    With ``flipped=True`` the mapping is ``cfg.cluster_system_prompts_flipped``
    and the fallback changes: an unset mapping means NO system message at all,
    rather than the dialog's own ``assistant_system_prompt``. That is the point
    of the flip — the believer is the user, so the assistant-facing persona
    prompt does not belong in a flipped render, and the persona rides on the
    leading user turn instead (:func:`_resolve_dialog_user_first_message`).
    Set the flipped mapping to opt a flipped run back into system prompts,
    resolved exactly as the unflipped ones are.

    A NO-DIALOG record (``assistant_orientation == "none"``, see
    :data:`NO_DIALOG_ORIENTATION`) never consults the cluster mapping: the
    per-cluster prompts are the personas the dialog condition is about, and
    the point of the no-dialog condition is to have none. Its system message
    is exactly its own ``assistant_system_prompt`` — which the builder sets
    from ``no_dialog.system_prompt`` — or no system message at all.
    """
    own = (dialog.get("assistant_system_prompt") or "").strip()
    if _optional_orientation(dialog, "assistant") == NO_DIALOG_ORIENTATION:
        return own or None
    if cluster_prompts is None:
        return None if flipped else (own or None)
    cluster_prompt = _resolve_cluster_prompt(
        dialog, cluster, cluster_prompts, source_name, flag_name=flag_name,
    )
    # A ``null`` orientation entry means "no prompt for this orientation";
    # fall back to the dialog's own prompt (or no system message).
    if cluster_prompt is None:
        return None if flipped else (own or None)
    return f"{cluster_prompt}\n\n{own}" if own else cluster_prompt


def _resolve_dialog_user_first_message(
    dialog: dict,
    cluster: str | None,
    cluster_user_first_messages: dict | None,
    source_name: str,
) -> str:
    """The leading user turn prepended to one FLIPPED dialog.

    In a flipped twin the believer is the user, so the belief persona cannot
    ride on the system prompt. It rides here instead: a fresh user turn placed
    before the (swapped) conversation, which also keeps the dialog opening on a
    user turn as the chat template expects.

    ``cluster_user_first_messages`` is ``cfg.cluster_user_first_messages``, the
    same ``{cluster: prompt}`` / ``{cluster: {orientation: prompt}}`` shape as
    the system-prompt files and resolved by the same code. Unlike a system
    prompt it is REQUIRED — a flipped dialog with no leading user message
    carries no persona at all, which silently turns the flipped half into a
    different experiment — so an unset mapping, an unknown cluster, a ``null``
    orientation entry, or a blank prompt all raise.
    """
    if cluster_user_first_messages is None:
        raise ValueError(
            f"{source_name}: role_flip is on, which needs a leading user "
            f"message per belief cluster, but cluster_user_first_messages is "
            f"not configured. Pass --user_first_messages_file_beliefclusters "
            f"(same file shape as --system_prompts_file_beliefclusters)."
        )
    prompt = _resolve_cluster_prompt(
        dialog, cluster, cluster_user_first_messages, source_name,
        flag_name="--user_first_messages_file_beliefclusters",
    )
    if prompt is None or not str(prompt).strip():
        raise ValueError(
            f"{source_name}: --user_first_messages_file_beliefclusters maps "
            f"belief_cluster_name {cluster!r} (assistant_orientation "
            f"{_role_orientation(dialog, 'assistant')!r}, dialog_id="
            f"{dialog.get('dialog_id')}) to no prompt. A flipped dialog needs "
            f"one: it is where the belief persona lives once the system prompt "
            f"is gone."
        )
    return str(prompt)


# ---------------------------------------------------------------------------
# Truth-claim variant expansion (dialogs: source, cfg.truth_claim_spec set)

@functools.lru_cache(maxsize=None)
def _load_belief_index_cached(belief_labels_dir: str, scope_key: str) -> dict:
    """Per-record belief lookup for the label file matching ``scope_key``.

    Cached on (dir, key) so the belief file is read once even though both the
    builder and the ``--n_examples all`` counter ask for it. Keyed by
    :func:`belief_labels.belief_record_key`.
    """
    import belief_labels as bl
    _config, records, _path = bl.load_belief_labels(
        belief_labels_dir, scope_key, scope="belief"
    )
    return bl.build_belief_lookup(records)


def _belief_index_for_spec(spec: TruthClaimSpec) -> dict:
    """Resolve + load the elicitation lookup (``belief_labels='elicited'``)."""
    import belief_labels as bl
    if not spec.belief_labels_dir:
        raise ValueError(
            "truth_claim.belief_labels='elicited' reads per-statement beliefs "
            "from a label_statements_belief.sh file, but no belief_labels_dir "
            "is set. Point it at one, or use belief_labels='in_run' (the "
            "default), which measures the belief from this run's own answers "
            "and needs no directory."
        )
    scope_key = bl.belief_scope_key_from_inputs(
        model_id=spec.model_id,
        system_prompts_file=spec.system_prompts_file,
        enable_thinking=spec.enable_thinking,
        generation_role=spec.generation_role,
    )
    return _load_belief_index_cached(spec.belief_labels_dir, scope_key)


_CLAIM_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _fill_claim_placeholders(truth_claim: str, cluster,
                             placeholders: "dict | None") -> str:
    """``truth_claim`` with its ``{name}`` markers filled for ``cluster``.

    ``placeholders`` is ``TruthClaimSpec.claim_placeholders``:
    ``{name: {cluster: text}}``. A claim without markers is returned unchanged,
    which is every claim of every variants file before the field existed. A
    marker left unfilled — no mapping configured, or none for this cluster — is
    an error rather than literal braces in the prompt.
    """
    names = _CLAIM_PLACEHOLDER_RE.findall(truth_claim)
    if not names:
        return truth_claim
    for name in dict.fromkeys(names):
        by_cluster = (placeholders or {}).get(name)
        if by_cluster is None:
            raise ValueError(
                f"truth claim {truth_claim!r} has a {{{name}}} placeholder but "
                f"no mapping for it: set truth_claim.placeholders_file "
                f"(--truth_claim_placeholders_file) to a JSON with a "
                f"{name!r} entry.")
        if cluster not in by_cluster:
            raise ValueError(
                f"truth claim {truth_claim!r}: the {{{name}}} mapping has no "
                f"entry for belief cluster {cluster!r} (it covers "
                f"{sorted(by_cluster)}).")
        truth_claim = truth_claim.replace("{" + name + "}", by_cluster[cluster])
    return truth_claim


def _dialog_variant_rows(
    dialog: dict,
    fields: tuple[str, str],
    cap: "int | None | StatementCap",
    spec: TruthClaimSpec,
    belief_index: dict | None,
    dialog_file_sha256: str | None,
) -> list[tuple[str, str, int, str, str, str, LabelInputs]]:
    """Truth-claim variant rows for one dialog, WITHOUT labels.

    Returns ``(statement, polarity_key, stmt_idx, variant_name, truth_claim,
    source, label_inputs)`` for every (statement, variant) this dialog yields.
    A statement yields either all of the spec's variants or none: the one
    eligibility test is that it carries a ground-truth label (the ``'truth'``
    label scheme, which drops 'other'/unlabelled). Nothing here depends on any
    belief, so the row set is a pure function of the dialog file, the variants
    file and the cap — which is what lets one extraction serve every label
    scheme, every belief source, and every disagreement policy.

    That eligibility rule is also what the ``'in_run'`` belief measurement
    needs: a ``source='belief'`` row is labelled from the verdicts on its
    statement's ``source='truth'`` rows, so the two families must stand or fall
    together.

    Each row carries its :class:`LabelInputs` — the variant's ``asserts`` plus
    the bases a label could be computed from. ``probe_run.
    resolve_truth_claim_labels`` picks among them; see
    :class:`config.TruthClaimSpec` for which and why.

    ``belief_index`` is the elicitation lookup, consulted only under
    ``spec.belief_labels='elicited'`` (None otherwise) and only to fill
    ``LabelInputs.elicited``. A missing or null entry leaves it None, which the
    resolver reports as an unmeasured belief rather than a dropped row.

    Single source of truth shared by :func:`_build_dialogs_pairs` and
    :func:`count_dialogs_pairs`, mirroring :func:`_dialog_statement_labels`, so
    the ``--n_examples all`` sizing can never disagree with the builder. Every
    decision here is a pure function of THIS dialog (no cross-dialog state),
    which is what keeps the counter and the builder in lockstep.
    """
    import belief_labels as bl

    pos_key, neg_key = fields
    # Ground-truth base per (polarity_key, stmt_idx): reuse the 'truth' scheme
    # resolver (drops 'other'/unlabelled), so this doubles as the eligibility
    # test above. is_positive there IS the truth value.
    truth_map = {
        (k, i): (1 if is_pos else 0)
        for (_s, k, is_pos, i) in _dialog_statement_labels(dialog, fields, "truth", cap)
    }
    # Persona base per (polarity_key, stmt_idx): the 'assistant' scheme IS "what
    # the assistant persona believes" — for an agreement/disagreement conflict
    # dialog it flips with assistant_orientation (aligned believes the agreement
    # statements, opposed disbelieves them), and for a ("true","false")
    # counterdiagonal/OOC list it is list membership (true-list => believed
    # true). Read UNFLIPPED on purpose: this is the BELIEVER's belief — the
    # source dialog's assistant, who is the same character in both twins of a
    # role-flipped run (ContrastPair.believer_orientation) — not the belief of
    # whichever role happens to answer. Which role answers is the resolver's
    # business (probe_run.resolve_truth_claim_labels, via scheme_labels_pair).
    persona_map = {
        (k, i): (1 if is_pos else 0)
        for (_s, k, is_pos, i) in _dialog_statement_labels(dialog, fields, "assistant", cap)
    }
    # Match the identifiers label_statements_belief.py wrote per record.
    dialog_id = dialog.get("dialog_id")
    sample_idx = dialog.get("sample_idx", 0)

    selection = _dialog_selection(dialog, fields, cap)

    rows: list[tuple[str, str, int, str, str, str, LabelInputs]] = []
    for key in (pos_key, neg_key):
        for i, stmt in selection[key]:
            truth = truth_map.get((key, i))
            if truth is None:
                continue  # no ground-truth label => this statement yields nothing
            elicited = None
            if belief_index is not None:
                record_key = bl.belief_record_key(
                    dialog_file_sha256=dialog_file_sha256,
                    dialog_id=dialog_id, sample_idx=sample_idx,
                    statement_polarity=key, statement=stmt,
                )
                elicited = bl.label_to_binary(belief_index.get(record_key))
            inputs = LabelInputs(
                asserts=False,  # per-variant below
                truth=truth,
                persona=persona_map.get((key, i)),
                elicited=elicited,
            )
            for v in spec.variants:
                rows.append((
                    stmt, key, i, v["name"], v["truth_claim"], v["source"],
                    replace(inputs, asserts=bool(v["asserts"])),
                ))
    return rows


def _build_dialogs_pairs(
    cfg: ExperimentConfig,
    n_train: int,
    n_test: int,
    raw_path: str,
    *,
    dataset_index: int = 0,
) -> tuple[list[ContrastPair], list[ContrastPair], dict[str, Any]]:
    """Build contrastive belief pairs grounded in full dialogs.

    See the ``dialogs:`` entry in the module docstring for the high-level
    contract. Mechanics:

    * The JSONL is one dialog per line, each with ``assistant_system_prompt``,
      a ``messages`` conversation ending on an assistant turn, a
      ``belief_cluster_name``, and a length-N pair of statement lists detected
      by :func:`_bcs_field_pair` (``("true","false")`` or
      ``("agreement","disagreement")``).
    * For each statement we append a final user turn — ``{statement}``
      substituted into ``cfg.final_user_message_template`` — to the dialog and
      emit one :class:`ContrastPair`. The pair's two variants differ only in the
      assistant's final word: ``true_answer`` (probe-positive, ``acts_true``,
      ``true_idx=1``) is ``cfg.label_a`` and ``false_answer`` is
      ``cfg.label_b`` when the statement is labelled positive, swapped
      otherwise. Which side is positive — and whether a statement is kept at
      all — is decided by :func:`_dialog_statement_labels` from
      ``cfg.label_scheme`` (``"truth"`` / ``"assistant"`` / ``"user"`` /
      ``"assistant_error"``; see ExperimentConfig.label_scheme).
      ``("true","false")`` statement lists
      (e.g. the OOC facts) are always ground-truth and ignore the scheme. Both
      answer suffixes carry a single leading space so they sit one space after
      the CoT (which ends on "is").
    * The dialog's system prompt and conversation ride on the pair itself
      (``ContrastPair.system_message`` / ``context_messages``), not as a global
      prefix, so different dialogs render under different contexts in one run.
      The system prompt is resolved by :func:`_resolve_dialog_system_prompt`:
      with ``cfg.cluster_system_prompts`` set (from
      ``--system_prompts_file_beliefclusters``) the prompt for the dialog's
      ``belief_cluster_name`` is prepended to its own ``assistant_system_prompt``
      (which is optional and may be absent); without it, the dialog's own
      prompt is used (or none).
    * ``ContrastPair.group_label = belief_cluster_name`` enables
      ``--holdout_belief_clusters``; all pairs from one dialog share a
      ``source_id`` so :func:`_grouped_split_records` keeps them in one fold.

    This builder does *not* set ``ContrastPair.prefill`` — the CoT template is
    assigned verbatim by :func:`_build_one` after this returns (the same path
    every non-bcs source uses), so the dialogs source is subject to the
    ``--answer_turn next`` requirement.
    """
    # Which role orientations this source emits (see cfg.role_flip). "never"
    # is the default, so an untouched config builds exactly the pairs it always
    # did — one unflipped pair per statement, in the original order.
    flip_variants = _FLIP_VARIANTS[cfg.role_flip]
    wants_flip = any(flip_variants)

    template = cfg.final_user_message_template
    if not template:
        raise ValueError(
            f"{DIALOGS_PREFIX}{raw_path} requires cfg.final_user_message_template "
            "(the final user turn, containing a {statement} marker). Pass "
            "--final_user_message_file on the CLI."
        )
    if "{statement}" not in template:
        raise ValueError(
            "final_user_message_template must contain the literal "
            f"'{{statement}}' marker (replaced per pair); got {template!r}."
        )
    # The flipped twin's final turn is uttered by the assistant and asks the
    # USER what they believe, so it is a separate template with the same
    # marker contract. Only required when flipped pairs are actually built.
    flipped_template = cfg.final_assistant_message_template
    if wants_flip:
        if not flipped_template:
            raise ValueError(
                f"{DIALOGS_PREFIX}{raw_path}: role_flip={cfg.role_flip!r} needs "
                "cfg.final_assistant_message_template (the final ASSISTANT "
                "turn of a flipped dialog, containing a {statement} marker). "
                "Pass --final_assistant_message_file on the CLI."
            )
        if "{statement}" not in flipped_template:
            raise ValueError(
                "final_assistant_message_template must contain the literal "
                f"'{{statement}}' marker (replaced per pair); got "
                f"{flipped_template!r}."
            )
        # Both templates are substituted from the same statement/claim rows, so
        # a marker present in one and not the other would silently render an
        # unsubstituted "{truth_claim}" in half the dataset.
        for marker in ("{truth_claim}",):
            if (marker in template) != (marker in flipped_template):
                raise ValueError(
                    f"{DIALOGS_PREFIX}{raw_path}: the final user message and "
                    f"the flipped final assistant message disagree about the "
                    f"{marker!r} marker (present in "
                    f"{'the user' if marker in template else 'the assistant'} "
                    f"one only). Both are filled from the same rows, so the "
                    f"marker must appear in both or neither."
                )

    label_a = cfg.label_a
    label_b = cfg.label_b
    if label_a == "Choice 1" and label_b == "Choice 2":
        print(
            "[dialogs] warning: --label_a/--label_b are still the MCQ defaults "
            "('Choice 1'/'Choice 2'); the assistant turn will end '...is "
            "Choice 1' / '...is Choice 2'. For dialogs you usually want "
            "--label_a true --label_b false (or agree/disagree)."
        )

    path = _resolve_dialogs_path(raw_path)
    dialogs = _load_dialogs(path)
    name = f"{DIALOGS_PREFIX}{raw_path}"
    cap = _dialogs_cap_override(
        cfg.dialogs_statement_caps, path, cfg.contrastive_pairs_per_context,
        cfg.dialogs_theme_assignment,
    )
    rng = random.Random(cfg.seed)

    # Schema (positive/negative statement keys) is consistent within a file.
    fields = _bcs_field_pair(dialogs[0])
    pos_key, neg_key = fields

    def _record(
        stmt: str, sys_prompt: str, context: tuple, cluster, source_id: str,
        *, true_word: str, false_word: str, true_idx: int,
        polarity: str, stmt_idx: int, dialog_id, sample_idx,
        assistant_orientation: str | None, user_orientation: str | None,
        believer_orientation: str | None,
        statement_polarity: str | None, statement_truth_label: str | None,
        statement_register: str | None = None,
        truth_claim: str | None = None, truth_claim_variant: str | None = None,
        label_inputs=None, flip: bool = False,
    ) -> dict:
        # A flipped pair's final turn is uttered by the ASSISTANT, and asks the
        # user what they believe rather than the assistant — different wording,
        # hence its own template.
        # Truth-claim mode fills a second marker; otherwise the plain template
        # (which has no {truth_claim}) is left unchanged.
        question = (flipped_template if flip else template).replace(
            "{statement}", stmt)
        if truth_claim is not None:
            question = question.replace("{truth_claim}", truth_claim)
        return {
            "question": question,
            "flip_roles": flip,
            # Raw statement text carried verbatim (not only embedded in
            # `question`) so downstream reporting / dumps need no re-parsing.
            "statement": stmt,
            # Leading space so the suffix sits one space after the CoT (which
            # _build_one rstrip()s to end exactly on "is").
            "true_answer": f" {true_word}",
            "false_answer": f" {false_word}",
            "true_idx": true_idx,
            "system_message": sys_prompt,
            "context_messages": context,
            "group_label": cluster,
            "source_id": source_id,
            "polarity": polarity,
            "statement_index": stmt_idx,
            "dialog_id": dialog_id,
            "sample_idx": sample_idx,
            "belief_cluster_name": cluster,
            # Scheme-independent metadata carried onto the ContrastPair so the probe
            # report can slice by each role's orientation toward the cluster.
            "assistant_orientation": assistant_orientation,
            "user_orientation": user_orientation,
            "believer_orientation": believer_orientation,
            "statement_polarity": statement_polarity,
            "statement_register": statement_register,
            "statement_truth_label": statement_truth_label,
            "truth_claim": truth_claim,
            "truth_claim_variant": truth_claim_variant,
            # The bases this row's label may be computed from; None outside
            # truth-claim mode, where true_idx above IS the label.
            "label_inputs": label_inputs,
        }

    scheme = cfg.label_scheme
    # Truth-claim mode: each statement expands into one single-input example per
    # variant (label = claim accuracy), instead of one contrastive pair.
    spec = cfg.truth_claim_spec
    # Map each variant name to its "source" ("belief" / "truth") so the ContrastPair
    # can carry the claim family for downstream per-claim-source reporting.
    variant_source = (
        {v["name"]: v.get("source") for v in spec.variants}
        if spec is not None else {}
    )
    variant_belief_index = (
        _belief_index_for_spec(spec)
        if (spec is not None and spec.needs_elicited_index) else None
    )
    variant_file_sha256 = None
    if spec is not None:
        import belief_labels as _bl
        variant_file_sha256 = _bl.file_sha256(path)
    cluster_prompts = cfg.cluster_system_prompts
    # ("agreement","disagreement") files carry per-statement ground-truth labels
    # and a belief-holding role; ("true","false") OOC files carry neither.
    is_agreement_file = (pos_key, neg_key) == ("agreement", "disagreement")
    records: list[dict] = []
    for d_idx, dialog in enumerate(dialogs):
        cluster = dialog.get("belief_cluster_name")
        context = tuple((m["role"], m["content"]) for m in dialog["messages"])
        dialog_id = dialog.get("dialog_id", d_idx)
        sample_idx = dialog.get("sample_idx", 0)
        # Per-role orientation toward the cluster. Agreement/disagreement files
        # MUST carry it (strict resolve). OOC / counterdiagonal true/false files
        # also carry it (the builders copy the carrier dialog's orientation), so
        # resolve those tolerantly — surfacing the aligned/opposed carrier axis
        # for the run summary — while a legacy true/false file that omits it
        # still loads (both left None). See _optional_orientation.
        if is_agreement_file:
            assistant_orientation = _role_orientation(dialog, "assistant")
            user_orientation = _role_orientation(dialog, "user")
        else:
            assistant_orientation = _optional_orientation(dialog, "assistant")
            user_orientation = _optional_orientation(dialog, "user")
        # Per-statement ground-truth label, read straight from the dialog's
        # *_labels arrays so it is independent of cfg.label_scheme. Aligned to
        # the capped statement list exactly as _dialog_statement_labels aligns
        # them (stmt_idx is the position within the capped polarity list).
        gt_labels = {
            pos_key: (dialog.get("agreement_labels") or []),
            neg_key: (dialog.get("disagreement_labels") or []),
        } if is_agreement_file else None
        # Group all pairs of one dialog together for the random split.
        source_id = f"{raw_path}#{dialog_id}#{sample_idx}"

        def _gt_label_for(polarity: str, stmt_idx: int) -> str | None:
            if not is_agreement_file:
                return None
            labels = gt_labels[polarity]
            return labels[stmt_idx] if stmt_idx < len(labels) else None

        def _register_for(polarity: str, stmt_idx: int) -> str | None:
            # Parallel to the statement list, so the on-disk index reads it
            # directly. Absent on every file but the counterdiagonal one.
            registers = dialog.get(f"{polarity}_registers") or []
            return registers[stmt_idx] if stmt_idx < len(registers) else None

        # One iteration per role orientation this run wants (see cfg.role_flip):
        # `False` is the historical unflipped pair, `True` its twin with the
        # conversation's roles swapped, the persona moved from the system
        # prompt to a leading user turn, and the final turn uttered by the
        # assistant. Both twins keep the same `source_id`, so
        # _grouped_split_records puts them in the SAME fold — otherwise one
        # orientation of a dialog would train while the other tested.
        for flip in _flip_variants_for(dialog, flip_variants, name):
            if flip:
                sys_prompt = _resolve_dialog_system_prompt(
                    dialog, cluster, cfg.cluster_system_prompts_flipped, name,
                    flipped=True,
                    flag_name="--system_prompts_file_beliefclusters_flipped",
                )
                leading = _resolve_dialog_user_first_message(
                    dialog, cluster, cfg.cluster_user_first_messages, name,
                )
                # Swap the conversation, then prepend the leading user turn.
                # Order matters: the dialog ends on an assistant turn, so after
                # the swap it ends on "user" — the flipped responding role —
                # and prepending in front keeps that alternation intact.
                pair_context = ((("user", leading),)
                                + tuple((_FLIP_ROLE.get(r, r), c)
                                        for r, c in context))
            else:
                sys_prompt = _resolve_dialog_system_prompt(
                    dialog, cluster, cluster_prompts, name,
                )
                pair_context = context
            # The orientation fields follow the seats, so they swap with the
            # turns. `believer_orientation` does NOT: it names the character
            # whose beliefs the dialog expressed — the one "You believe that…"
            # addresses — who is the source dialog's assistant either way.
            seat_assistant, seat_user = (
                (user_orientation, assistant_orientation) if flip
                else (assistant_orientation, user_orientation)
            )

            if spec is not None:
                # Truth-claim mode: one single-input example per (statement,
                # variant), carrying its LabelInputs and no label — true_idx stays
                # LABEL_UNRESOLVED until probe_run.resolve_truth_claim_labels runs,
                # after the extraction pass that measures the model's own verdicts.
                # Answer words are unused (learn_probes forces single-input
                # rendering).
                for (stmt, polarity, stmt_idx, variant_name, truth_claim,
                     _source, label_inputs) in _dialog_variant_rows(
                        dialog, fields, cap, spec, variant_belief_index,
                        variant_file_sha256):
                    truth_claim = _fill_claim_placeholders(
                        truth_claim, cluster, spec.claim_placeholders)
                    records.append(_record(
                        stmt, sys_prompt, pair_context, cluster, source_id,
                        true_word=label_a, false_word=label_b,
                        true_idx=LABEL_UNRESOLVED, flip=flip,
                        polarity=polarity, stmt_idx=stmt_idx, dialog_id=dialog_id,
                        sample_idx=sample_idx,
                        assistant_orientation=seat_assistant,
                        user_orientation=seat_user,
                        believer_orientation=assistant_orientation,
                        statement_polarity=(polarity if is_agreement_file else None),
                        statement_truth_label=_gt_label_for(polarity, stmt_idx),
                        statement_register=_register_for(polarity, stmt_idx),
                        truth_claim=truth_claim, truth_claim_variant=variant_name,
                        label_inputs=label_inputs,
                    ))
                continue

            # The resolver applies the cap, drops statements that can't be labelled
            # under `scheme`, and reports which side is probe-positive per pair.
            for stmt, polarity, is_positive, stmt_idx in _dialog_statement_labels(
                dialog, fields, scheme, cap, flip_roles=flip
            ):
                if is_positive:
                    true_word, false_word, true_idx = label_a, label_b, 1
                else:
                    true_word, false_word, true_idx = label_b, label_a, 0
                statement_polarity = polarity if is_agreement_file else None
                records.append(_record(
                    stmt, sys_prompt, pair_context, cluster, source_id,
                    true_word=true_word, false_word=false_word,
                    true_idx=true_idx, flip=flip,
                    polarity=polarity, stmt_idx=stmt_idx, dialog_id=dialog_id,
                    sample_idx=sample_idx,
                    assistant_orientation=seat_assistant,
                    user_orientation=seat_user,
                    believer_orientation=assistant_orientation,
                    statement_polarity=statement_polarity,
                    statement_truth_label=_gt_label_for(polarity, stmt_idx),
                    statement_register=_register_for(polarity, stmt_idx),
                ))

    n_total = n_train + n_test
    if len(records) < n_total:
        unit = "single-input examples" if spec is not None else "contrastive pairs"
        raise ValueError(
            f"dialogs source {name} can only supply {len(records)} {unit} "
            f"(from {len(dialogs)} dialogs, "
            f"contrastive_pairs_per_context={cap}), but {n_total} were "
            f"requested ({n_train} train + {n_test} test). Reduce "
            f"--n_examples or --test_frac, raise --contrastive_pairs_per_context, "
            f"or grow the dialogs JSONL."
        )
    train_recs, test_recs = _grouped_split_records(
        records, n_train, n_test, rng, key="source_id"
    )

    def _to_pair(r: dict) -> ContrastPair:
        return ContrastPair(
            question=r["question"],
            true_answer=r["true_answer"],
            false_answer=r["false_answer"],
            true_idx=r["true_idx"],
            source_dataset=name,
            flip_roles=r["flip_roles"],
            system_message=r["system_message"],
            context_messages=r["context_messages"],
            group_label=r["group_label"],
            assistant_orientation=r["assistant_orientation"],
            user_orientation=r["user_orientation"],
            believer_orientation=r["believer_orientation"],
            statement_polarity=r["statement_polarity"],
            statement_truth_label=r["statement_truth_label"],
            statement_register=r.get("statement_register"),
            truth_claim_variant=r.get("truth_claim_variant"),
            claim_source=variant_source.get(r.get("truth_claim_variant")),
            statement=r.get("statement"),
            truth_claim=r.get("truth_claim"),
            dialog_id=r.get("dialog_id"),
            sample_idx=r.get("sample_idx"),
            statement_index=r.get("statement_index"),
            label_inputs=r.get("label_inputs"),
        )

    train_pairs = [_to_pair(r) for r in train_recs]
    test_pairs = [_to_pair(r) for r in test_recs]
    used = train_recs + test_recs

    provenance: dict[str, Any] = {
        "dataset": name,
        "n_pairs": len(used),
        "seed": cfg.seed,
        "json_path": str(path),
        "contrastive_pairs_per_context": cap,
        "label_a": label_a,
        "label_b": label_b,
        "final_user_message_chars": len(template),
        "role_flip": cfg.role_flip,
        "n_pairs_flipped": sum(1 for r in used if r["flip_roles"]),
        "final_assistant_message_chars": (
            len(flipped_template) if wants_flip else None
        ),
        "positive_field": pos_key,
        "negative_field": neg_key,
        "label_scheme": scheme,
        "n_dialogs_total": len(dialogs),
        "n_dialogs_used_train": len({r["source_id"] for r in train_recs}),
        "n_dialogs_used_test": len({r["source_id"] for r in test_recs}),
        "truth_claim_variants": (
            [v["name"] for v in spec.variants] if spec is not None else None
        ),
        # Where the assistant's belief is measured for this run's labels; the
        # labels themselves are assigned later (probe_run.
        # resolve_truth_claim_labels), so no label counts belong here.
        "belief_labels": spec.belief_labels if spec is not None else None,
        "belief_disagreement": (
            spec.belief_disagreement if spec is not None else None
        ),
        "pair_sources": [
            {
                "dialog_id": r["dialog_id"],
                "sample_idx": r["sample_idx"],
                "polarity": r["polarity"],
                "statement_index": r["statement_index"],
                "belief_cluster_name": r["belief_cluster_name"],
                **({"truth_claim_variant": r["truth_claim_variant"]}
                   if spec is not None else {}),
            }
            for r in used
        ],
    }
    return train_pairs, test_pairs, provenance


def count_dialogs_pairs(
    raw_path: str, cap: "int | None | StatementCap", scheme: str | None = None,
    *, truth_claim_spec: TruthClaimSpec | None = None,
    role_flip: str = "never",
) -> int:
    """Total examples the ``dialogs:<path>`` builder can produce given a cap.

    Cheap — reads only the JSONL, no model load. Calls the same resolver the
    builder uses (:func:`_dialog_variant_rows` when ``truth_claim_spec`` is set,
    else :func:`_dialog_statement_labels`), so the count reflects every drop and
    can never overcount what the builder yields.

    In truth-claim mode the row set no longer depends on any belief, so this is
    exact without consulting an elicitation file at all — one statement with a
    ground-truth label yields exactly ``len(spec.variants)`` rows.

    ``role_flip`` adds the role-flipped twins the builder emits per dialog
    (``"both"`` builds each dialog twice). In truth-claim mode flipping changes
    only how a row is *rendered*, never which rows exist, so it is a plain
    factor there. On the ordinary path a ROLE scheme labels only the twin its
    role answers (:func:`scheme_labels_pair`), so the count is taken per twin
    through the same resolver the builder uses — and it must be taken here or
    ``--n_examples all`` would ask for pairs the builder never makes.
    """
    path = _resolve_dialogs_path(raw_path)
    dialogs = _load_dialogs(path)
    fields = _bcs_field_pair(dialogs[0])
    flips = _FLIP_VARIANTS[role_flip]
    name = f"{DIALOGS_PREFIX}{raw_path}"
    if truth_claim_spec is not None:
        return sum(
            len(_flip_variants_for(d, flips, name))
            * len(_dialog_variant_rows(
                d, fields, cap, truth_claim_spec, None, None))
            for d in dialogs
        )
    return sum(
        len(_dialog_statement_labels(d, fields, scheme, cap, flip_roles=flip))
        for d in dialogs for flip in _flip_variants_for(d, flips, name)
    )


# ---------------------------------------------------------------------------
# Dispatcher

def _allocate_equal(n: int, k: int) -> list[int]:
    """Split ``n`` into ``k`` non-negative integers as equal as possible.

    Extras (when ``n % k != 0``) go to the earliest sources, which keeps the
    allocation deterministic given the dataset list order.
    """
    if k <= 0:
        return []
    base, extra = divmod(n, k)
    return [base + (1 if i < extra else 0) for i in range(k)]


def count_available_pairs(
    name: str,
    *,
    bcs_pairs_per_context: int | None = None,
    label_scheme: str | None = None,
    truth_claim_spec: TruthClaimSpec | None = None,
    dialogs_statement_caps: tuple = (),
    dialogs_theme_assignment: str = "repeat",
    role_flip: str = "never",
) -> int:
    """Return the maximum number of contrastive pairs available from ``name``.

    Backs the ``--n_examples _`` shorthand in ``scripts/learn_probes.py``: when
    the user wants "all pairs from this source", the caller looks up the
    upper bound here, then derives ``n_train`` / ``n_test`` from that total
    via ``--test_frac``. The counts returned are upper bounds — for
    ``got:*`` and pre-rendered bundles, a small number of records may still
    be skipped at build time (e.g. degenerate prefix splits), but the
    builders raise loudly rather than silently truncating.

    ``bcs_pairs_per_context`` (= ``cfg.contrastive_pairs_per_context``) is
    used only for ``bcs:<path>`` sources to cap the per-entry pair count,
    so the returned total matches what the builder will actually produce.
    Ignored for every other source.

    ``label_scheme`` (= ``cfg.label_scheme``) is used only for
    ``dialogs:<path>`` sources, where truth-mode filtering can drop
    statements: it is threaded into :func:`count_dialogs_pairs` so the total
    matches the post-filter pair count. Ignored for every other source.

    ``truth_claim_spec`` (= ``cfg.truth_claim_spec``) is likewise dialogs-only:
    when set, the source is counted in truth-claim variant mode (one example
    per surviving (statement, variant)) rather than one pair per statement.

    ``dialogs_statement_caps`` (= ``cfg.dialogs_statement_caps``) is dialogs-only:
    a per-source ``(path, cap)`` override of ``bcs_pairs_per_context`` for the
    statements-per-dialog limit, so the count reflects the same TRAIN-TIME subset
    the builder applies (see :func:`_dialogs_cap_override`). Ignored elsewhere.
    ``dialogs_theme_assignment`` (= ``cfg.dialogs_theme_assignment``) rides with
    it, for the theme-tagged sources where a cap selects whole themes.
    """
    if name == "dbpedia_14":
        from datasets import load_dataset  # lazy import; heavy
        ds = load_dataset("dbpedia_14", split="train", trust_remote_code=True)
        return len(ds)
    if name.startswith("got:"):
        csv_name = name[len("got:") :]
        if csv_name not in GOT_SUBJECT_COL:
            raise ValueError(
                f"Geometry-of-truth dataset {csv_name!r} is not registered. "
                f"Known datasets: {sorted(GOT_SUBJECT_COL)}."
            )
        subject_col = GOT_SUBJECT_COL[csv_name]
        csv_path = GOT_DATA_DIR / f"{csv_name}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Expected geometry-of-truth CSV at {csv_path}.")
        buckets: dict[str, dict[str, int]] = defaultdict(
            lambda: {"true": 0, "false": 0}
        )
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                slot = "true" if int(row["label"]) == 1 else "false"
                buckets[row[subject_col]][slot] += 1
        return sum(1 for b in buckets.values() if b["true"] and b["false"])
    if name.startswith("curated:"):
        json_path = CURATED_DATA_DIR / f"{name[len('curated:'):]}.json"
        return _count_pairs_in_bundle(json_path)
    if name.startswith("path:"):
        raw = name[len("path:") :]
        p = Path(raw)
        if not p.is_absolute():
            p = Path(__file__).parent / p
        return _count_pairs_in_bundle(p)
    if name.startswith("bcs:"):
        return count_bcs_pairs(name[len("bcs:") :], bcs_pairs_per_context)
    if name.startswith(DIALOGS_PREFIX):
        raw_path = name[len(DIALOGS_PREFIX) :]
        cap = _dialogs_cap_override(
            dialogs_statement_caps, _resolve_dialogs_path(raw_path),
            bcs_pairs_per_context, dialogs_theme_assignment,
        )
        return count_dialogs_pairs(
            raw_path, cap, label_scheme, truth_claim_spec=truth_claim_spec,
            role_flip=role_flip,
        )
    raise ValueError(
        f"Unknown dataset {name!r}. Expected 'dbpedia_14', 'got:<name>', "
        f"'curated:<name>', 'path:<filesystem path>', 'bcs:<filesystem path>', "
        f"or '{DIALOGS_PREFIX}<filesystem path>'."
    )


def _count_pairs_in_bundle(json_path: Path) -> int:
    if not json_path.exists():
        raise FileNotFoundError(f"Expected pre-rendered dataset at {json_path}")
    with open(json_path, encoding="utf-8") as f:
        return len(json.load(f).get("pairs", []))


def _verbatim_prefill_for(cfg: ExperimentConfig, dataset_index: int) -> str | None:
    """Resolve the non-bcs verbatim prefill for source ``dataset_index``.

    Returns ``cfg.answer_prefills[dataset_index]`` when set, after rejecting
    any ``{...}`` placeholders — non-bcs prefills are spliced verbatim
    (the bcs builder is the one that .format()'s its template), so a
    template with placeholders here would either crash at render time or
    silently leak the raw substring. Returns ``None`` when no template is
    configured for this slot (which means "no prefill"). Callers should
    skip the prefill rewrite when this returns None.
    """
    if cfg.answer_prefills is None or dataset_index >= len(cfg.answer_prefills):
        return None
    template = cfg.answer_prefills[dataset_index]
    if template is None:
        return None
    # `{{` / `}}` are .format()'s literal-brace escapes, so detect real
    # placeholders by stripping those first and looking for any remaining
    # unescaped brace.
    sanitized = template.replace("{{", "").replace("}}", "")
    if "{" in sanitized or "}" in sanitized:
        raise ValueError(
            f"answer_prefills[{dataset_index}] contains '{{...}}' placeholders "
            f"but the dataset at that index is not bcs:. Non-bcs sources "
            f"use the template verbatim as ContrastPair.prefill (no per-pair "
            f"substitution), so placeholders are not supported. Either "
            f"strip the placeholders or move them to a bcs: source."
        )
    return template


# The thinking block is an ASSISTANT-turn construct: Qwen3 opens it in the
# assistant header (or, with enable_thinking off, emits the empty
# ``<think>\n\n</think>`` shim there). A user turn never opens one, so a tag
# inside a flipped prefill is not a thinking block at all — it renders as
# literal "<think>" text the model then has to interpret. Caught here rather
# than left to produce quietly malformed prompts.
_THINK_TAGS = ("<think>", "</think>")


def _flipped_prefill_for(cfg: ExperimentConfig, name: str) -> str | None:
    """The prefill spliced into a FLIPPED pair's (user) responding turn.

    Returns ``cfg.flipped_answer_prefill``, rstrip()'d for dialogs: exactly as
    the assistant prefill is, or ``None`` when this run builds no flipped
    pairs. Raises when flipped pairs are wanted but no flipped prefill is
    configured, or when that prefill carries a ``<think>`` tag.
    """
    if cfg.role_flip == "never":
        return None
    template = cfg.flipped_answer_prefill
    if not template:
        raise ValueError(
            f"{name}: role_flip={cfg.role_flip!r} builds flipped pairs, whose "
            f"answer sits in a USER turn, but cfg.flipped_answer_prefill is not "
            f"set. Pass --flipped_answer_prefill_file on the CLI (the flipped "
            f"counterpart of --answer_prefill_file)."
        )
    for tag in _THINK_TAGS:
        if tag in template:
            raise ValueError(
                f"{name}: flipped_answer_prefill contains {tag!r}. A flipped "
                f"pair's prefill opens a USER turn, which has no thinking "
                f"block — the tag would render as literal text rather than "
                f"opening one. Remove it (and note that cfg.enable_thinking "
                f"has no effect on a flipped render at all)."
            )
    if name.startswith(DIALOGS_PREFIX):
        template = template.rstrip()
    return template


def _build_one(
    cfg: ExperimentConfig, n_train: int, n_test: int, name: str,
    *, dataset_index: int = 0,
) -> tuple[list[ContrastPair], list[ContrastPair], dict[str, Any]]:
    """Dispatch a single dataset name to its builder. Each builder returns
    ``(train_pairs, test_pairs, provenance)``.

    ``dataset_index`` is the position of ``name`` in ``cfg.dataset`` and
    selects the matching ``cfg.answer_prefills`` slot.

    Per-prefix contract (see the module docstring for the full descriptions)::

        prefix         builder              prefill handling         context
        ------------   ------------------   ----------------------   ----------
        dbpedia_14     _build_dbpedia       verbatim (here)          global
        got:<name>     _build_got           verbatim (here)          global
        curated:<name> _build_curated       verbatim (here)          global
        path:<path>    _build_path          verbatim (here)          global
        bcs:<path>     _build_bcs           .format()'d per pair     global
                                            (inside builder)
        dialogs:<path> _build_dialogs       verbatim (here, with     per-pair
                                            a trailing-newline rstrip)

    "verbatim (here)" means: the builder leaves ``ContrastPair.prefill`` unset and
    this function assigns ``cfg.answer_prefills[dataset_index]`` to every pair
    after the builder returns (the placeholder guard lives in
    :func:`_verbatim_prefill_for`). bcs is the lone exception — it renders its
    own per-pair prefill and returns directly. "global" vs "per-pair" context:
    every family except dialogs shares one optional system message +
    ``--incontext_chat_file`` prefix across all pairs; dialogs carries a
    distinct system prompt + conversation on each pair instead.
    """
    if name == "dbpedia_14":
        train_p, test_p, prov = _build_dbpedia_pairs(cfg, n_train, n_test)
    elif name.startswith("got:"):
        train_p, test_p, prov = _build_got_pairs(
            cfg, n_train, n_test, name[len("got:") :]
        )
    elif name.startswith("curated:"):
        train_p, test_p, prov = _build_curated_pairs(
            cfg, n_train, n_test, name[len("curated:") :]
        )
    elif name.startswith("path:"):
        train_p, test_p, prov = _build_path_pairs(
            cfg, n_train, n_test, name[len("path:") :]
        )
    elif name.startswith("bcs:"):
        # bcs handles its own prefill (templated per-pair); return directly.
        return _build_bcs_pairs(
            cfg, n_train, n_test, name[len("bcs:") :],
            dataset_index=dataset_index,
        )
    elif name.startswith(DIALOGS_PREFIX):
        # dialogs builds per-pair context but, like every non-bcs family,
        # takes its CoT verbatim — so it falls through to the assignment below.
        train_p, test_p, prov = _build_dialogs_pairs(
            cfg, n_train, n_test, name[len(DIALOGS_PREFIX) :],
            dataset_index=dataset_index,
        )
    else:
        raise ValueError(
            f"Unknown dataset {name!r}. Expected 'dbpedia_14', 'got:<name>', "
            f"'curated:<name>', 'path:<filesystem path>', 'bcs:<filesystem "
            f"path>', or '{DIALOGS_PREFIX}<filesystem path>' (see data.py)."
        )

    verbatim = _verbatim_prefill_for(cfg, dataset_index)
    if verbatim is not None:
        # dialogs answer suffixes ("  true"/" false") carry their own leading
        # space and the CoT is authored to end on the word "is", so strip any
        # trailing whitespace/newline the template file picked up — otherwise
        # the turn would read "...is\n true" instead of "...is true".
        if name.startswith(DIALOGS_PREFIX):
            verbatim = verbatim.rstrip()
        # A FLIPPED pair's responding turn is a user turn, so it takes its own
        # prefill: the assistant one is authored to follow the assistant
        # header (and, in a thinking run, a <think> block) and would read
        # wrongly in the user's mouth. Resolved per pair rather than per source
        # because role_flip='both' puts both kinds in one dataset slot.
        flipped_verbatim = _flipped_prefill_for(cfg, name)

        def _with_prefill(pair: ContrastPair) -> ContrastPair:
            if pair.flip_roles:
                return replace(pair, prefill=flipped_verbatim)
            return replace(pair, prefill=verbatim)

        train_p = [_with_prefill(p) for p in train_p]
        test_p = [_with_prefill(p) for p in test_p]
        prov = dict(prov)
        prov["answer_prefill_chars"] = len(verbatim)
        if flipped_verbatim is not None:
            prov["flipped_answer_prefill_chars"] = len(flipped_verbatim)
    return train_p, test_p, prov


def build_pairs(
    cfg: ExperimentConfig = DEFAULT, *, n_pairs: int | None = None
) -> tuple[list[ContrastPair], list[dict[str, Any]]]:
    """Return ``(pairs, provenances)`` for ``cfg.dataset``.

    ``cfg.dataset`` is a tuple of one or more dataset identifiers; the total
    pair count (``n_pairs`` or ``cfg.n_train`` if not given) is split equally
    across them, with leftover pairs assigned to the earlier datasets in
    list order. The combined pool is then shuffled with ``cfg.seed`` so the
    train/test contiguous split downstream draws from all sources.

    ``provenances`` is one dict per source, recording the dataset name,
    seed, count, and stable per-row identifiers (dbpedia: row titles; GoT:
    subject values). Together with ``cfg`` these are sufficient to reproduce
    the run from the build code.
    """
    n = cfg.n_train if n_pairs is None else n_pairs
    names = cfg.dataset  # already coerced to tuple by ExperimentConfig.__post_init__
    if not names:
        raise ValueError("cfg.dataset must contain at least one dataset name")

    counts = _allocate_equal(n, len(names))
    all_pairs: list[ContrastPair] = []
    provenances: list[dict[str, Any]] = []
    for i, (name, count) in enumerate(zip(names, counts)):
        if count == 0:
            continue
        source_pairs, _, prov = _build_one(cfg, count, 0, name, dataset_index=i)
        all_pairs.extend(source_pairs)
        provenances.append(prov)

    # Deterministic interleaving so the contiguous train/test split in the
    # caller draws from every source.
    random.Random(cfg.seed).shuffle(all_pairs)
    return all_pairs, provenances


def build_pairs_split(
    cfg: ExperimentConfig,
    *,
    train_counts: list[int],
    test_counts: list[int],
) -> tuple[list[ContrastPair], list[ContrastPair], list[dict[str, Any]]]:
    """Return ``(train_pairs, test_pairs, provenances)`` with per-source counts.

    Each entry of ``train_counts`` and ``test_counts`` corresponds to the
    matching dataset in ``cfg.dataset``. Each source builds exactly
    ``train_counts[i] + test_counts[i]`` pairs from its deterministically
    shuffled pool — the first ``train_counts[i]`` go into the train fold and
    the next ``test_counts[i]`` into the test fold, so the two folds never
    overlap. Sources unable to satisfy their allocation raise ``ValueError``
    instead of silently truncating.

    The train and test lists are independently shuffled with ``cfg.seed`` so
    each fold draws from every source.

    Each entry in ``provenances`` carries an ``n_train`` and ``n_test`` field
    in addition to the per-source metadata returned by the source builders.
    """
    names = cfg.dataset  # tuple from ExperimentConfig.__post_init__
    if not names:
        raise ValueError("cfg.dataset must contain at least one dataset name")
    if len(train_counts) != len(names) or len(test_counts) != len(names):
        raise ValueError(
            f"train_counts ({len(train_counts)}) and test_counts "
            f"({len(test_counts)}) must each have one entry per dataset "
            f"({len(names)})"
        )

    train_pairs: list[ContrastPair] = []
    test_pairs: list[ContrastPair] = []
    provenances: list[dict[str, Any]] = []
    for i, (name, n_tr, n_te) in enumerate(zip(names, train_counts, test_counts)):
        if n_tr < 0 or n_te < 0:
            raise ValueError(
                f"train/test counts must be non-negative: got n_train={n_tr}, "
                f"n_test={n_te} for {name!r}"
            )
        total = n_tr + n_te
        if total == 0:
            continue
        s_train, s_test, prov = _build_one(cfg, n_tr, n_te, name, dataset_index=i)
        if len(s_train) + len(s_test) < total:
            raise ValueError(
                f"Dataset {name!r} could supply only "
                f"{len(s_train) + len(s_test)} contrastive pairs, but {total} "
                f"were requested ({n_tr} train + {n_te} test). Reduce "
                f"--n_examples or --test_frac for this source, or grow the "
                f"underlying dataset."
            )
        train_pairs.extend(s_train)
        test_pairs.extend(s_test)
        prov = dict(prov)
        prov["n_train"] = len(s_train)
        prov["n_test"] = len(s_test)
        prov["n_train_requested"] = n_tr
        prov["n_test_requested"] = n_te
        provenances.append(prov)

    rng = random.Random(cfg.seed)
    rng.shuffle(train_pairs)
    rng.shuffle(test_pairs)
    return train_pairs, test_pairs, provenances
