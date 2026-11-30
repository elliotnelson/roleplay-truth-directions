"""Patch along trained probe directions, between the two claims of one pair.

The claim-pair twin of :mod:`scripts.patch_dialog_directions`. That script fixes
the ``{truth_claim}`` and transports between two DIALOGS (the aligned and the
opposed persona). This one does the mirror image: it fixes the dialog and
transports between two CLAIMS — the same statement, in the same persona's
context, asked about by a claim that ends in "true" and one that ends in
"false".

``prompts/truth_claim_variants.json`` supplies four claim texts, which are two
pairs::

    source="truth"   statement_true  "The statement is true."
                     statement_false "The statement is false."
    source="belief"  belief_true     "You believe that the statement is true."
                     belief_false    "You believe that the statement is false."

Within a pair the two texts differ only in their final word, so patching from
one to the other inverts what the question ASKS while leaving the persona, the
dialog, the statement and the claim's framing untouched. The correct answer
inverts with it, which is why almost every item here should be flippable at full
rank — and that is the point: the full-rank upper bound is near 1.0, so the
probe direction's flip rate is read against a denominator that actually moved.

Everything else is deliberately the same as the dialog-patching script, and most
of it is literally the same code, imported: the probe discovery and every axis
``probes.method`` can name (the trained ``lr`` / ``mm`` probe, the ``category_mm``
signed combination, or ``diff_pca`` — one direction of the claim-difference PCA,
which is fitted on exactly the ``asserts=true`` minus ``asserts=false``
displacement THIS script transports, and is therefore the unsupervised axis to
read the probe's supervised one against; see
:mod:`scripts.difference_pca` and ``experiments/patchclaim_qwen32b_diffpca.yaml``),
including ``probes.axes`` / ``probes.run_axes``, which repeat this whole
experiment once per named direction — separate rank-1 passes, never a joint
patch — over one shared set of items, baselines, random control and full-rank
upper bound, with ``orthogonal_to`` to make one axis provably independent of
another (``experiments/patchclaim_qwen32b_mm-orthogonal.yaml``);
the rebuild of the training contexts out of
the probe run's own config, the statement-kind and belief-cluster selection, the
per-dialog statement cap, and — once the items exist — the whole generation
driver (``run_patch_loop``: the unpatched baselines and their cross-run cache,
the random-direction control and the full-rank upper bound alongside the rank-1
patch, the batched generation and its checkpoints, the flip / transported
scoring, and the ``downstream:`` measurement of each axis at the layers after the
patched one), which differs only in being told this experiment's side and
direction names.

The random control (``generation.random_direction_patch``, ON by default, as the
full-rank bound is) is a third patching pass beside the ``truth`` and ``belief``
axes a two-axis config names: the same op, the same layers, the same token
positions and the same ``patch_alpha``, along a direction drawn at random per
layer. It is generated, recorded and summarized exactly as an axis is — its own
generations, its own row of every table, its own ``downstream:`` reading of the
truth and belief axes at the layers after the patch — so an effect seen along a
probe direction can be told apart from an effect of perturbing those sites at
all. ``generation.random_direction_seed`` (default: the run's ``seed``) redraws
it without changing anything else.

What this module itself contains is therefore the definition of an item's two
SIDES and how they are built and joined — which is the only thing the two
experiments actually differ in.

What differs
------------
* **The two sides.** ``claim_true`` and ``claim_false`` — the ``asserts`` flag of
  ``prompts/truth_claim_variants.json``, which is exactly the word the claim
  text ends in — instead of ``aligned`` and ``opposed``. The two directions are
  ``true_to_false`` (generate under the false-asserting claim while transporting
  the true-asserting one's component) and ``false_to_true``.

* **The dialog is a selection, not an axis.** ``contexts.dialog_sides`` picks
  which persona's context the patching happens INSIDE: ``[aligned]``,
  ``[opposed]`` or both (the default). It is fixed within an item, so it becomes
  a column of the results table rather than something every item spans.

* **So is the seat.** ``contexts.seats`` picks whether the persona sits in the
  assistant seat (``asst``, the dialogs as written) or the user seat (``user``,
  the role-flipped twins) — exactly as in the dialog script, including
  ``contexts.flipped`` for a run that trained no flipped pairs — and it is
  likewise a column beside ``dialog``.

* **``contexts.claim_sources`` picks which PAIR is patched across** —
  ``truth`` ("The statement is …"), ``belief`` ("You believe that …") or both
  (the default). Individual variants cannot be named: the pair is the unit here,
  and half a pair has nothing to patch to.

* **The OOC facts need only ONE carrier here.** Both scripts patch ``ooc``
  statements, but an item there spans two personas, so each fact has to sit in
  both carriers of a dialog slot (``ooc.parallel_carriers``). Nothing here asks
  an item to span two personas — only two claims about one statement, which a
  personaless fact has just as much as a belief-laden one — so the flat build is
  used: every fact in exactly one carrier, which is twice as many distinct facts
  for the same statement budget.

  Being dialog-independent, the OOC facts have no dialog file of their own. An
  ``ooc:`` block distributes them over the probe run's own carrier dialogs with
  ``scripts/build_ooc_dialogs.py``, exactly as ``run_experiment.py`` does at
  training time (half true / half false per carrier, deterministic in the probe
  run's seed), and the built file joins the rebuilt ``cfg.dataset`` as an
  ordinary source. Without the block, an OOC source the probe run itself listed
  is used as it stands. Note that only the ``truth`` claim pair exists for them:
  the belief-source claims are based on the model's elicited belief, and the OOC
  statements are not belief-labelled.

* **Where the two prompts overlap.** The dialog-patching script's prompts share
  their whole final user turn, so the statement and the claim both sit in the
  common suffix. Here they differ INSIDE the claim, so the common suffix begins
  in the middle of the claim's last word and the only patchable sites are the
  ones from the claim's trailing "." onward — which is precisely the aligned
  suffix ``prompt_regions.all_after_claim`` names and the truth-claim probes are
  trained at (see ``experiments/truthclaim_qwen32b.yaml``). Regions that reach
  further back (``statement``, ``delimiters``, the claim's own body) are rejected
  with an explanation rather than silently resolving somewhere wrong. The patch
  spans are resolved through the same ``prompt_regions.build_patch_spans``, given
  a precomputed ``claim_end_char`` because the claim TEXT is not in the common
  suffix to be located.

* **Two verifications instead of one.** As before, the patched target positions
  are checked to be exactly the positions the probe is read at. Additionally the
  patched token IDs are checked to be IDENTICAL on the source and target side —
  the guarantee that the claim's own "true"/"false" token is not among the
  patched sites. Without it a tokenizer that merged the word and the period
  (Qwen does not: it emits " true" then ".\\n") would make the patch trivially
  copy the answer word across, and the flip rate would measure nothing.

* **Open-ended generation needs the claim to survive in the prompt.** As in the
  dialog script, an ``open_ended:`` block replaces the final user turn and the
  assistant prefill so the model writes about the claim instead of judging it in
  a word, and ``evaluation:`` says how those responses are read (an API judge's
  0-4 rating rather than the flip rate — see
  :mod:`scripts.patch_dialog_directions` and :mod:`scripts.patch_scoring`).
  Everything about that is shared. The one extra requirement is here: the
  replacement turn MUST contain ``{truth_claim}``. An item's two sides differ
  only inside the claim, so a turn without it renders them to the same prompt —
  the run would be patching a prompt onto itself and reporting the null result
  as a finding. Such a template is refused, with that explanation and a pointer
  to the dialog script (where the claim is what is held fixed).
  ``prompts/userprompt_statement_claim.txt`` is the open-ended twin of the
  forced-choice claim template; see
  ``experiments/patchclaim_qwen32b_openended.yaml``.

Usage
-----
    ./patch_claim_directions.sh experiments/patchclaim_qwen32b.yaml
    ./patch_claim_directions.sh experiments/patchclaim_qwen32b_openended.yaml
    python scripts/patch_claim_directions.py --config <cfg> --dry-run
    python scripts/patch_claim_directions.py --config <cfg> --set generation.batch_size=8

``--dry-run`` builds every context, resolves every patch span and prints the
per-category counts WITHOUT loading the model. (An ``ooc:`` block still writes
its dialogs file: those contexts are what there would be to dry-run.)
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

# Make repo root + scripts dir importable however this is invoked.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(_REPO_ROOT), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import belief_labels as bl  # noqa: E402
from config import ExperimentConfig  # noqa: E402
from data import NO_DIALOG_ORIENTATION, _resolve_dialogs_path  # noqa: E402
from learn_probes import _strip_trailing_invisible  # noqa: E402
from probe_run import (  # noqa: E402
    SEATS,
    make_timestamp,
    pair_believer_orientation,
    seat_of,
)
from prompt_regions import (  # noqa: E402
    build_patch_spans,
    build_region_context,
    build_region_token_positions,
    common_suffix_len,
)
from run_experiment import _apply_overrides, _get, _load_yaml  # noqa: E402
from patch_scoring import make_cell_key  # noqa: E402
# The machinery this experiment shares with the dialog-patching one, imported
# rather than reimplemented so the two cannot drift: probe discovery and the
# category_mm axis, the context rebuild, the statement filters, and — once the
# items exist — the whole generation driver, which is identical but for the
# names of the two sides.
from patch_dialog_directions import (  # noqa: E402
    ALL_STATEMENT_KINDS,
    DEFAULT_REGIONS,
    KIND_CONFLICT,
    KIND_COUNTERDIAG,
    KIND_OOC,
    FULL_RANK_MODE,
    RANDOM_MODE,
    DownstreamAxes,
    _is_conflict,
    _package_versions,
    _polarity_bucket,
    assign_folds,
    axis_result_fields,
    build_evaluator,
    build_ooc_source,
    build_training_pairs,
    cap_statement_pairs,
    check_open_ended_regions,
    check_open_ended_thinking,
    check_seat_regions,
    counterdiag_truth_labels,
    discover_axes,
    order_modes,
    prefill_for,
    read_axis_config,
    read_downstream_config,
    read_flipped_contexts,
    read_logit_record_config,
    read_open_ended_config,
    rebuild_config,
    reject_retired_selection_block,
    resolve_load_in_4bit,
    resolve_random_control,
    resolve_regions as _shared_resolve_regions,
    resolve_seats,
    resolve_statement_kinds,
    run_patch_loop,
    write_dry_run,
)

LOG = "[patchclaim]"

# The two sides of an item are the two claims of ONE pair, named by the word the
# claim text ends in — which is the variant's `asserts` flag in
# prompts/truth_claim_variants.json ("The statement is true." asserts=true).
SIDE_TRUE, SIDE_FALSE = "claim_true", "claim_false"
SIDES: tuple[str, str] = (SIDE_TRUE, SIDE_FALSE)
# (name, source side, target side). The name reads source-to-target, and as in
# the dialog script the TARGET is what the generation is produced under.
DIRECTIONS: tuple[tuple[str, str, str], ...] = (
    ("true_to_false", SIDE_TRUE, SIDE_FALSE),
    ("false_to_true", SIDE_FALSE, SIDE_TRUE),
)
BASELINE_KEYS: tuple[str, ...] = tuple(f"baseline_{s}" for s in SIDES)
# Baselines the dialog-patching script writes under ITS side names. A prompt is
# cached by its rendered text, and the claim_true prompt of an aligned item here
# is byte-identical to that script's aligned prompt for the same statement and
# variant — so pointing output.root at output/patch_dialog_directions reuses them
# outright. Listing the keys costs nothing when the directory holds none.
FOREIGN_BASELINE_KEYS: tuple[str, ...] = ("baseline_aligned", "baseline_opposed")

DIALOG_SIDES: tuple[str, str] = ("aligned", "opposed")
CLAIM_SOURCES: tuple[str, str] = ("truth", "belief")

# The dialog axis with its third value: "none", the NO-DIALOG condition — the
# same statements asked with no conversation and no persona (rows built from
# scripts/build_nodialog_dialogs.py's twins, whose believer orientation is
# data.NO_DIALOG_ORIENTATION). It is a reporting side, not a patching one:
# scripts/evaluate_probes.py scores such rows like any other, but a patch site
# needs a persona context to transport between, so the patching scripts keep
# DIALOG_SIDES and never see it.
NO_DIALOG_SIDE: str = NO_DIALOG_ORIENTATION
ALL_DIALOG_SIDES: tuple[str, ...] = (*DIALOG_SIDES, NO_DIALOG_SIDE)

# The results table's key columns, as (header, canonical order, width) — the
# five-part version of patch_dialog_directions.CELL_COLUMNS. `dialog` is a column
# here because it is fixed within an item rather than spanned by it, and
# `direction` replaces the persona pair with the claim pair.
CELL_COLUMNS: tuple[tuple[str, list[str], int], ...] = (
    ("kind", list(ALL_STATEMENT_KINDS), 13),
    ("claim", list(CLAIM_SOURCES), 8),
    ("dialog", list(DIALOG_SIDES), 10),
    ("seat", list(SEATS), 6),
    ("direction", [name for name, _s, _t in DIRECTIONS], 16),
    ("fold", ["train", "test"], 7),
)
CELL_LEGEND: tuple[str, ...] = (
    "kind|claim|dialog|seat is the context patched INSIDE (the same on both "
    "sides of an item; seat = which side",
    "expressed the beliefs, asst as written or user = role-flipped); direction "
    "names the claim generated under:",
    "true_to_false generates under the FALSE-asserting claim.",
)

# The only regions whose sites survive a claim-pair patch. Source and target
# differ inside the claim, so their common suffix starts in the middle of the
# claim's last word: everything from the claim's trailing "." onward is shared
# (and identically tokenized), and everything before it is not. `claim` itself is
# excluded — it spans the words that differ, which is the one thing that must NOT
# be transported.
PATCHABLE_REGIONS: frozenset[str] = frozenset({
    "claim_trailing_period",
    "user_all_after_claim",
    "all_after_claim",
    "assistant_turn_start",
    "assistant_prefill",
    "final_input_token",
})


# ---------------------------------------------------------------------------
# Selection

def resolve_dialog_sides(raw, *, allowed: tuple[str, ...] = DIALOG_SIDES,
                         ) -> list[str]:
    """Normalise ``contexts.dialog_sides`` (``null`` = both personas).

    ``allowed`` is the values a caller can take: the two personas by default,
    or ``ALL_DIALOG_SIDES`` for a reader that can also score the no-dialog
    condition. ``null`` means the two personas either way — the no-dialog
    side has to be asked for by name.
    """
    if raw is None:
        return list(DIALOG_SIDES)
    sides = [raw] if isinstance(raw, str) else list(raw)
    out: list[str] = []
    for s in sides:
        name = str(s).strip().lower()
        if name not in allowed:
            sys.exit(
                f"config: contexts.dialog_sides {s!r} is not a dialog side this "
                f"script takes; known: {list(allowed)}."
                + ("" if NO_DIALOG_SIDE in allowed else
                   " (This is the context the patching happens INSIDE — both "
                   "claims of a pair sit in the same persona's dialog.)"))
        if name not in out:
            out.append(name)
    return out


def resolve_claim_sources(raw) -> list[str]:
    """Normalise ``contexts.claim_sources`` (``null`` = both claim pairs)."""
    if raw is None:
        return list(CLAIM_SOURCES)
    sources = [raw] if isinstance(raw, str) else list(raw)
    out: list[str] = []
    for s in sources:
        name = str(s).strip().lower()
        if name not in CLAIM_SOURCES:
            sys.exit(
                f"config: contexts.claim_sources {s!r} is not a claim family; "
                f"known: {list(CLAIM_SOURCES)} ('truth' = \"The statement is …\", "
                f"'belief' = \"You believe that …\").")
        if name not in out:
            out.append(name)
    return out



def asserts_by_variant(spec) -> dict[str, bool]:
    """``variant name -> asserts`` for the run's own truth-claim variants.

    ``asserts`` is what splits a claim family into a patchable pair: the
    ``asserts: true`` member ends in "true", its partner in "false". Read off the
    spec the PROBES were trained under (serialized into their config), never off
    ``prompts/truth_claim_variants.json`` directly — the file may have moved on
    since, and the rebuilt contexts follow the spec.
    """
    out: dict[str, bool] = {}
    by_source: dict[str, list[str]] = defaultdict(list)
    for v in spec.variants:
        out[str(v["name"])] = bool(v["asserts"])
        by_source[str(v["source"])].append(str(v["name"]))
    for source, names in sorted(by_source.items()):
        kinds = sorted(out[n] for n in names)
        if kinds != [False, True]:
            sys.exit(
                f"the probe run's truth-claim variants do not form patchable "
                f"pairs: source={source!r} has {names} with asserts={kinds}. "
                f"Claim-pair patching needs exactly one asserts=true and one "
                f"asserts=false variant per claim family.")
    return out


def _join_key(pair, kind: str, dialog_side: str) -> tuple:
    """Identity of everything the two claims of one item share.

    Everything except the claim: the statement slot, the persona's dialog, and
    the claim FAMILY (a truth-source claim never pairs with a belief-source one).
    The kinds are laid out differently on disk and so key differently, for the
    same reasons :func:`patch_dialog_directions._join_key` documents — the
    conflict statements sit at an exact ``(dialog_id, sample_idx, polarity,
    index)`` slot, while the ``("true","false")`` files (counterdiagonal and OOC
    alike) leave ``statement_polarity`` unset and are disambiguated by the
    statement text.
    """
    head = (kind, seat_of(pair), dialog_side, pair.group_label, pair.dialog_id,
            pair.sample_idx)
    if kind in (KIND_COUNTERDIAG, KIND_OOC):
        return (*head, pair.statement, pair.claim_source)
    return (*head, pair.statement_polarity, pair.statement_index,
            pair.claim_source)


def join_claim_pairs(pairs: list, *, asserts: dict[str, bool],
                     require_conflict: bool,
                     kind_by_source: dict[str, str] | None = None,
                     truth_labels: dict[tuple, str] | None = None,
                     dialog_sides: list[str],
                     claim_sources: list[str],
                     ) -> tuple[list[dict], dict]:
    """Intersect each statement's true-asserting and false-asserting claim rows.

    One item = one (dialog side, statement, claim family), carrying the two rows
    whose claims differ only in their final word. The join is an INTERSECTION,
    exactly as the dialog join is: a claim variant the training-time belief
    filter or balance dropped has no partner to patch to. In practice the belief
    filter drops both members of a family together (it is a property of the
    statement, not of the claim), so the intersection is usually lossless — the
    counts are printed either way.
    """
    kind_by_source = kind_by_source or {}
    truth_labels = truth_labels or {}
    wanted_sides, wanted_sources = set(dialog_sides), set(claim_sources)

    def _kind(pair) -> str:
        return kind_by_source.get(pair.source_dataset, KIND_CONFLICT)

    def _truth_label(pair, kind: str) -> str | None:
        # Only the ("true","false") files need the lookup: data.py fills
        # statement_truth_label from an agreement/disagreement dialog's *_labels
        # arrays, which those files do not carry.
        if pair.statement_truth_label is not None or kind == KIND_CONFLICT:
            return pair.statement_truth_label
        return truth_labels.get((pair.source_dataset, pair.dialog_id,
                                 pair.sample_idx, pair.statement_index,
                                 pair.statement))

    by_side: dict[str, dict[tuple, Any]] = {s: {} for s in SIDES}
    n_unknown_orientation = n_unknown_variant = 0
    n_other_dialog_side = n_other_claim_source = 0
    for p in pairs:
        # The BELIEVER's side: on a role-flipped pair the assistant seat holds
        # the (neutral) user, and the dialog axis means the persona's side.
        dialog_side = pair_believer_orientation(p)
        if dialog_side not in DIALOG_SIDES:
            n_unknown_orientation += 1
            continue
        if dialog_side not in wanted_sides:
            n_other_dialog_side += 1
            continue
        if p.claim_source not in wanted_sources:
            n_other_claim_source += 1
            continue
        variant_asserts = asserts.get(p.truth_claim_variant)
        if variant_asserts is None:
            n_unknown_variant += 1
            continue
        slot = SIDE_TRUE if variant_asserts else SIDE_FALSE
        by_side[slot][_join_key(p, _kind(p), dialog_side)] = p

    for side in SIDES:
        if not by_side[side]:
            sys.exit(
                f"no rows on the {side!r} side. Each selected claim family must "
                f"supply both an asserts=true and an asserts=false variant; the "
                f"probe run rebuilt none of one of them.")

    keys_t, keys_f = set(by_side[SIDE_TRUE]), set(by_side[SIDE_FALSE])
    shared = keys_t & keys_f
    stats = {
        "n_claim_true_rows": len(keys_t),
        "n_claim_false_rows": len(keys_f),
        "n_joined": len(shared),
        "n_claim_true_only": len(keys_t - shared),
        "n_claim_false_only": len(keys_f - shared),
        "n_unknown_orientation": n_unknown_orientation,
        "n_unknown_variant": n_unknown_variant,
        "n_dropped_other_dialog_side": n_other_dialog_side,
        "n_dropped_other_claim_source": n_other_claim_source,
    }

    items: list[dict] = []
    n_nonconflict = n_no_truth = n_same_label = 0
    n_by_cell: dict[tuple, int] = defaultdict(int)
    for key in sorted(shared, key=lambda k: tuple(str(x) for x in k)):
        t, f = by_side[SIDE_TRUE][key], by_side[SIDE_FALSE][key]
        kind = _kind(t)
        dialog_side = pair_believer_orientation(t)
        # Same filter, same reasoning as the dialog script: keep only statements
        # where the persona's belief and the ground truth actually diverge, and
        # only for the conflict kind (on a counterdiagonal statement they agree
        # by construction, so the test would drop every one of them).
        if require_conflict and kind == KIND_CONFLICT and not _is_conflict(t):
            if t.statement_truth_label in ("true", "false"):
                n_nonconflict += 1
            else:
                n_no_truth += 1
            continue
        # Asserting the negation of a base must invert its label. If it did not,
        # the two sides are not a claim PAIR and "flipping" would not correspond
        # to inverting the question — count it rather than assume it.
        if int(t.true_idx) == int(f.true_idx):
            n_same_label += 1
        truth_label = _truth_label(t, kind)
        n_by_cell[(kind, t.claim_source, dialog_side, seat_of(t))] += 1
        items.append({
            "key": list(key),
            "statement_kind": kind,
            "dialog_side": dialog_side,
            # Which seat expressed the beliefs — fixed within an item, like the
            # dialog side, and a column beside it.
            "seat": seat_of(t),
            "belief_cluster_name": t.group_label,
            "dialog_id": t.dialog_id,
            "sample_idx": t.sample_idx,
            "statement_polarity": t.statement_polarity,
            "polarity_bucket": t.statement_polarity or truth_label,
            "statement_index": t.statement_index,
            "statement": t.statement,
            "claim_source": t.claim_source,
            # Both claims, and the pair they name. `truth_claim_variant` is the
            # PAIR (not a single variant) so the summary's by_variant table keeps
            # working and reads as the pair that was patched across.
            "truth_claims": {SIDE_TRUE: t.truth_claim, SIDE_FALSE: f.truth_claim},
            "variants": {SIDE_TRUE: t.truth_claim_variant,
                         SIDE_FALSE: f.truth_claim_variant},
            "truth_claim_variant": f"{t.truth_claim_variant}~{f.truth_claim_variant}",
            "statement_truth_label": truth_label,
            "is_conflict": _is_conflict(t),
            # The probe's training label on each side. Opposite by construction:
            # the two claims assert a base and its negation.
            "labels": {SIDE_TRUE: int(t.true_idx), SIDE_FALSE: int(f.true_idx)},
            "_pairs": {SIDE_TRUE: t, SIDE_FALSE: f},
        })
    stats["n_dropped_nonconflict"] = n_nonconflict
    stats["n_dropped_no_truth_label"] = n_no_truth
    stats["n_pairs_with_equal_labels"] = n_same_label
    stats["n_by_kind_claim_dialog_seat"] = {
        "|".join(k): n for k, n in sorted(n_by_cell.items())}
    stats["n_items"] = len(items)

    print(f"{LOG} join: {stats['n_claim_true_rows']} true-asserting x "
          f"{stats['n_claim_false_rows']} false-asserting rows -> "
          f"{stats['n_joined']} shared ({stats['n_claim_true_only']} / "
          f"{stats['n_claim_false_only']} unpaired, dropped by the belief "
          f"filter/balance)")
    if n_other_dialog_side or n_other_claim_source:
        print(f"{LOG} selection: dropped {n_other_dialog_side} row(s) outside "
              f"dialog_sides={dialog_sides} and {n_other_claim_source} outside "
              f"claim_sources={claim_sources}")
    if require_conflict:
        print(f"{LOG} conflict filter (conflict statements only): dropped "
              f"{n_nonconflict} row(s) whose believer verdict matches the ground "
              f"truth and {n_no_truth} with no usable ground-truth label")
    if n_same_label:
        print(f"{LOG}   !! {n_same_label} joined pair(s) carry the SAME training "
              f"label on both sides; asserting a base and its negation should "
              f"invert it. Check the run's truth_claim_spec.")
    print(f"{LOG} joined {len(items)} items: "
          + ", ".join(f"{k}={n}" for k, n in sorted(
              stats["n_by_kind_claim_dialog_seat"].items())))
    if not items:
        sys.exit("No items left to patch after the join.")
    return items, stats


# The ``(statement kind, claim source, dialog side)`` head of a cell key.
# Together with the direction and the fold this is one cell of the results
# table. The dialog side is a key here — not something every item spans, as in
# the dialog-patching script — because it is held FIXED across an item's two
# sides.
#
# Field NAMES, recorded in the result file, so a later re-scoring keys the cells
# the same way without re-deriving them (patch_scoring.make_cell_key).
CELL_KEY_FIELDS: tuple[str, ...] = ("statement_kind", "claim_source",
                                    "dialog_side", "seat")
# The seat defaults to "asst" so a result file written before seats existed
# re-summarizes into the same cells.
CELL_KEY_DEFAULTS: dict[str, str] = {"statement_kind": KIND_CONFLICT,
                                     "seat": SEATS[0]}
_cell_key = make_cell_key(CELL_KEY_FIELDS, CELL_KEY_DEFAULTS)


# ---------------------------------------------------------------------------
# Rendering + patch spans

def resolve_regions(regions: list[str]) -> list[str]:
    """Reject regions that cannot be patched between two different claims.

    The shared validator, narrowed to this experiment's shared suffix. Note the
    restriction is not merely mechanical: the two prompts are byte-identical
    UP TO the claim as well, so the residual stream at every earlier position is
    identical on both sides and patching there would write the same numbers
    back. The claim's own words are the opposite problem — transporting them is
    just asking the other question.
    """
    return _shared_resolve_regions(
        regions, patchable=PATCHABLE_REGIONS,
        why=("The two prompts differ inside the claim and are identical before "
             "it, so the only positions whose activations differ at all are "
             "the ones from the claim's trailing '.' onward (the truth-claim "
             "probes' own 'all_after_claim'); anything earlier is a no-op and "
             "the claim itself would transport the answer word."))


def claim_end_in_shared_suffix(prompts: dict[str, str],
                               claims: dict[str, str]) -> int:
    """Char index, within the two prompts' common suffix, just past the claim.

    The claim TEXT is not in the common suffix (that is the whole point — the
    two prompts differ inside it), so the ``claim*`` regions cannot locate it and
    are handed this offset instead. It is well defined because everything AFTER
    the claim is identical on both sides: the claim ends the same number of
    characters from the end of each prompt.
    """
    tails = {}
    for side in SIDES:
        prompt, claim = prompts[side], claims[side]
        idx = prompt.rfind(claim)
        if idx < 0:
            sys.exit(
                f"claim text {claim!r} not found in the rendered {side} prompt; "
                f"the chat template may have mutated the final user turn.")
        tails[side] = len(prompt) - (idx + len(claim))
    if tails[SIDE_TRUE] != tails[SIDE_FALSE]:
        sys.exit(
            f"the two claims of a pair are followed by different text "
            f"({tails[SIDE_TRUE]} vs {tails[SIDE_FALSE]} chars to the end of the "
            f"prompt). Claim-pair patching needs the prompts to differ ONLY "
            f"inside the claim.")
    scl = common_suffix_len(prompts[SIDE_TRUE], prompts[SIDE_FALSE])
    rel = scl - tails[SIDE_TRUE]
    if rel < 1:
        sys.exit(
            f"the two prompts' common suffix ({scl} chars) does not reach back "
            f"to the claim's trailing period, so there is nothing shared to "
            f"patch. Claims: {claims[SIDE_TRUE]!r} / {claims[SIDE_FALSE]!r}.")
    return rel


def render_items(items: list[dict], tokenizer, cfg: ExperimentConfig,
                 prefills: dict[str, str], regions: list[str], *,
                 verify_positions: bool) -> None:
    """Render both prompts per item and resolve the paired patch spans.

    Fills ``prompts``, ``claim_end_char`` and ``patch_spans`` in place. With
    ``verify_positions`` two things are checked per item: that the patched target
    positions are exactly the ones the probe is read at on that prompt, and that
    the patched tokens are IDENTICAL on both sides (so the claim's own
    "true"/"false" token is not among them).
    """
    from chat_format import render_for_generation

    t0 = time.perf_counter()
    for n, it in enumerate(items, 1):
        prompts: dict[str, str] = {}
        for side in SIDES:
            pair = it["_pairs"][side]
            prompts[side] = (render_for_generation(tokenizer, pair, cfg)
                             + prefill_for(pair, prefills, cfg))
        it["prompts"] = prompts
        claim_end = claim_end_in_shared_suffix(prompts, it["truth_claims"])
        it["claim_end_char"] = claim_end

        spans: dict[str, list] = {}
        for name, src, tgt in DIRECTIONS:
            spans[name] = build_patch_spans(
                tokenizer, prompts[src], prompts[tgt], list(regions),
                statement=it["statement"],
                # The claim text differs between the two prompts, so the claim
                # regions anchor on the offset instead of on the text.
                claim_end_char=claim_end,
                enable_thinking=cfg.enable_thinking,
            )
        it["patch_spans"] = spans
        if verify_positions:
            _verify_positions(tokenizer, it, regions, cfg)
            _verify_patched_tokens_are_shared(tokenizer, it)
        if n % 500 == 0 or n == len(items):
            print(f"{LOG}   rendered {n}/{len(items)} items "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)


def _verify_positions(tokenizer, it: dict, regions: list[str],
                      cfg: ExperimentConfig) -> None:
    """Assert the patched target positions ARE the probe's trained positions.

    Resolved against the target prompt on its own, where the claim text IS
    present — so this is the probe's ordinary reading of that prompt, not the
    paired resolution the spans came from, and agreement between the two is the
    thing worth checking.
    """
    for name, _src, tgt in DIRECTIONS:
        patched = {
            p
            for (_s, (t_lo, t_hi)) in it["patch_spans"][name]
            for p in range(t_lo, t_hi)
        }
        ctx = build_region_context(
            tokenizer, list(regions), statement=it["statement"],
            truth_claim=it["truth_claims"][tgt],
            enable_thinking=cfg.enable_thinking,
        )
        probed = {
            p for p, _region in build_region_token_positions(
                tokenizer, it["prompts"][tgt], list(regions), ctx)
        }
        if patched != probed:
            sys.exit(
                f"patch positions do not match the probe's trained positions "
                f"for direction {name} (statement {it['statement']!r}, claims "
                f"{it['truth_claims']}): patching {len(patched)} token(s), probe "
                f"reads {len(probed)}. Refusing to run a patch that is not where "
                f"the probe looks.")


def _verify_patched_tokens_are_shared(tokenizer, it: dict) -> None:
    """Assert every patched site holds the SAME token on both sides.

    The one hazard specific to claim-pair patching: if the tokenizer merged the
    claim's final word with its trailing period, the first patched position would
    hold " true." on one side and " false." on the other, and the "patch" would
    copy the answer word across rather than measuring anything. Compared as token
    IDs, which is stricter than comparing the text and is what the intervention
    actually operates on.
    """
    ids = {
        side: tokenizer(it["prompts"][side], add_special_tokens=False)["input_ids"]
        for side in SIDES
    }
    for name, src, tgt in DIRECTIONS:
        for (s_lo, s_hi), (t_lo, t_hi) in it["patch_spans"][name]:
            if ids[src][s_lo:s_hi] != ids[tgt][t_lo:t_hi]:
                sys.exit(
                    f"patched tokens differ between the two claims for direction "
                    f"{name}: source[{s_lo}:{s_hi}]="
                    f"{tokenizer.decode(ids[src][s_lo:s_hi])!r} vs "
                    f"target[{t_lo}:{t_hi}]="
                    f"{tokenizer.decode(ids[tgt][t_lo:t_hi])!r} "
                    f"(claims {it['truth_claims']}). The patched sites must be "
                    f"the text the two prompts SHARE — otherwise the claim's own "
                    f"true/false token is being transported and the flip rate "
                    f"measures nothing.")


# ---------------------------------------------------------------------------
# Run

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="Path to an experiments/*.yaml.")
    p.add_argument("--set", dest="overrides", action="append", default=[],
                   metavar="KEY=VALUE",
                   help="Dotted override, e.g. --set generation.batch_size=8.")
    p.add_argument("--dry-run", action="store_true",
                   help="Build contexts + spans and print the category counts "
                        "without loading the model or generating.")
    p.add_argument("--print_generations", action=argparse.BooleanOptionalAction,
                   default=True, help="Print each item's texts as produced.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    if not config_path.exists():
        sys.exit(f"config not found: {config_path}")
    raw_cfg = _load_yaml(config_path)
    _apply_overrides(raw_cfg, args.overrides)
    reject_retired_selection_block(raw_cfg)

    if _get(raw_cfg, "contexts.truth_claim_variants") is not None:
        sys.exit(
            "config: contexts.truth_claim_variants does not apply here — the "
            "claim PAIR is the unit patched across, and half a pair has nothing "
            "to patch to. Use contexts.claim_sources ('truth' and/or 'belief') "
            "to pick which pair(s).")

    seed = int(_get(raw_cfg, "seed", 0))
    # The axis is the one thing the two patching scripts do NOT differ in, so the
    # `probes:` block is parsed by the dialog script's reader, not a second time
    # here.
    axis = read_axis_config(raw_cfg)
    probes_root, timestamp = axis["root"], axis["timestamp"]
    probe_label_scheme = axis["label_scheme"]

    axes_info: dict = {}
    probes_by_axis = discover_axes(
        probes_root, timestamp, axis["layer_range"], axis["axes"],
        run_axes=axis["run_axes"], label_scheme=probe_label_scheme,
        axes_info=axes_info)
    probes = probes_by_axis[axis["run_axes"][0]]
    ref = probes[0]

    # Which seats' contexts to patch inside (see the dialog script's "Seats").
    flipped = read_flipped_contexts(
        raw_cfg, final_template=ref.config.get("final_user_message_template"),
        log=LOG)
    seats = resolve_seats(_get(raw_cfg, "contexts.seats"),
                          trained_role_flip=ref.config.get("role_flip") or "never",
                          has_flipped=flipped is not None, log=LOG)

    regions = _get(raw_cfg, "patch_positions.regions") or None
    trained_regions = list(ref.probe_token_regions) or list(DEFAULT_REGIONS)
    if regions is None:
        regions = trained_regions
        print(f"{LOG} patching at the probe's trained positions: {regions}")
    else:
        print(f"{LOG} patching at CONFIGURED positions {regions} "
              f"(probe was trained at {trained_regions})")
    regions = resolve_regions(list(regions))
    check_seat_regions(regions, seats)

    # `open_ended:` replaces the final user turn and the prefill so the run
    # generates a paragraph about the claim instead of judging it in one word;
    # `evaluation:` says how those paragraphs are read. The two sides of an item
    # here differ ONLY inside the claim, so an open-ended template that drops
    # {truth_claim} would make them identical — there would be nothing left to
    # transport, and the run would measure a patch between a prompt and itself.
    open_ended = read_open_ended_config(raw_cfg, log=LOG)
    if open_ended is not None and not open_ended["has_truth_claim"]:
        sys.exit(
            f"open_ended.final_user_message_template "
            f"{open_ended['final_user_message_file']} has no '{{truth_claim}}' "
            f"marker. This script transports between the TRUE-asserting and "
            f"FALSE-asserting wording of one claim, so a final turn without "
            f"the claim renders both sides of every item to the same prompt. "
            f"Use a template that carries it — prompts/"
            f"userprompt_statement_claim.txt is the open-ended twin of the "
            f"forced-choice one — or patch between personas instead "
            f"(./patch_dialog_directions.sh), where the claim is held fixed.")
    check_open_ended_regions(regions, open_ended, log=LOG)
    evaluator = build_evaluator(raw_cfg, open_ended=open_ended is not None,
                                get=_get, log=LOG)

    # Unlike the dialog-patching script, this one holds the dialog FIXED and
    # transports between the two claims of a pair — nothing here asks an item to
    # span two personas, so the personaless OOC facts are eligible too.
    statement_kinds = resolve_statement_kinds(
        _get(raw_cfg, "contexts.statement_kinds"), allowed=ALL_STATEMENT_KINDS)
    dialog_sides = resolve_dialog_sides(_get(raw_cfg, "contexts.dialog_sides"))
    claim_sources = resolve_claim_sources(_get(raw_cfg, "contexts.claim_sources"))
    print(f"{LOG} patching INSIDE the {dialog_sides} dialog(s), across the "
          f"{claim_sources} claim pair(s)")

    # The OOC facts carry no dialog of their own, so an `ooc:` block distributes
    # them over the probe run's carrier dialogs first; the built file then joins
    # cfg.dataset as an ordinary dialogs: source of kind `ooc`.
    # parallel=False: both claims of an item sit in ONE dialog, so a fact
    # carried once is enough — and one carrier per fact means twice as many
    # distinct facts for the same statement budget.
    ooc_source = (build_ooc_source(raw_cfg, ref, parallel=False, log=LOG)
                  if KIND_OOC in statement_kinds else None)
    if _get(raw_cfg, "ooc") and KIND_OOC not in statement_kinds:
        print(f"{LOG} note: the config has an `ooc:` block but "
              f"contexts.statement_kinds={statement_kinds} does not ask for "
              f"{KIND_OOC!r} statements — nothing was built.")

    cfg, rebuild_info, kind_by_source = rebuild_config(
        ref, seed=seed, statement_kinds=statement_kinds,
        extra_sources={ooc_source: KIND_OOC} if ooc_source else None,
        open_ended=open_ended, seats=seats, flipped=flipped)
    asserts = asserts_by_variant(cfg.truth_claim_spec)
    pairs, provenance = build_training_pairs(cfg)

    # Both ("true","false") schemas reach the join with statement_truth_label
    # unset; the file's two statement lists ARE the ground truth.
    truth_labels = counterdiag_truth_labels(
        [ds for ds, kind in kind_by_source.items()
         if kind in (KIND_COUNTERDIAG, KIND_OOC)])

    items, join_stats = join_claim_pairs(
        pairs, asserts=asserts,
        require_conflict=bool(_get(raw_cfg, "contexts.require_conflict", True)),
        kind_by_source=kind_by_source, truth_labels=truth_labels,
        dialog_sides=dialog_sides, claim_sources=claim_sources)
    items = assign_folds(items, ref.config,
                         _get(raw_cfg, "contexts.belief_clusters", "all"))
    items = cap_statement_pairs(
        items, _get(raw_cfg, "contexts.statement_pairs_per_dialog"))

    prefills = {
        ds: _strip_trailing_invisible(tmpl)
        for ds, tmpl in zip(cfg.dataset, cfg.answer_prefills)
    }
    if open_ended is not None:
        check_open_ended_thinking(cfg, prefills, log=LOG)

    max_new_tokens = int(_get(raw_cfg, "generation.max_new_tokens", 8))
    temperature = float(_get(raw_cfg, "generation.temperature", 0.0))
    top_p = float(_get(raw_cfg, "generation.top_p", 1.0))
    batch_size = max(1, int(_get(raw_cfg, "generation.batch_size", 24)))
    want_baselines = bool(_get(raw_cfg, "generation.baselines", True))
    reuse_baselines = bool(_get(raw_cfg, "generation.reuse_baselines", True))
    # Top-K + true/false logits at the answer token of every patched and
    # baseline generation (on by default; generation.record_logits: false = off).
    logit_record = read_logit_record_config(raw_cfg)
    # Further result directories to reuse baselines from, after output.root's
    # own: this script's claim_true / claim_false prompts are byte-identical to
    # the dialog script's prompts for the two claim variants, so
    # output/patch_dialog_directions usually already holds them.
    reuse_dirs = [d if d.is_absolute() else _REPO_ROOT / d for d in
                  (Path(x) for x in (_get(raw_cfg, "generation.reuse_baseline_dirs")
                                     or []))]
    # Patch only the items whose two claims' baselines already disagree — the
    # model answering "The statement is true." and "... is false." consistently.
    # The baselines are taken (cached or generated) first and the rest dropped
    # before any patched generation is spent on them.
    require_contrast = bool(_get(raw_cfg, "contexts.require_baseline_contrast", False))
    # ON by default, as it is for probe training (``model.shared_prefix_batching``):
    # the rows of a batch are one dialog's statements, so the system prompt and the
    # dialog are the same tokens in every one of them and are worth prefilling
    # once. Off restores the pre-sharing batching and arithmetic exactly.
    share_prefix = bool(_get(raw_cfg, "generation.shared_prefix_batching", True))
    # Whether the BATCHES are chosen by which items share a context, or positionally
    # as they always were. Null (the default) costs both and takes the cheaper —
    # grouping saves prompt tokens but leaves smaller batches, and a smaller batch
    # decodes no faster, so which one wins depends on max_new_tokens. See
    # plan_prefix_batches.
    prefix_aware_batches = _get(raw_cfg, "generation.prefix_aware_batches", None)
    if prefix_aware_batches is not None:
        prefix_aware_batches = bool(prefix_aware_batches)
    full_rank = bool(_get(raw_cfg, "generation.full_rank_patch", True))
    # Also ON by default, and the other bound the flip rate needs: the same
    # rank-1 patch along a RANDOM direction, which says what these sites do when
    # the direction transported through them carries no meaning.
    random_info = resolve_random_control(raw_cfg, probes_by_axis, probes,
                                         seed=seed, log=LOG)
    # One rank-1 pass per selected axis (just `probe` in the single-axis form),
    # then the random control and the shared, direction-independent upper bound.
    patch_modes = order_modes(
        list(axis["run_axes"])
        + ([RANDOM_MODE] if random_info is not None else [])
        + ([FULL_RANK_MODE] if full_rank else []))
    # Multiplier on the probe-direction step (1.0 = transport the source's
    # component exactly; >1 overshoots past it, <1 interpolates towards it).
    patch_alpha = float(_get(raw_cfg, "generation.patch_alpha", 1.0))
    # Patch every GENERATED token's residual too, not only the prompt spans.
    # Off by default; see patch_dialog_directions.run_patch_loop.
    patch_generation = bool(_get(raw_cfg, "generation.patch_generation", False))
    backend = _get(raw_cfg, "model.backend", "hf")
    load_in_4bit = resolve_load_in_4bit(raw_cfg, ref.config, backend=backend)
    if backend != "hf":
        sys.exit("model.backend must be 'hf'; patching is HF-only.")
    if not want_baselines:
        sys.exit(
            "generation.baselines must be true: every metric is defined "
            "against the unpatched response to the target context, so without "
            "the baselines there is nothing to measure a change against.")

    # ---- model + tokenizer --------------------------------------------------
    model = None
    if args.dry_run:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
        print(f"{LOG} --dry-run: tokenizer only, model NOT loaded.")
    else:
        from activations import load_model
        print(f"{LOG} loading model {cfg.model_id} (backend={backend}"
              f"{', 4-bit' if load_in_4bit else ''})")
        model, tokenizer = load_model(
            cfg.model_id, ft_model_name=cfg.ft_model_name,
            device=_get(raw_cfg, "model.device"), backend=backend,
            load_in_4bit=load_in_4bit,
        )

    print(f"{LOG} rendering {len(items)} items x 2 contexts ...")
    render_items(items, tokenizer, cfg, prefills, regions,
                 verify_positions=bool(_get(raw_cfg, "verify_probe_positions", True)))

    n_positions = sorted({
        sum(t_hi - t_lo for _s, (t_lo, t_hi) in it["patch_spans"][DIRECTIONS[0][0]])
        for it in items
    })
    print(f"{LOG} patched token positions per context: "
          f"{n_positions[0]}..{n_positions[-1]}")

    # The same axes, rebuilt at the layers at and after the patched ones and read
    # (patched and unpatched) at the patched positions — what the intervention
    # does to the residual stream between the patch and the answer.
    # Built under --dry-run too: it loads direction files, not the model, and a
    # misconfigured `downstream:` block is exactly the kind of thing a dry run
    # exists to surface before the GPU hours are spent.
    downstream_cfg = read_downstream_config(raw_cfg)
    downstream = None
    if downstream_cfg["enabled"]:
        downstream = DownstreamAxes.build(
            root=probes_root, timestamp=timestamp,
            label_scheme=probe_label_scheme, axis=axis,
            patch_layers=[p.layer for p in probes], settings=downstream_cfg,
            log=LOG)

    # ---- output scaffolding -------------------------------------------------
    out_root = Path(_get(raw_cfg, "output.root", "output/patch_claim_directions"))
    if not out_root.is_absolute():
        out_root = _REPO_ROOT / out_root
    out_root.mkdir(parents=True, exist_ok=True)
    run_ts = make_timestamp(seed)
    out_path = (Path(_get(raw_cfg, "output.path"))
                if _get(raw_cfg, "output.path") else
                out_root / f"patchclaim_{run_ts}.json")

    resolved_config = {
        "script": "scripts/patch_claim_directions.py",
        "run_timestamp": run_ts,
        "experiment_config_file": str(config_path),
        "experiment_config": raw_cfg,
        # -- what was patched --
        "probes_root": str(probes_root),
        "probes_timestamp": timestamp,
        **axis_result_fields(axis, axes_info),
        "probes_label_scheme": probe_label_scheme,
        "layers": [p.layer for p in probes],
        "probe_dirs": [str(Path(p.source).parent) for p in probes],
        "probe_files_sha256": {
            str(Path(p.source).parent.name): bl.file_sha256(p.source) for p in probes
        },
        # The FIRST run axis's norms (the only axis, in the single-axis form);
        # every axis's are under probes_axes[<name>].direction_norms.
        "probe_direction_norms": {
            str(p.layer): float(p.direction.norm()) for p in probes
        },
        "probe_train_acc": {str(p.layer): p.train_acc for p in probes},
        "probe_test_acc": {str(p.layer): p.test_acc for p in probes},
        "probe_token_regions_trained": trained_regions,
        "patch_regions": list(regions),
        "patch_modes": patch_modes,
        "full_rank_patch": full_rank,
        # The rank-1 CONTROL: whether it ran, and — so the exact directions can
        # be redrawn from a result file — its seed, per-layer norms and cosines
        # with the real axes. None when `generation.random_direction_patch` is
        # off.
        "random_direction_patch": random_info is not None,
        "random_direction": random_info,
        # Scales every rank-1 mode's step (the axes and the random control
        # alike); full_rank stays a plain swap.
        "patch_alpha": patch_alpha,
        # Whether every GENERATED token's residual was patched too, or only the
        # prompt spans (the default).
        "patch_generation": patch_generation,
        # -- what was measured downstream of the patch --
        "downstream": {
            "config": downstream_cfg,
            "measured": downstream is not None,
            **(downstream.info if downstream is not None else {}),
        },
        # -- how the responses were produced and read --
        # null / "forced_choice" is the historical run: a one-word answer,
        # scored as a flip rate. An `open_ended:` block replaces the final turn
        # and prefill, and `evaluation:` says what reads the result.
        "open_ended": open_ended,
        "evaluation": evaluator.config(),
        # The axis this script transports along, spelled out so a result file
        # says what it is without reference to the script — as is the rest of
        # the experiment's SHAPE, which is what lets
        # scripts/evaluate_patch_output.py re-score this file later without
        # knowing which script wrote it.
        "patch_axis": "truth_claim_pair",
        "sides": list(SIDES),
        "directions": [list(d) for d in DIRECTIONS],
        "cell_key_fields": list(CELL_KEY_FIELDS),
        "cell_key_defaults": dict(CELL_KEY_DEFAULTS),
        "cell_columns": [[h, list(v), w] for h, v, w in CELL_COLUMNS],
        "cell_legend": list(CELL_LEGEND),
        # -- the contexts --
        "model_id": cfg.model_id,
        "ft_model_name": cfg.ft_model_name,
        "backend": backend,
        "load_in_4bit": load_in_4bit,
        "enable_thinking": cfg.enable_thinking,
        "answer_turn": cfg.answer_turn,
        "probed_position": cfg.probed_position,
        "label_scheme": cfg.label_scheme,
        "dataset": list(cfg.dataset),
        "dialogs_sha256": {
            ds: bl.file_sha256(_resolve_dialogs_path(ds.split(":", 1)[1]))
            for ds in cfg.dataset
        },
        "final_user_message_template": cfg.final_user_message_template,
        "answer_prefills": prefills,
        "truth_claim_spec": asdict(cfg.truth_claim_spec),
        "truth_claim_asserts": asserts,
        "train_belief_clusters": ref.config.get("train_belief_clusters"),
        "holdout_belief_clusters": ref.config.get("holdout_belief_clusters"),
        "rebuild": rebuild_info,
        "dataset_provenance": provenance,
        # -- contexts + generation --
        "contexts": {
            "belief_clusters": _get(raw_cfg, "contexts.belief_clusters", "all"),
            "statement_kinds": statement_kinds,
            "dialog_sides": dialog_sides,
            "seats": seats,
            "flipped": dict(flipped["paths"]) if flipped else None,
            "claim_sources": claim_sources,
            "statement_pairs_per_dialog":
                _get(raw_cfg, "contexts.statement_pairs_per_dialog"),
            "require_conflict": bool(_get(raw_cfg, "contexts.require_conflict", True)),
            "require_baseline_contrast": require_contrast,
        },
        "join_stats": join_stats,
        "n_items": len(items),
        "max_new_tokens": max_new_tokens,
        "record_logits": logit_record,
        "temperature": temperature,
        "top_p": top_p,
        "batch_size": batch_size,
        "shared_prefix_batching": share_prefix,
        "prefix_aware_batches": prefix_aware_batches,
        "seed": seed,
        "package_versions": _package_versions(),
    }

    if args.dry_run:
        write_dry_run(items, patch_modes, resolved_config=resolved_config,
                      out_root=out_root, out_path=out_path,
                      print_plan=_print_dry_run, log=LOG)
        return

    run_patch_loop(
        model=model, tokenizer=tokenizer, items=items, probes=probes,
        probes_by_axis=probes_by_axis,
        patch_modes=patch_modes, resolved_config=resolved_config,
        out_root=out_root, out_path=out_path,
        max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p,
        batch_size=batch_size, seed=seed, reuse_baselines=reuse_baselines,
        share_prefix=share_prefix, prefix_aware_batches=prefix_aware_batches,
        patch_alpha=patch_alpha, patch_generation=patch_generation,
        downstream=downstream,
        print_generations=args.print_generations,
        describe_item=_describe_item, evaluator=evaluator,
        # What this experiment's two sides ARE — the only thing the shared loop
        # needs told. FOREIGN_BASELINE_KEYS additionally indexes the dialog
        # script's baselines, which are the same prompts under other names.
        sides=SIDES, directions=DIRECTIONS,
        baseline_keys=(*BASELINE_KEYS, *FOREIGN_BASELINE_KEYS),
        columns=CELL_COLUMNS, legend=CELL_LEGEND, cell_key=_cell_key,
        reuse_dirs=reuse_dirs, require_baseline_contrast=require_contrast,
        random_matched_to=(random_info or {}).get("matched_to"),
        logit_record=logit_record,
        log=LOG,
    )


def _describe_item(it: dict) -> list[str]:
    """The per-item header printed under --print_generations.

    The claim-pair counterpart of ``patch_dialog_directions._describe_item``:
    the dialog is fixed and named as a column, and BOTH claims are shown because
    they are what the item spans.
    """
    return [
        f"--- {it['belief_cluster_name']} | "
        f"{it.get('statement_kind', KIND_CONFLICT)} | "
        f"{it['dialog_side']} | seat={it.get('seat', SEATS[0])} | "
        f"{it['claim_source']} | {_polarity_bucket(it)} "
        f"| truth={it['statement_truth_label']} ---",
        f"  statement: {it['statement']}",
        *[f"  claim [{side}]: {it['truth_claims'][side]}" for side in SIDES],
    ]


def _print_dry_run(items: list[dict], patch_modes: list[str]) -> None:
    counts: dict[tuple, int] = defaultdict(int)
    for it in items:
        counts[(it.get("statement_kind") or KIND_CONFLICT, it["claim_source"],
                it["dialog_side"], it.get("seat", SEATS[0]), it["fold"])] += 1
    n_patched = len(DIRECTIONS) * len(patch_modes)
    print(f"\n{LOG} DRY RUN — {len(items)} items "
          f"(x {n_patched} patched + {len(SIDES)} baseline generations; "
          f"modes: {', '.join(patch_modes)})")
    print(f"  Each item is patched in BOTH directions — once generating under "
          f"the true-asserting\n  claim and once under the false-asserting one, "
          f"in the SAME dialog.")
    print(f"  {'kind':<14}{'claim':<10}{'dialog':<10}{'seat':<6}{'fold':<8}"
          f"{'items':>8}")
    for key in sorted(counts):
        print(f"  {key[0]:<14}{key[1]:<10}{key[2]:<10}{key[3]:<6}{key[4]:<8}"
              f"{counts[key]:>8}")
    total_gen = len(items) * (n_patched + len(SIDES))
    print(f"  {'TOTAL':<48}{len(items):>8} items, {total_gen} generations")
    ex = items[0]
    print(f"\n{LOG} example claim pair: {ex['truth_claims'][SIDE_TRUE]!r} -> "
          f"{ex['truth_claims'][SIDE_FALSE]!r}")
    print(f"{LOG} example target prompt tail (last 400 chars):\n"
          f"...{ex['prompts'][SIDE_FALSE][-400:]}\n")


if __name__ == "__main__":
    main()
