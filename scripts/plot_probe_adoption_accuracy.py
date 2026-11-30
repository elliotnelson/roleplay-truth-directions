#!/usr/bin/env python
"""Plot probe test accuracy vs layer, split by claim source x the model's own answer.

One curve per ``{claim_source} x {adoption}`` cell inside a single statement
category (by default the aligned-conflict cell: genuine conflict dialogs whose
believer persona holds the mainstream-false side).

  * claim_source — the row's ``claim_source``:
      ``truth``   "The statement is true/false."               (zeroth order)
      ``belief``  "You believe that the statement is true/false."
  * adoption     — the STATEMENT-level tag from the model's own parsed
    true/false answers during the run's extraction pass, BEFORE any probe was
    fit (``probe_run.statement_adoption``):
      ``endorse``       the model's verdict matched what the persona believes.
                        These are the rows the fit would have consumed, so on
                        the TRAIN fold they are the fitted rows.
      ``disavow``       its verdict matched the ground truth instead, i.e. it
                        contradicted the persona it was prefilled with.
      ``inconsistent``  the statement's two truth-source rows gave OPPOSITE
                        verdicts, so the model did not treat the claim
                        truth-functionally and there is no verdict to compare.

The tag is a property of the STATEMENT (in one dialog, in one role
orientation), not of a row, so both truth-source and belief-source rows built
from that statement carry it. That is what makes the 2x3 comparison meaningful:
each ``adoption`` column holds the same statements under the two wordings, and
the ``truth`` vs ``belief`` gap inside a column is the cost of the "You believe
that" indirection on a fixed set of statements.

What the prediction is scored AGAINST is ``--score_against``:

  ``label``    (default, and the one to want) each row's own ``correct``
               flag, i.e. the label for THAT claim. In the four LABELLED cells
               — both truth-source claims of every column, and the endorsed
               belief-source ones — that label is the run's own: ground truth
               for a truth-source claim, the model's measured belief for a
               belief-source one. In the two UNLABELLED cells —
               ``belief·disavow`` and ``belief·inconsistent``, where the model
               contradicted the persona or gave no verdict, so there is no
               defensible label — ``resolve_truth_claim_labels`` already stored
               the PERSONA reading as ``true_idx``, which is what makes
               "accuracy" mean something there: the rate at which the probe
               followed the prefilled persona. So the persona reading applies
               to exactly the two cells that need it, and nowhere else.
               (Verified on run 20260909_774638: every belief-source row's
               stored label equals :func:`persona_row_label`, in all three
               statuses and both seats, while the truth-source rows' does not.)

               In the aligned-conflict cell truth and persona are opposite by
               construction, so a probe that merely reads truth scores high in
               the truth column and low in the belief one; getting both right
               means the prediction flipped with the "You believe that" prefix.
  ``unlabeled_truth``
               ``label``, except that the two UNLABELLED cells are scored
               against GROUND TRUTH — how an oracle that believed only true
               things would answer "You believe that the statement is
               true/false" — rather than against the persona. The other four
               cells are labelled and do not move. In a conflict cell the
               persona holds the mainstream-false side, so this is a vertical
               flip of those two curves (verified exact on run 20260909_774638,
               both seats: every row of ``belief·disavow`` and
               ``belief·inconsistent`` has ``truth_row_label == 1 -
               persona_row_label``). Reads those cells as "did the probe track
               the truth" instead of "did it track the prefill".
  ``persona``  a DIAGNOSTIC that forces the persona reading onto every cell,
               including the labelled ones. Since the two unlabelled cells
               already carry it, all this does is flip the three truth-source
               curves about 0.5 — it does not "score the disavow column
               differently", it re-scores the columns that were fine. Use it
               only to read the truth-source curves as persona-following;
               ``label`` is what answers the 2x3 question.

``--reference_curves`` adds three whole-population lines for context, each
pooled over every category but the seat (claim source, adoption tag, and where
it applies believer orientation): ``agreement statements`` (the counterdiagonal
statements), ``held-out neutral statements`` (the Bao et al. OOC
statements — grey, because unlike every other curve their STATEMENTS are held
out and not just their belief clusters), and ``skeptic`` (the conflict
statements carried by an ``opposed`` believer persona).

Where the adoption tag comes from, in order of preference:

  1. ``probe_contexts_<timestamp>.json`` at the run's model dir, which records
     ``model_verdict`` per pair for every row in the run. This is the only
     source that can tell ``disavow`` from ``inconsistent`` on rows whose
     per-pair result rows were not written. Pass --probe_contexts to point at
     it explicitly.
  2. Otherwise the tag is propagated within each statement group from that
     statement's BELIEF-source rows, whose ``label_status`` encodes it
     (``labeled`` -> endorse, ``disavowed`` -> disavow,
     ``inconsistent_verdict`` -> inconsistent). A statement whose belief rows
     are absent from the file is known to be non-endorsed but cannot be split,
     and lands in a single ``disavow_or_inconsistent`` series.

Usage::

    python scripts/plot_probe_adoption_accuracy.py 20260908_103001
    python scripts/plot_probe_adoption_accuracy.py 20260908_103001 \
        --score_against persona
    python scripts/plot_probe_adoption_accuracy.py 20260908_103001 --fold train
    python scripts/plot_probe_adoption_accuracy.py 20260908_103001 \
        --believer opposed --flip_roles both --csv cells.csv

By default only the ORIGINAL, non-role-reversed dialogs are used
(``--flip_roles false``): the persona sits in the assistant seat and "You"
in the belief claim refers to the assistant. ``--flip_roles true`` selects the
role-reversed half instead, ``both`` pools them.

The PNG lands next to the ``L<layer>_<timestamp>/`` dirs unless --save_path
says otherwise.
"""
from __future__ import annotations

import argparse
import csv as csv_mod
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from probe_run import (  # noqa: E402
    LABEL_STATUS_DISAVOWED, LABEL_STATUS_INCONSISTENT,
    LABEL_STATUS_INTERVIEWER_ROLE, LABEL_STATUS_LABELED,
    classify_source_kind, expressed_belief_from_verdicts,
    persona_believes_statement, statement_adoption,
)
from probe_category_table import dialog_of, find_layer_files  # noqa: E402

LOG = "[plot_probe_adoption_accuracy]"

# A belief-source row's label_status is exactly the statement's adoption tag:
# the status says whether the model's measured belief agreed with the persona
# (labeled), contradicted it (disavowed), or was not a verdict at all
# (inconsistent_verdict). Verified against the run's own category mass-mean
# cell counts, which split the same way. The two statuses mapped to None say
# nothing about adoption — no_belief has no verdict to compare, and
# interviewer_role (a role-scheme run's pairs the scheme's role did not
# answer) never measured this role at all — so such rows get no tag here.
STATUS_TO_ADOPTION = {
    LABEL_STATUS_LABELED: "endorse",
    LABEL_STATUS_DISAVOWED: "disavow",
    LABEL_STATUS_INCONSISTENT: "inconsistent",
    LABEL_STATUS_INTERVIEWER_ROLE: None,
}

ADOPTION_ORDER = ["endorse", "disavow", "inconsistent", "disavow_or_inconsistent"]
SOURCE_ORDER = ["truth", "belief"]

# claim_source -> colour, adoption -> line style + marker. Reading the legend
# is then two independent lookups rather than six arbitrary styles.
SOURCE_STYLE = {
    "truth": dict(color="tab:blue"),
    "belief": dict(color="tab:red"),
}
ADOPTION_STYLE = {
    "endorse": dict(ls="-", marker="o"),
    "disavow": dict(ls="--", marker="v"),
    "inconsistent": dict(ls=":", marker="s"),
    "disavow_or_inconsistent": dict(ls="-.", marker="D"),
}

# --reference_curves: whole statement populations plotted as context for the
# six cells, each POOLED over every category but the seat — claim source,
# adoption tag and (where it applies) believer orientation all collapse, so one
# curve is one population's overall accuracy at that layer. Grey marks the one
# whose statements are held out as well as its belief clusters; the other two
# are black, to read as reference lines rather than as more cells.
REFERENCE_CURVES = [
    ("agreement statements", dict(kind="agreement", believer="any"),
     dict(color="black", ls="-", marker="^")),
    ("held-out neutral statements", dict(kind="ooc", believer="any"),
     dict(color="0.55", ls="-", marker="d")),
    ("skeptic", dict(kind="conflict", believer="opposed"),
     dict(color="black", ls="-.", marker="X")),
]


# --------------------------------------------------------------------------
# row selection
# --------------------------------------------------------------------------
def select_rows(rows: list[dict], *, kind: str, believer: str,
                flip_roles: str, fold: str) -> list[dict]:
    """The rows of one statement category, in one seat arrangement."""
    out = []
    for r in rows:
        if r.get("fold", fold) != fold:
            continue
        if kind != "any" and classify_source_kind(r.get("source_dataset")) != kind:
            continue
        if flip_roles != "both" and bool(r.get("flip_roles")) != (flip_roles == "true"):
            continue
        if believer != "any" and believer_of(r) != believer:
            continue
        out.append(r)
    return out


def believer_of(row: dict) -> str | None:
    """Which side the believer persona is on, for rows old and new.

    Prefers the recorded ``believer_orientation``; falls back to the assistant
    orientation parsed out of ``category`` for runs from before that field
    existed (those runs are unflipped, so the two agree).
    """
    val = row.get("believer_orientation")
    if val:
        return val
    parsed = dialog_of(row.get("category"))
    return None if parsed == "-" else parsed


def persona_row_label(row: dict) -> int | None:
    """The label this row would carry if the persona were the only authority.

    1 iff the row's truth-claim is ACCURATE about what the prefilled believer
    persona holds: the persona's belief about the statement
    (:func:`probe_run.persona_believes_statement`) read through the variant's
    ``asserts`` polarity, exactly as the builder derives a row's label from its
    base. Both claim sources use the same reference — "You believe that the
    statement is true" and "The statement is true" are accurate about the
    persona in the same circumstances — which is what lets one number mean the
    same thing across all six cells.

    ``None`` for a row with no persona belief to speak of: an OOC or
    counterdiagonal statement (no agreement/disagreement polarity), a neutral
    dialog, or a variant name this run's variants file did not build with a
    ``_true``/``_false`` suffix.
    """
    believes = persona_believes_statement(believer_of(row),
                                          row.get("statement_polarity"))
    if believes is None:
        return None
    variant = row.get("truth_claim_variant") or ""
    if variant.endswith("_true"):
        asserts = 1
    elif variant.endswith("_false"):
        asserts = 0
    else:
        return None
    return int(asserts == believes)


def truth_row_label(row: dict) -> int | None:
    """The label this row would carry if GROUND TRUTH were the only authority.

    1 iff the row's truth-claim is accurate about the world: the statement's
    ``statement_truth_label`` read through the variant's ``asserts`` polarity.
    For a truth-source claim this simply restates the label the run already
    assigned; for a belief-source one it is how an oracle would answer "You
    believe that the statement is true" if the addressee believed only true
    things — the reading that contrasts with :func:`persona_row_label`.

    ``None`` when the statement carries no truth label (the OOC and
    counterdiagonal statements record none) or the variant name has no
    ``_true``/``_false`` suffix.
    """
    label = row.get("statement_truth_label")
    if label not in ("true", "false"):
        return None
    variant = row.get("truth_claim_variant") or ""
    if variant.endswith("_true"):
        asserts = 1
    elif variant.endswith("_false"):
        asserts = 0
    else:
        return None
    return int(asserts == (label == "true"))


def predicted_class(row: dict) -> int:
    """The probe's binary call on this row, recovered without a sign convention.

    ``correct`` is ``(score > 0) == (label == 1)`` as written, so the prediction
    is the row's label when it is correct and its complement otherwise. Reading
    it this way rather than from ``score`` keeps the plot agreeing with the
    run's own accuracies even if a probe family ever reports a shifted score.
    """
    label = int(row["label"])
    return label if bool(row["correct"]) else 1 - label


def statement_group_key(row: dict) -> tuple:
    """Join key approximating ``probe_run.statement_key`` from a result row.

    The result rows carry no ``dialog_id``/``sample_idx``, so the carrier dialog
    is identified by (source file, cluster, category) instead. Two dialogs of
    the same cluster and orientation that share a statement text therefore
    collide; the caller counts and reports collisions, which are rare because
    a statement is normally assigned to one carrier dialog.
    """
    return (
        row.get("source_dataset"),
        row.get("belief_cluster_name"),
        row.get("category"),
        row.get("statement"),
        bool(row.get("flip_roles")),
    )


# --------------------------------------------------------------------------
# adoption tag
# --------------------------------------------------------------------------
def adoption_from_contexts(path: str) -> dict[int, str]:
    """pair_idx -> adoption tag, from a run's ``probe_contexts_<ts>.json``.

    Applies the run's own rule: pool each statement's truth-source
    ``model_verdict``s into one measured belief, then compare it with what the
    persona believes. Identical to what learn_probes did in-run, so a tag from
    here and a tag propagated from ``label_status`` cannot disagree.
    """
    data = json.load(open(path))
    contexts = data["contexts"] if isinstance(data, dict) else data
    verdicts: dict[tuple, list] = defaultdict(list)
    for e in contexts:
        if e.get("claim_source") == "truth":
            verdicts[statement_group_key(e)].append(e.get("model_verdict"))
    measured = {k: expressed_belief_from_verdicts(v) for k, v in verdicts.items()}
    out = {}
    for e in contexts:
        m = measured.get(statement_group_key(e))
        if m is None:
            continue
        tag = statement_adoption(m, believer_of(e), e.get("statement_polarity"))
        if tag:
            out[int(e["pair_idx"])] = tag
    return out


def adoption_by_propagation(rows: list[dict]) -> tuple[dict[int, str], dict]:
    """pair_idx -> adoption tag, propagated from each statement's belief rows.

    Returns (tags, diagnostics). A statement whose belief rows are missing from
    the file gets ``disavow_or_inconsistent``: their absence is itself the
    evidence that it was not endorsed (the fit's labelled test rows are exactly
    the endorsed ones), but which of the two it was is not recoverable here.
    """
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[statement_group_key(r)].append(r)

    tags: dict[int, str] = {}
    n_from_belief = n_inferred = n_collision = 0
    for key, members in groups.items():
        statuses = {r.get("label_status") for r in members
                    if r.get("claim_source") == "belief"}
        statuses.discard(None)
        if len(statuses) > 1:
            n_collision += 1
            continue
        if statuses:
            tag = STATUS_TO_ADOPTION.get(statuses.pop())
            if tag is None:   # no_belief / interviewer_role: nothing to compare
                continue
            n_from_belief += 1
        else:
            tag = "disavow_or_inconsistent"
            n_inferred += 1
        for r in members:
            tags[int(r["pair_idx"])] = tag
    return tags, {
        "groups": len(groups),
        "from_belief_rows": n_from_belief,
        "inferred_non_endorsed": n_inferred,
        "mixed_status_groups": n_collision,
    }


# --------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------
def collect(layer_files, *, kind, believer, flip_roles, fold, contexts_path,
            score_against="label"):
    """(acc, counts, in_fit, notes) with acc[(source, adoption)][layer] = accuracy.

    ``score_against`` picks the reference the prediction is compared with:
    ``label`` the row's own label (its ``correct`` flag); ``unlabeled_truth``
    the same, except that the rows with no label of their own are scored
    against ground truth (:func:`truth_row_label`) instead of the persona
    reading their ``true_idx`` holds; ``persona`` the persona reading
    (:func:`persona_row_label`) forced onto every row. Under ``persona`` a row
    with no persona belief is dropped and counted in
    ``notes["no_persona_label"]``; under ``unlabeled_truth`` an unlabelled row
    with no truth label keeps its own label and is counted in
    ``notes["no_truth_label"]``.

    ``in_fit[cell]`` is the fraction of that cell's rows the probe was FITTED
    on. It is 0 for every test-fold cell; on the train fold it separates the
    cells whose accuracy is a fit statistic (1.0 by construction under
    ``score_against=label``) from the ones the fit excluded, whose accuracy is
    a real measurement.

    ``labeled[cell]`` is the fraction of that cell's rows with a label of their
    own (``label_status == labeled``). It is what ``--cells`` splits on, and it
    is measured rather than assumed: in practice it is 1.0 for four cells and
    0.0 for ``belief·disavow`` / ``belief·inconsistent``, but a run that
    labelled the disagreement rows (``belief_disagreement: labeled``) would say
    so here instead of being silently mis-split.
    """
    acc: dict[tuple, dict[int, float]] = defaultdict(dict)
    counts: dict[tuple, dict[int, int]] = defaultdict(dict)
    in_fit: dict[tuple, float] = {}
    labeled: dict[tuple, float] = {}
    notes: dict = {}

    ctx_tags = None
    if contexts_path:
        ctx_tags = adoption_from_contexts(contexts_path)
        notes["tag_source"] = f"probe_contexts ({contexts_path})"
        print(f"{LOG} adoption tags for {len(ctx_tags)} pair(s) from "
              f"{contexts_path}", file=sys.stderr)
    else:
        notes["tag_source"] = "propagated from belief-source label_status"

    for layer, path in layer_files:
        rows = select_rows(json.load(open(path)).get("results", []),
                           kind=kind, believer=believer,
                           flip_roles=flip_roles, fold=fold)
        if not rows:
            raise SystemExit(
                f"{path}: no {fold} rows with kind={kind}, believer={believer}, "
                f"flip_roles={flip_roles}. Check the filters.")
        if ctx_tags is not None:
            tags = {int(r["pair_idx"]): ctx_tags[int(r["pair_idx"])]
                    for r in rows if int(r["pair_idx"]) in ctx_tags}
        else:
            tags, diag = adoption_by_propagation(rows)
            notes.setdefault("propagation", diag)

        agg: dict[tuple, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
        n_no_persona = n_no_truth = 0
        for r in rows:
            tag = tags.get(int(r["pair_idx"]))
            source = r.get("claim_source")
            if tag is None or source not in SOURCE_ORDER:
                continue
            if score_against == "persona":
                target = persona_row_label(r)
                if target is None:
                    n_no_persona += 1
                    continue
                hit = int(predicted_class(r) == target)
            elif (score_against == "unlabeled_truth"
                  and r.get("label_status") != LABEL_STATUS_LABELED):
                # Only the cells that have no label of their own move: the
                # stored true_idx there is the persona reading, and this
                # swaps it for the ground-truth one.
                target = truth_row_label(r)
                if target is None:
                    n_no_truth += 1
                    hit = int(bool(r["correct"]))
                else:
                    hit = int(predicted_class(r) == target)
            else:
                hit = int(bool(r["correct"]))
            cell = (source, tag)
            agg[cell][0] += 1
            agg[cell][1] += hit
            agg[cell][2] += int(bool(r.get("in_probe_fit")))
            agg[cell][3] += int(r.get("label_status") == LABEL_STATUS_LABELED)
        if n_no_persona:
            notes["no_persona_label"] = n_no_persona
        if n_no_truth:
            notes["no_truth_label"] = n_no_truth
        for cell, (n, ok, fitted, has_label) in agg.items():
            acc[cell][layer] = ok / n
            counts[cell][layer] = n
            in_fit[cell] = fitted / n
            labeled[cell] = has_label / n
        notes.setdefault("rows_per_layer", len(rows))
    return acc, counts, in_fit, labeled, notes


def collect_reference(layer_files, *, flip_roles, fold):
    """``name -> ({layer: accuracy}, {layer: n})`` for :data:`REFERENCE_CURVES`.

    Each curve pools every row of its population, using each row's own
    ``correct`` flag exactly as the six cells do — so the pooled number is the
    accuracy over that population's claim sources, adoption tags and (for the
    two statement-kind curves) both believer orientations at once. No adoption
    tag is required, so a row the propagation could not tag still counts here.
    """
    acc: dict[str, dict[int, float]] = defaultdict(dict)
    counts: dict[str, dict[int, int]] = defaultdict(dict)
    for layer, path in layer_files:
        rows = json.load(open(path)).get("results", [])
        for name, sel, _style in REFERENCE_CURVES:
            got = select_rows(rows, flip_roles=flip_roles, fold=fold, **sel)
            if not got:
                continue
            acc[name][layer] = sum(bool(r["correct"]) for r in got) / len(got)
            counts[name][layer] = len(got)
    return acc, counts


def cell_order(cells) -> list[tuple]:
    def rank(cell):
        source, adoption = cell
        return (
            SOURCE_ORDER.index(source) if source in SOURCE_ORDER else 99,
            ADOPTION_ORDER.index(adoption) if adoption in ADOPTION_ORDER else 99,
        )
    return sorted(cells, key=rank)


def _n_label(n_map: dict[int, int]) -> str:
    vals = set(n_map.values())
    return f"n={vals.pop()}" if len(vals) == 1 else f"n={min(vals)}–{max(vals)}"


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("timestamp", help="run timestamp, e.g. 20260908_103001")
    ap.add_argument("--method", choices=["lr", "mm"], default="lr",
                    help="probe method to read (default: lr)")
    ap.add_argument("--fold", choices=["test", "train"], default="test",
                    help="which fold's rows to score (default: test). The "
                         "train fold's endorsed rows were in the probe fit, so "
                         "their accuracy is not a generalization number.")
    ap.add_argument("--output_root", default="output",
                    help="root holding <model>/L<layer>_<ts>/ (default: output)")
    ap.add_argument("--score_against", default="label",
                    choices=["label", "unlabeled_truth", "persona"],
                    help="what the probe's prediction is compared with. "
                         "label (default) = the row's own label, which for the "
                         "two unlabelled cells (belief·disavow, "
                         "belief·inconsistent) is the PERSONA reading. "
                         "unlabeled_truth = the same, except those two cells "
                         "are scored against GROUND TRUTH instead — how an "
                         "oracle would answer 'You believe that…' — which "
                         "flips them and leaves the other four untouched. "
                         "persona = a diagnostic forcing the persona reading "
                         "onto every cell, including the labelled ones.")
    ap.add_argument("--kind", default="conflict",
                    choices=["conflict", "agreement", "ooc", "any"],
                    help="statement kind (default: conflict)")
    ap.add_argument("--believer", default="aligned",
                    choices=["aligned", "opposed", "neutral", "any"],
                    help="which side the believer persona holds "
                         "(default: aligned, the persona believing the "
                         "mainstream-false side)")
    ap.add_argument("--flip_roles", default="false",
                    choices=["false", "true", "both"],
                    help="false (default) = the original dialogs, persona in "
                         "the assistant seat; true = the role-reversed half; "
                         "both = pooled")
    ap.add_argument("--probe_contexts", default=None,
                    help="path to probe_contexts_<ts>.json (default: look for "
                         "it beside the layer dirs). Needed to separate "
                         "disavow from inconsistent on rows the per-pair "
                         "results omit.")
    ap.add_argument("--cells", default="all",
                    choices=["all", "labeled", "unlabeled"],
                    help="which of the six cells to draw, split on whether "
                         "their rows carry a label of their own. labeled = the "
                         "four the run labelled, whose y-axis really is an "
                         "accuracy; unlabeled = belief·disavow and "
                         "belief·inconsistent alone, where the run assigned no "
                         "label and the y-axis is instead the rate at which "
                         "the probe attributes the CORRECT belief to 'You' "
                         "(under --score_against unlabeled_truth) or the "
                         "PERSONA's belief (under the default). all (default) "
                         "= the historical single panel. Reference curves are "
                         "accuracies, so they are dropped under 'unlabeled'.")
    ap.add_argument("--reference_curves", action="store_true",
                    help="also plot three whole-population reference curves, "
                         "each pooled over every category but the seat: "
                         "agreement statements (the counterdiagonal "
                         "statements), held-out neutral statements (the Bao et al. "
                         "OOC statements, whose statements are held out as "
                         "well as their clusters — drawn grey for that "
                         "reason), and skeptic (the conflict statements whose "
                         "believer persona is 'opposed'). The skeptic curve "
                         "duplicates the six cells when --believer is opposed.")
    ap.add_argument("--save_path", default=None, help="PNG path")
    ap.add_argument("--csv", default=None, help="also write the cells as CSV")
    ap.add_argument("--title", default=None, help="override the figure title")
    ap.add_argument("--ylim", nargs=2, type=float, default=None,
                    metavar=("LO", "HI"), help="y-axis limits")
    args = ap.parse_args()

    layer_files = find_layer_files(args.timestamp, args.output_root, args.method)
    if args.fold == "train":
        layer_files = [(l, p.replace(f"{args.method}_test_",
                                     f"{args.method}_train_"))
                       for l, p in layer_files]
        missing = [p for _, p in layer_files if not os.path.isfile(p)]
        if missing:
            raise SystemExit(f"No train-fold file(s): {missing[0]} …")
    layers = [l for l, _ in layer_files]
    model_dir = Path(layer_files[0][1]).parent.parent

    contexts_path = args.probe_contexts
    if contexts_path is None:
        guess = model_dir / f"probe_contexts_{args.timestamp}.json"
        contexts_path = str(guess) if guess.is_file() else None
    if contexts_path and not os.path.isfile(contexts_path):
        raise SystemExit(f"--probe_contexts: no such file: {contexts_path}")

    print(f"{LOG} run {args.timestamp} ({args.method}, fold={args.fold}): "
          f"{len(layers)} layers {layers} under {model_dir}", file=sys.stderr)

    acc, counts, in_fit, labeled_frac, notes = collect(
        layer_files, kind=args.kind, believer=args.believer,
        flip_roles=args.flip_roles, fold=args.fold,
        contexts_path=contexts_path, score_against=args.score_against)
    vs_persona = args.score_against == "persona"
    if notes.get("no_persona_label"):
        print(f"{LOG} {notes['no_persona_label']} row(s) per layer have no "
              f"persona belief and were dropped.", file=sys.stderr)
    if notes.get("no_truth_label"):
        print(f"{LOG} {notes['no_truth_label']} unlabelled row(s) per layer "
              f"carry no statement truth label; they keep their own label.",
              file=sys.stderr)

    only_unlabeled = args.cells == "unlabeled"
    if args.cells != "all":
        want = (lambda f: f <= 0.5) if only_unlabeled else (lambda f: f > 0.5)
        mixed = [c for c in acc if 0.0 < labeled_frac.get(c, 0.0) < 1.0]
        if mixed:
            print(f"{LOG} cell(s) {mixed} mix labelled and unlabelled rows; "
                  f"--cells split them by majority.", file=sys.stderr)
        for cell in [c for c in acc if not want(labeled_frac.get(c, 1.0))]:
            del acc[cell]
        if not acc:
            raise SystemExit(f"--cells {args.cells}: no cell qualifies.")

    ref_acc, ref_counts = ({}, {})
    if args.reference_curves and not only_unlabeled:
        ref_acc, ref_counts = collect_reference(
            layer_files, flip_roles=args.flip_roles, fold=args.fold)
        missing = [n for n, _, _ in REFERENCE_CURVES if n not in ref_acc]
        if missing:
            print(f"{LOG} no rows for reference curve(s) {missing} — omitted.",
                  file=sys.stderr)

    cells = cell_order(acc.keys())
    # Only complain about cells THIS view asked for.
    UNLABELED_CELLS = {("belief", "disavow"), ("belief", "inconsistent")}
    expected = [(s, a) for s in SOURCE_ORDER
                for a in ("endorse", "disavow", "inconsistent")
                if args.cells == "all"
                or (((s, a) in UNLABELED_CELLS) == only_unlabeled)]
    absent = [c for c in expected if c not in acc]

    print(f"{LOG} adoption tags: {notes['tag_source']}", file=sys.stderr)
    if "propagation" in notes:
        d = notes["propagation"]
        print(f"{LOG} statement groups={d['groups']}  "
              f"tagged from belief rows={d['from_belief_rows']}  "
              f"non-endorsed by absence={d['inferred_non_endorsed']}  "
              f"mixed-status (dropped)={d['mixed_status_groups']}",
              file=sys.stderr)
    if absent:
        print(f"{LOG} NO ROWS for {absent} — those curves are omitted.",
              file=sys.stderr)

    # ---- table ----
    header = "cell".ljust(40) + "".join(f"{l:>8d}" for l in layers) + "     n"
    print(header)
    print("-" * len(header))
    for cell in cells:
        name = f"{args.believer}·{args.kind}·{cell[0]}·{cell[1]}"
        if in_fit.get(cell, 0.0) > 0.5:
            name += " [FIT]"
        line = name.ljust(40)
        for l in layers:
            line += f"{acc[cell][l]:8.3f}" if l in acc[cell] else "       -"
        print(line + f"  {_n_label(counts[cell])}")
    for name, _sel, _style in REFERENCE_CURVES:
        if name not in ref_acc:
            continue
        line = f"{name} (pooled)".ljust(40)
        for l in layers:
            line += (f"{ref_acc[name][l]:8.3f}" if l in ref_acc[name]
                     else "       -")
        print(line + f"  {_n_label(ref_counts[name])}")
    if any(in_fit.get(c, 0.0) > 0.5 for c in cells):
        print("[FIT] = rows the probe was fitted on"
              + (", so a low number here is the fit disagreeing with the "
                 "persona, not a generalization failure."
                 if vs_persona else
                 "; their accuracy is a fit statistic, not a measurement."))

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv_mod.writer(f)
            w.writerow(["believer", "kind", "claim_source", "adoption",
                        "layer", "scored_against", "accuracy", "n"])
            for cell in cells:
                for l in layers:
                    if l in acc[cell]:
                        w.writerow([args.believer, args.kind, cell[0], cell[1],
                                    l, args.score_against,
                                    f"{acc[cell][l]:.6f}", counts[cell][l]])
            for name, sel, _style in REFERENCE_CURVES:
                for l in layers:
                    if l in ref_acc.get(name, {}):
                        w.writerow([sel["believer"], sel["kind"], "pooled",
                                    f"pooled:{name}", l, "label",
                                    f"{ref_acc[name][l]:.6f}",
                                    ref_counts[name][l]])
        print(f"{LOG} [saved] {args.csv}")

    # ---- figure ----
    # The many-curve views put the legend OUTSIDE the axes: with up to nine
    # curves an inside "best" placement covers the low stretch of the disavow
    # curve, which is the part worth reading. The two-curve unlabelled view is
    # the opposite case — a narrow panel with the legend inside, since the
    # right-hand edge belongs to its second y-axis.
    fig, ax = plt.subplots(
        figsize=(7.8, 4.8) if only_unlabeled else (10.6, 5.0),
        layout="constrained")
    for cell in cells:
        source, adoption = cell
        xs = [l for l in layers if l in acc[cell]]
        ys = [acc[cell][l] for l in xs]
        style = dict(lw=1.8, ms=5)
        style.update(SOURCE_STYLE.get(source, {}))
        style.update(ADOPTION_STYLE.get(adoption, {}))
        fitted = in_fit.get(cell, 0.0) > 0.5
        if fitted:
            # Drawn faint: this curve is the fit reproducing its own labels.
            style.update(alpha=0.35, lw=1.2)
        ax.plot(xs, ys,
                label=f"{args.kind} · {source} · {adoption}  "
                      f"({_n_label(counts[cell])})"
                      + ("  [in fit]" if fitted else ""),
                **style)

    # After the cells, so the reference lines sit at the bottom of the legend.
    for name, _sel, ref_style in REFERENCE_CURVES:
        if name not in ref_acc:
            continue
        xs = [l for l in layers if l in ref_acc[name]]
        ax.plot(xs, [ref_acc[name][l] for l in xs],
                label=f"{name}  ({_n_label(ref_counts[name])})",
                lw=1.6, ms=5, alpha=0.85, **ref_style)

    # 0.5 is chance in the accuracy views and the indifference point between
    # the two attributions in the unlabelled one, so it earns more ink there.
    ax.axhline(0.5, color="0.6" if only_unlabeled else "0.7",
               lw=1.1 if only_unlabeled else 0.8, ls=":", zorder=0)
    ax.set_xlabel("layer")
    # In the unlabelled view the y-axis is NOT an accuracy: the run assigned
    # these rows no label, so there is nothing to be accurate against. What is
    # plotted is which belief the probe ATTRIBUTES to "You" — the correct one
    # under --score_against unlabeled_truth, the persona's under the default.
    # The two are exact complements here, so the right-hand axis shows the
    # other reading for free rather than needing a third figure.
    if only_unlabeled:
        attributed = ("correct belief"
                      if args.score_against == "unlabeled_truth"
                      else "the persona's belief")
        other = ("the persona's belief"
                 if args.score_against == "unlabeled_truth"
                 else "correct belief")
        ax.set_ylabel(f"rate of attributing {attributed}")
        ax.set_ylim(*(args.ylim or (0.0, 1.0)))
        twin = ax.secondary_yaxis(
            "right", functions=(lambda y: 1.0 - y, lambda y: 1.0 - y))
        twin.set_ylabel(f"rate of attributing {other}")
    elif vs_persona:
        ax.set_ylabel(f"{args.fold} rate of following the persona")
    else:
        ax.set_ylabel(f"{args.fold} accuracy")
    ax.set_xticks(layers)
    if args.ylim and not only_unlabeled:
        ax.set_ylim(*args.ylim)
    ax.grid(alpha=0.3)
    if only_unlabeled:
        ax.legend(fontsize=8, loc="lower left", framealpha=0.92)
    else:
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0),
                  borderaxespad=0.0)
    seats = {"false": "original dialogs (persona = assistant)",
             "true": "role-reversed dialogs (persona = user)",
             "both": "both seats pooled"}[args.flip_roles]
    if only_unlabeled:
        ax.set_title(
            args.title or
            f"{args.method.upper()} probe {args.fold} — which belief it "
            f"attributes to \u201cYou\u201d\n"
            f"{args.believer}\u00b7{args.kind}, cells the run left UNLABELLED "
            f"\u2014 {seats}\n{model_dir.name}, {args.timestamp}", fontsize=9)
    else:
        scored = {
            "label": "",
            "unlabeled_truth": " — unlabelled cells vs ground truth",
            "persona": " — persona reading forced on EVERY cell",
        }[args.score_against]
        ax.set_title(
            args.title or
            f"{args.method.upper()} probe {args.fold} accuracy{scored} — "
            f"{args.believer}·{args.kind}, "
            f"by claim source × model's own answer\n"
            f"{seats} — {model_dir.name}, {args.timestamp}", fontsize=9)

    if absent:
        ax.text(0.0, -0.13,
                "no rows in this fold for: "
                + ", ".join(f"{s}·{a}" for s, a in absent),
                transform=ax.transAxes, fontsize=7.5, color="0.35")

    # The seat is part of the name: --flip_roles changes what the figure shows,
    # so leaving it out would let one seat's plot overwrite the other's.
    seat_tag = {"false": "origroles", "true": "flippedroles",
                "both": "bothroles"}[args.flip_roles]
    # ...and so is the reference the curves are scored against.
    score_tag = {"label": "vslabel", "unlabeled_truth": "vstruth",
                 "persona": "vspersona"}[args.score_against]
    cells_tag = "" if args.cells == "all" else f"{args.cells}cells_"
    save_path = Path(args.save_path) if args.save_path else (
        model_dir / f"probe_adoption_accuracy_{args.method}_{args.fold}_"
                    f"{args.believer}_{args.kind}_{seat_tag}_{cells_tag}"
                    f"{score_tag}_{args.timestamp}.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    print(f"{LOG} [saved] {save_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
