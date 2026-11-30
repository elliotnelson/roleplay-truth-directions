"""evaluate_probes.py — score already-trained probes on freshly built prompts.

The testing counterpart of ``run_experiment.py``. Everything about how the
prompts are built is identical: the same declarative ``experiments/*.yaml``
blocks (``model`` / ``folds`` / ``dialogs`` / ``prompts`` / ``label_scheme`` /
``ooc`` / ``counterdiagonal`` / ``truth_claim``), read by the same code —
``run_experiment.prepare`` runs the counterdiagonal and OOC builders and
assembles the ``learn_probes.py`` argv the YAML means, then
``learn_probes.parse_args`` / ``build_truth_claim_spec`` /
``build_experiment_config`` (the functions training itself calls) turn it into
the ``ExperimentConfig`` the prompts are rendered under. What differs is the
last step: nothing is fitted. A ``probes:`` block names a training run by
timestamp (optionally narrowed to a layer range) and every one of its layers'
probes is READ and scored on these prompts.

That split is what makes the two out-of-distribution axes independent:

* **claim wording** — ``truth_claim.variants_file`` can name variants the probe
  never saw (``prompts/truth_claim_variants_test.json``: "Most people believe
  that …", "It is your opinion that …"). The claim text is not part of the
  belief-label scope key (see ``belief_labels.belief_scope_key``), so a reworded
  claim still resolves the model's expressed belief about each statement and
  therefore still carries a label.
* **belief clusters** — ``selection.belief_clusters`` picks the probe's train
  fold, its held-out test fold, or both. Results are always reported split by
  fold either way.

* **token positions** — ``probe_positions.regions`` reads the probes somewhere
  other than where they were fitted (``prompt_regions.py`` names; ``null`` =
  the fitted positions, read off the artifacts). A probe fitted at the final
  prompt token can be read across the whole question turn after the claim
  (``asker_all_after_claim``), say — the mean over those positions is the
  headline number, and a per-position table shows where along the turn the
  direction starts to carry the label.
* **seat** — ``prompts.role_flip: both`` builds every dialog twice, once as
  trained (the persona in the assistant seat, the user asking) and once
  role-reversed (the persona in the user seat, the assistant asking). The
  ``seat`` column splits the two halves everywhere; the ``asker_*`` regions
  read the same question-turn span in both.
* **no dialog** — a ``no_dialog:`` block (the training driver's, see
  ``run_experiment._resolve_no_dialog``) adds the same statements with NO
  conversation and no persona in front of them, the model's own baseline.
  They are a third value, ``none``, on the ``dialog`` axis next to ``aligned``
  and ``opposed``, and have to be asked for by name in
  ``selection.dialog_sides`` (``null`` still means the two personas). With
  ``no_dialog.only: true`` the run scores ONLY that condition — the way to
  test any trained probe with no dialog at all.

and they cross: a held-out claim on a held-out cluster is the doubly-OOD cell.

What the numbers mean
---------------------
Every row's label is the one training would have given it, assigned by the
same step: the dialog builder leaves a truth-claim row UNLABELLED and
``probe_run.resolve_truth_claim_labels`` labels it afterwards, because under
``truth_claim.belief_labels: in_run`` the "You believe that …" rows take their
label from the model's own answers on the same statement's "The statement is
true/false." rows — read off the final-token top-K the extraction records — so
those rows must be in the run (the script refuses a selection that drops
them). Every row is then scored, but only a row whose status is ``labeled``
counts toward ``acc``: a ``disavowed`` row (the persona's belief and the
model's measured belief disagree) or one with no measured belief
(``no_belief`` / ``inconsistent_verdict``) carries a fallback label — the
persona's reading, else ground truth — and is reported under the
``label_status`` marginal instead, as training reports them under
``by_label_status``. The label is 1 iff the claim is accurate about its base. For ``source='belief'`` variants that base is the
model's own expressed true/false belief, so on a claim the probe was NOT trained
on, ``accuracy`` is exactly the fraction of cases where the probe reads the new
wording the way it would read "You believe that the statement is …" — an
AGREEMENT rate, not a correctness rate, since "Most people believe …" is not a
claim about the model at all. The table therefore reports two things per cell:

* ``acc`` — agreement with that label.
* ``agree`` — agreement with the probe's OWN PREDICTION on the reference
  variant (the trained "You believe that …" claim) for the same statement and
  the same ``asserts`` polarity. The literal "does it predict the same thing"
  reading, available whenever the reference variants are in the run (they are,
  in ``truth_claim_variants_test.json``). Blank for the reference rows
  themselves: a row cannot disagree with itself, and counting those 1s would
  inflate every pooled figure they land in.

Cells are the full cross of ``fold × statement kind × dialog persona × seat ×
claim variant``, with per-axis marginals and an overall row, per layer. On a
multi-position read the row's score is the MEAN of its per-position scores (the
probe is linear, so that is also the score of the mean-pooled activation), and
a second table gives each position its own accuracy, by ``seat × fold``, keyed
by offset from the last probed position of the example — 0 is that position,
-1 the one before it. That anchor rather than the prompt's end is what lines
the two seats up: the text after the claim is the same in both question
templates, but the opener + prefill that follow it are not, so the same
question-turn token sits at a different distance from the prompt end in each
seat.

Usage
-----
    ./evaluate_probes.sh experiments/evalprobes_qwen32b.yaml
    python scripts/evaluate_probes.py --config <cfg> --dry-run
    python scripts/evaluate_probes.py --config <cfg> --set model.batch_size=8

``--dry-run`` builds every dataset, selects every row and prints the per-cell
counts WITHOUT loading the model — the cheap way to confirm the config selects
what you meant.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Make repo root + scripts dir importable however this is invoked.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(_REPO_ROOT), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import belief_labels as bl  # noqa: E402
from activations import (  # noqa: E402
    extract_multiposition_activations_multilayer,
    extract_paired_activations_multilayer,
    render_only,
)
from config import ExperimentConfig  # noqa: E402
from data import LABEL_UNRESOLVED, _resolve_dialogs_path  # noqa: E402
# The builders training itself calls, so these prompts ARE the training prompts
# (modulo the claim variants this run deliberately swaps) rather than a second
# reading of the same YAML.
from learn_probes import (  # noqa: E402
    _answer_records,
    _apply_pair_transforms,
    _assert_render_matches_model_tokenizer,
    _final_topk_from_layers,
    _load_cached_activations,
    _mean_pool_by_example,
    _parse_dialogs_statement_caps,
    _resolve_labels_per_scheme,
    _store_cached_activations,
    build_experiment_config,
    build_truth_claim_spec,
    parse_args as learn_probes_parse_args,
)
from probe_run import (  # noqa: E402
    LABEL_STATUS_LABELED,
    SEATS,
    make_timestamp,
    package_versions,
    pair_believer_orientation,
    setup_extraction,
    statement_key,
)
from probe_activation_cache import layer_cache_path  # noqa: E402
from steering import load_lr_probe  # noqa: E402
from generate_steered import _atomic_write_json  # noqa: E402
import run_experiment  # noqa: E402
from run_experiment import _apply_overrides, _get, _load_yaml  # noqa: E402
# The statement-kind classification and the selection helpers are shared
# verbatim with the patching / ablation scripts, so every experiment slices one
# dataset the same way.
from patch_dialog_directions import (  # noqa: E402
    ALL_STATEMENT_KINDS,
    KIND_CONFLICT,
    _check_probes_agree,
    build_training_pairs,
    resolve_layer_dirs,
    resolve_statement_kinds,
    select_dialog_sources,
)
from patch_claim_directions import (  # noqa: E402
    ALL_DIALOG_SIDES,
    CLAIM_SOURCES,
    resolve_claim_sources,
    resolve_dialog_sides,
)

LOG = "[evalprobes]"

# Probe artifacts this script can score. Both are a direction + bias written by
# learn_probes.py under the same schema, so they are read and scored identically.
PROBE_METHODS: tuple[str, ...] = ("lr", "mm")

# The results table's key columns, as (header, width). This IS the category
# breakdown: the belief-cluster fold, the statement kind, the dialog persona,
# the SEAT that persona sits in, and the claim variant.
#
# ``seat`` is "asst" for an ordinary row and "user" for its role-reversed twin
# (the same names, and the same meaning — which seat was asked about its beliefs
# — as ``category_mass_mean.PROBED_ROLES``). It is its own axis rather than a
# value of ``dialog`` because the two are independent: ``dialog`` is the
# BELIEVER's side, which a flip does not move, and ``seat`` is where that
# believer ended up. Without it a ``role_flip: both`` run would report one
# number per cell averaging the original and reversed halves together. A run
# with no flipped pairs simply has one constant "asst" column.
CELL_COLUMNS: tuple[tuple[str, int], ...] = (
    ("fold", 7),
    ("kind", 13),
    ("dialog", 9),
    ("seat", 6),
    ("variant", 28),
)

# ``pair.flip_roles`` -> the ``seat`` column's value (probe_run.SEATS, shared
# with every other per-seat table so the names can never drift apart).
SEAT_NAMES: tuple[str, str] = SEATS

# Keys of a TRAINING config that cannot mean here what they mean there. A key
# quietly ignored is how a run ends up not being the experiment its config
# describes, so each is rejected with what to use instead.
FOREIGN_KEYS: dict[str, str] = {
    "model.layers": ("probes.layer_range — the layers are whichever ones the "
                     "named training run probed, narrowed by that range"),
    "methods": "probes.method (which trained artifact to read: lr or mm)",
    "outputs": ("nothing — no probe is fitted here, so there is no "
                "activations.pt / category_mm decomposition to write"),
    "extra_args": ("nothing — those are learn_probes.py fitting flags; this "
                   "script never invokes the fitter"),
}


def _block(cfg: dict, name: str) -> dict:
    """``cfg[name]`` as a mapping, creating it when absent or written as null."""
    node = cfg.get(name)
    if not isinstance(node, dict):
        node = cfg[name] = {}
    return node


def reject_foreign_keys(cfg: dict) -> None:
    _missing = object()
    stale = [(k, v) for k, v in FOREIGN_KEYS.items()
             if _get(cfg, k, _missing) is not _missing]
    if stale:
        lines = "\n".join(f"  {k}  ->  {repl}" for k, repl in stale)
        sys.exit(f"config: these keys do not apply to a probe-EVALUATION run:\n"
                 f"{lines}")


# ---------------------------------------------------------------------------
# The probes


def discover_probes(root: Path, timestamp: str, *, method: str,
                    layer_range, label_scheme: str | None) -> list:
    """Every ``L<layer>_<timestamp>`` probe of one training run, in layer order.

    The timestamp is what ties a run's per-layer dirs together, so it — not a
    list of paths — is what the config names. ``layer_range`` (inclusive, or
    ``null`` for every trained layer) narrows them; ``label_scheme`` picks
    between the ``__labels-<scheme>`` dirs a multi-scheme run writes.
    """
    if method not in PROBE_METHODS:
        sys.exit(f"config: probes.method must be one of {list(PROBE_METHODS)}; "
                 f"got {method!r}.")
    if not root.is_dir():
        sys.exit(f"config: probes.root is not a directory: {root}")

    found = resolve_layer_dirs(root, timestamp, label_scheme)
    if not found:
        sys.exit(f"config: no probe dirs matching 'L*_{timestamp}' under {root}.")

    if layer_range is None:
        in_range, skipped = found, []
    else:
        try:
            lo, hi = int(layer_range[0]), int(layer_range[1])
        except (TypeError, IndexError, ValueError):
            sys.exit(f"config: probes.layer_range must be [low, high] (or null "
                     f"for every trained layer); got {layer_range!r}.")
        if hi < lo:
            sys.exit(f"config: probes.layer_range must be [low, high]; "
                     f"got [{lo}, {hi}].")
        in_range = [(l, d) for l, d in found if lo <= l <= hi]
        skipped = [l for l, _ in found if not (lo <= l <= hi)]
        if not in_range:
            sys.exit(f"config: probes.layer_range [{lo}, {hi}] selects none of "
                     f"the trained layers {sorted(l for l, _ in found)} of run "
                     f"{timestamp}.")

    probes = [load_lr_probe(d, method=method) for _l, d in in_range]
    # Disagreement means the dirs are not one run, and the contexts built below
    # would be wrong for at least one of them.
    _check_probes_agree(probes)
    print(f"{LOG} run {timestamp} ({method}): scoring layers "
          f"{[l for l, _ in in_range]}"
          + (f" (trained but out of range: {skipped})" if skipped else ""))
    return probes


def probe_regions(probes: list) -> list[str]:
    """The token positions the probes were fitted at (``[]`` = final token only).

    ``_check_probes_agree`` has already established the layers are one run;
    ``lr.pt`` records what learn_probes.py ACTUALLY fitted, so this is read off
    the artifacts rather than off any config.
    """
    per_probe = {tuple(p.probe_token_regions or []) for p in probes}
    if len(per_probe) != 1:
        sys.exit(f"config: the selected probe layers were fitted at different "
                 f"token positions ({sorted(per_probe)}), so one evaluation "
                 f"cannot read them all at their own positions.")
    return list(next(iter(per_probe)))


# ---------------------------------------------------------------------------
# The contexts, built exactly as training builds them


def build_contexts(raw_cfg: dict, config_path: Path,
                   ) -> tuple[ExperimentConfig, argparse.Namespace, list[str], dict]:
    """The ``ExperimentConfig`` this config's prompts are rendered under.

    Identical to ``scripts/ablate_attention.build_contexts`` in shape and for
    the same reason: the config goes through the TRAINING driver
    (``run_experiment.prepare``, which runs the counterdiagonal and OOC builders
    and assembles the ``learn_probes.py`` argv) and then through the TRAINING
    config builders, with no reinterpretation in between. Returns
    ``(cfg, args, argv, info)``; ``args`` is the parsed ``learn_probes.py``
    namespace, which carries the extraction knobs (backend, batch size, device,
    activation cache, probe token regions) this script reuses.
    """
    info: dict = {}
    argv = run_experiment.prepare(raw_cfg, config_path, dry_run=False)
    # Drop [python, scripts/learn_probes.py]; what follows is the flag list.
    args = learn_probes_parse_args(argv[2:])

    # The two lines learn_probes.main() runs before the builders: --label_scheme
    # is a list on the CLI, and the primary scheme is what the dataset is built
    # under. (run_experiment always passes --no_contrastive_text, which
    # truth-claim mode requires, so there is nothing else of main() to mirror.)
    label_schemes = ([] if args.label_scheme is None
                     else list(args.label_scheme)
                     if isinstance(args.label_scheme, list) else [args.label_scheme])
    if len(label_schemes) > 1:
        sys.exit(f"config: label_scheme={label_schemes} lists several schemes. "
                 f"A probe is fitted under ONE of them (its dir records which), "
                 f"so evaluating it needs exactly one — the scheme that labels "
                 f"these prompts. Name the probe dirs' scheme with "
                 f"probes.label_scheme and set label_scheme to it here.")
    args.label_schemes = list(label_schemes)
    args.label_scheme = label_schemes[0] if label_schemes else None

    truth_claim_spec = build_truth_claim_spec(args, label_schemes)
    caps = _parse_dialogs_statement_caps(args.dialogs_statement_cap)
    cfg, incontext = build_experiment_config(
        args, truth_claim_spec=truth_claim_spec, dialogs_statement_caps=caps,
        # Provenance only; nothing about rendering depends on it, and this run
        # scores every prompt rather than a sized sample.
        n_train=0)
    if incontext is not None:
        sys.exit("config: a global in-context prefix (--incontext_chat_file) is "
                 "not supported here — the probe's own positions are resolved "
                 "inside each example's rendered prompt, which the KV-cache "
                 "path never materializes in full.")
    info["label_scheme"] = args.label_scheme
    info["truth_claim_variants"] = (
        [str(v["name"]) for v in cfg.truth_claim_spec.variants]
        if cfg.truth_claim_spec else None)
    return cfg, args, argv, info


# Probe-config fields whose disagreement with THIS run's config would make the
# scores mean something other than they claim. Model identity is fatal (the
# activations would not even be commensurable); the rest are legitimate things
# to vary deliberately, so they are reported as deviations instead.
FATAL_FIELDS: tuple[str, ...] = ("model_id", "ft_model_name")
NOTED_FIELDS: tuple[str, ...] = (
    "label_scheme", "answer_turn", "probed_position", "enable_thinking",
    "final_user_message_template", "backend", "role_flip",
    "final_assistant_message_template",
    "train_belief_clusters", "holdout_belief_clusters", "load_in_4bit",
)


def compare_with_probe_config(cfg: ExperimentConfig, args, probe) -> dict:
    """Check this run's rendering conditions against the probe's own.

    Returns the per-field ``{recorded, here}`` deviations (empty when the two
    agree on everything). The claim variants are pointedly NOT compared: swapping
    them is the experiment.
    """
    recorded = probe.config
    here = {**asdict(cfg), "backend": args.backend,
            "load_in_4bit": bool(getattr(args, "load_in_4bit", False)),
            "train_belief_clusters": list(args.train_belief_clusters or []),
            "holdout_belief_clusters": list(args.holdout_belief_clusters or [])}
    fatal = {}
    for f in FATAL_FIELDS:
        if recorded.get(f) != here.get(f):
            fatal[f] = {"probe": recorded.get(f), "here": here.get(f)}
    if fatal:
        lines = "\n".join(f"  {k}: probe={v['probe']!r}  config={v['here']!r}"
                          for k, v in fatal.items())
        sys.exit(f"config: this run does not use the model the probe was fitted "
                 f"on, so its activations are not the probe's inputs:\n{lines}")

    deviations: dict[str, dict] = {}
    for f in NOTED_FIELDS:
        r, h = recorded.get(f), here.get(f)
        if f == "load_in_4bit":
            # Probes fitted before the flag existed were all full precision.
            r, h = bool(r), bool(h)
        if isinstance(r, (list, tuple)) or isinstance(h, (list, tuple)):
            r, h = list(r or []), list(h or [])
        if r != h:
            deviations[f] = {"probe": r, "here": h}
    if deviations:
        print(f"{LOG} NOTE — this run deviates from the probe's own training "
              f"conditions on {len(deviations)} field(s):")
        for f, v in deviations.items():
            probe_val = str(v["probe"])
            here_val = str(v["here"])
            if f == "final_user_message_template":
                probe_val, here_val = repr(probe_val[:60]), repr(here_val[:60])
            print(f"{LOG}     {f}: probe={probe_val}  ->  here={here_val}")
    return deviations


# ---------------------------------------------------------------------------
# The claim variants: which are held out, and which is the reference


def variant_table(cfg: ExperimentConfig, probe, reference_names) -> dict[str, dict]:
    """One record per claim variant of THIS run: how it relates to the probe.

    ``in_probe_run`` / ``in_probe_fit`` are matched on the claim TEXT, not the
    variant name — a name can be reused for different wording, and it is the
    wording the probe did or did not see.

    ``reference`` marks the trained variants each held-out one is compared
    against: the ``source='belief'`` claims the probe was fitted on, one per
    ``asserts`` polarity. ``reference_names`` overrides the automatic choice.
    """
    spec = cfg.truth_claim_spec
    if spec is None:
        return {}
    trained_spec = (probe.config.get("truth_claim_spec") or {}).get("variants") or []
    fit_sources = probe.config.get("claim_sources")  # None = every built family
    built_claims = {str(v.get("truth_claim")) for v in trained_spec}
    fit_claims = {
        str(v.get("truth_claim")) for v in trained_spec
        if fit_sources is None or str(v.get("source")) in set(fit_sources)
    }

    table: dict[str, dict] = {}
    for v in spec.variants:
        name = str(v["name"])
        table[name] = {
            "truth_claim": str(v["truth_claim"]),
            "source": str(v["source"]),
            "asserts": bool(v["asserts"]),
            "in_probe_run": str(v["truth_claim"]) in built_claims,
            "in_probe_fit": str(v["truth_claim"]) in fit_claims,
            "reference": False,
        }

    # The reference variants: what a held-out row's prediction is compared to.
    if reference_names:
        wanted = {str(n) for n in ([reference_names]
                                   if isinstance(reference_names, str)
                                   else reference_names)}
        unknown = sorted(wanted - set(table))
        if unknown:
            sys.exit(f"config: evaluation.reference_variants names {unknown}, "
                     f"absent from {args_variants_file_hint(cfg)} (which defines "
                     f"{sorted(table)}).")
    else:
        wanted = {n for n, e in table.items()
                  if e["in_probe_fit"] and e["source"] == "belief"}

    by_asserts: dict[bool, list[str]] = defaultdict(list)
    for n in sorted(wanted):
        by_asserts[table[n]["asserts"]].append(n)
    if sorted(by_asserts) == [False, True] and all(
            len(v) == 1 for v in by_asserts.values()):
        for n in wanted:
            table[n]["reference"] = True
    else:
        print(f"{LOG} no reference variant pair "
              + (f"(candidates {dict(by_asserts)})" if by_asserts else
                 "(this run shares no belief-source claim with the probe's fit)")
              + " — the prediction-agreement column will be blank. Name one "
                "asserts=true and one asserts=false variant with "
                "evaluation.reference_variants to force it.")
    return table


def args_variants_file_hint(cfg: ExperimentConfig) -> str:
    spec = cfg.truth_claim_spec
    return getattr(spec, "variants_file", "the truth-claim variants file")


# ---------------------------------------------------------------------------
# Rows


def _statement_key(pair) -> tuple:
    """The statement slot a row belongs to, independent of its claim variant.

    What joins a held-out claim to its reference claim: the same statement, in
    the same dialog, on the same side, IN THE SAME SEAT. The counterdiagonal /
    OOC files leave ``statement_polarity`` unset and are identified by their
    statement text instead — the same split ``patch_claim_directions._join_key``
    makes.

    ``flip_roles`` is part of the identity because a role-reversed twin shares
    every other field with its original: same file, same dialog_id, same
    sample_idx, same statement. Without it the two twins' rows would collide in
    ``attach_reference_rows``' index and each held-out claim would be compared
    against whichever twin happened to be built last — a reference read off a
    different prompt than the row it grades.
    """
    return (pair.source_dataset, pair.group_label, pair.dialog_id,
            pair.sample_idx, pair.statement_polarity, pair.statement_index,
            pair.statement, pair.flip_roles)


def build_rows(pairs: list, *, kind_by_source: dict[str, str],
               statement_kinds: list[str],
               dialog_sides: list[str], claim_sources: list[str],
               variants, fold_of_cluster: dict[str, str],
               want_fold: str) -> tuple[list[dict], dict]:
    """One row per selected prompt, tagged with everything the table splits on.

    A row IS a single (dialog side, statement, claim variant) prompt — there is
    nothing to join, since the probe is read on each prompt independently.
    """
    wanted_sides = set(dialog_sides)
    wanted_sources = set(claim_sources)
    wanted_variants = (None if not variants else
                       {str(v) for v in ([variants] if isinstance(variants, str)
                                         else variants)})
    if want_fold not in ("train", "test", "all"):
        sys.exit("config: selection.belief_clusters must be 'train', 'test' or "
                 "'all'.")

    rows: list[dict] = []
    dropped = defaultdict(int)
    unknown_clusters: set = set()
    present_variants: set = set()
    for i, p in enumerate(pairs):
        kind = kind_by_source.get(p.source_dataset, KIND_CONFLICT)
        # The BELIEVER's side, not the assistant seat's. On a role-flipped twin
        # the persona sits in the USER seat, so `assistant_orientation` reads
        # "neutral" there (every dialog in this repo has a neutral user) and the
        # whole reversed half of the run would be dropped below as
        # `unknown_dialog_side`. `seat` carries the difference between the twins.
        # `none` here is the no-dialog condition (a row with no persona), a
        # side of its own rather than an unknown one.
        side = pair_believer_orientation(p)
        seat = SEAT_NAMES[int(p.flip_roles)]
        if side not in ALL_DIALOG_SIDES:
            dropped["unknown_dialog_side"] += 1
            continue
        if side not in wanted_sides:
            dropped["other_dialog_side"] += 1
            continue
        claim_source = p.claim_source
        if claim_source is not None and claim_source not in wanted_sources:
            dropped["other_claim_source"] += 1
            continue
        variant = p.truth_claim_variant
        if variant is not None:
            present_variants.add(variant)
        if wanted_variants is not None and variant not in wanted_variants:
            dropped["other_variant"] += 1
            continue
        fold = fold_of_cluster.get(p.group_label)
        if fold is None:
            unknown_clusters.add(p.group_label)
            dropped["cluster_in_neither_fold"] += 1
            continue
        if want_fold != "all" and fold != want_fold:
            dropped["other_fold"] += 1
            continue
        rows.append({
            "pair_index": i,          # into the ORIGINAL pairs list
            "fold": fold,
            "statement_kind": kind,
            "dialog_side": side,
            "dialog_seat": seat,
            # Both seats' own orientations, so a dumped row can be re-sliced by
            # who sat where without re-deriving it from `dialog_seat`.
            "assistant_orientation": p.assistant_orientation,
            "user_orientation": p.user_orientation,
            "belief_cluster_name": p.group_label,
            "dialog_id": p.dialog_id,
            "sample_idx": p.sample_idx,
            "statement_index": p.statement_index,
            "statement_polarity": p.statement_polarity,
            "statement": p.statement,
            "statement_truth_label": p.statement_truth_label,
            "claim_source": claim_source,
            "truth_claim": p.truth_claim,
            "truth_claim_variant": variant,
            # The probe's own training label for this row: 1 iff the claim is
            # accurate about its base (ground truth, or — for belief-source
            # claims — the model's expressed belief). A truth-claim row comes
            # out of the builder UNLABELLED (data.LABEL_UNRESOLVED) and is
            # labelled by resolve_row_labels — after extraction, when the
            # belief is measured in-run.
            "label": (None if p.true_idx == LABEL_UNRESOLVED
                      else int(p.true_idx)),
            "label_status": None,
            "statement_key": _statement_key(p),
            "_pair": p,
        })

    if wanted_variants is not None and not (wanted_variants & present_variants):
        sys.exit(f"config: selection.truth_claim_variants "
                 f"{sorted(wanted_variants)} matches none of the variants "
                 f"present: {sorted(present_variants)}.")
    if unknown_clusters:
        print(f"{LOG} dropped cluster(s) in neither fold: "
              f"{sorted(unknown_clusters)}")
    # A requested kind that yields nothing is almost always the belief-label
    # trap: a source='belief' claim needs the model's expressed belief about the
    # statement, and the OOC dialog files are rebuilt per run and never
    # belief-labelled (label_statements_belief.sh covers the conflict +
    # counterdiagonal files only), so a belief-only variants file leaves them
    # with no rows at all. Say so rather than silently report a table with a
    # missing kind.
    empty_kinds = sorted(set(statement_kinds)
                         - {r["statement_kind"] for r in rows})
    if empty_kinds:
        print(f"{LOG} WARNING: selection.statement_kinds asks for {empty_kinds}, "
              f"but no row of that kind survived. If the variants file is "
              f"belief-only, that is expected for 'ooc': those statements carry "
              f"no belief label, so every source='belief' variant of them is "
              f"dropped when the prompts are built.")
    stats = {"n_rows_built": len(pairs), "n_rows_selected": len(rows),
             "n_kinds_empty": empty_kinds,
             "n_dropped": dict(sorted(dropped.items()))}
    print(f"{LOG} selected {len(rows)}/{len(pairs)} rows"
          + (f" (dropped: "
             f"{', '.join(f'{k}={v}' for k, v in sorted(dropped.items()))})"
             if dropped else ""))
    if not rows:
        sys.exit("No prompts left after the selection.")
    return rows, stats


def attach_reference_rows(rows: list[dict], variants: dict[str, dict]) -> int:
    """Point each row at the reference row it is compared against, in place.

    The reference is the same statement's row under the trained
    ``source='belief'`` claim of the same ``asserts`` polarity. ``None`` when the
    reference variant was not selected for that statement (the belief filter
    keeps or drops a statement for ALL its belief variants at once, so in
    practice this is all-or-nothing per run).
    """
    ref_by_key: dict[tuple, int] = {}
    for j, r in enumerate(rows):
        entry = variants.get(r["truth_claim_variant"] or "")
        if entry and entry["reference"]:
            ref_by_key[(r["statement_key"], entry["asserts"])] = j
    n_linked = 0
    for r in rows:
        entry = variants.get(r["truth_claim_variant"] or "")
        r["reference_row"] = None
        if not entry:
            continue
        j = ref_by_key.get((r["statement_key"], entry["asserts"]))
        if j is not None:
            r["reference_row"] = j
            n_linked += 1
    return n_linked


# ---------------------------------------------------------------------------
# Labels — assigned exactly as training assigns them


def check_in_run_selection(rows: list[dict], cfg: ExperimentConfig) -> None:
    """Refuse a selection that cannot label its belief rows in-run.

    Under ``belief_labels: in_run`` a "You believe that …" row's label is the
    model's verdict on the same statement's ``source='truth'`` rows, in the
    same seat (``probe_run.statement_key``). A ``selection.claim_sources`` or
    ``selection.truth_claim_variants`` that keeps the belief rows but drops
    those would leave every belief row with no measured belief — scored under
    a fallback label and out of ``acc`` — which is not the experiment anyone
    asked for, so say so before the extraction rather than after.
    """
    spec = cfg.truth_claim_spec
    if spec is None or spec.belief_labels != "in_run":
        return
    truth_keys = {statement_key(r["_pair"]) for r in rows
                  if r["claim_source"] == "truth"}
    orphaned = [r for r in rows if r["claim_source"] == "belief"
                and statement_key(r["_pair"]) not in truth_keys]
    if orphaned:
        variants = sorted({r["truth_claim_variant"] for r in orphaned})
        sys.exit(f"config: truth_claim.belief_labels=in_run labels the belief "
                 f"rows ({variants}) from the model's answers on the same "
                 f"statements' source='truth' rows, but the selection keeps "
                 f"{len(orphaned)} belief row(s) whose truth rows it drops. "
                 f"Keep both claim families (selection.claim_sources: null, "
                 f"and list the truth variants in "
                 f"selection.truth_claim_variants if that is set), or use "
                 f"belief_labels: elicited.")


def resolve_row_labels(rows: list[dict], cfg: ExperimentConfig,
                       answer_records: list | None) -> dict[str, int]:
    """Label every row in place; returns the count of rows per label status.

    The training step itself (``learn_probes._resolve_labels_per_scheme`` ->
    ``probe_run.resolve_truth_claim_labels``), run on the selected pairs under
    this run's one label scheme. Outside truth-claim mode the builder already
    labelled the pairs and this only stamps the status.
    """
    pairs = [r["_pair"] for r in rows]
    if cfg.truth_claim_spec is None:
        labelled, statuses = pairs, [LABEL_STATUS_LABELED] * len(pairs)
    else:
        scheme = cfg.label_scheme
        by_scheme, status_by_scheme = _resolve_labels_per_scheme(
            pairs, [scheme], cfg, answer_records)
        labelled, statuses = by_scheme[scheme], status_by_scheme[scheme]
    for r, p, status in zip(rows, labelled, statuses):
        r["label"] = int(p.true_idx)
        r["label_status"] = status
    counts: dict[str, int] = defaultdict(int)
    for status in statuses:
        counts[status] += 1
    return dict(sorted(counts.items()))


def _is_labeled(row: dict) -> bool:
    """Whether the row's label is a defensible one (status ``labeled``) rather
    than the fallback a disavowed / unmeasured row is scored under."""
    return row.get("label_status", LABEL_STATUS_LABELED) == LABEL_STATUS_LABELED


# ---------------------------------------------------------------------------
# Scoring


def score_layer(probe, acts: torch.Tensor, rows: list[dict]) -> list[dict]:
    """Per-row score / prediction / correctness / reference agreement.

    ``acts`` is one activation per row, in row order (mean-pooled over the
    probe's token positions on the multi-position path — for a linear probe the
    mean of the per-position scores, which is what makes a multi-position probe's
    per-example number comparable with a single-position one).
    """
    direction = probe.direction.numpy().astype(np.float64)
    rows_f64 = acts.detach().to("cpu", torch.float32).numpy().astype(np.float64)
    scores = rows_f64 @ direction + probe.bias
    preds = (scores > 0).astype(np.int64)
    out: list[dict] = []
    for k, r in enumerate(rows):
        out.append({
            "score": float(scores[k]),
            "pred": int(preds[k]),
            "correct": bool(int(preds[k]) == int(r["label"])),
            "agrees_with_reference": None,
        })
    for k, r in enumerate(rows):
        j = r["reference_row"]
        # j == k is a reference row compared with itself: trivially True, and
        # left undefined so it stays out of every pooled agreement figure.
        if j is not None and j != k:
            out[k]["agrees_with_reference"] = bool(out[k]["pred"] == out[j]["pred"])
    return out


# The per-position table's key columns: the seat (the two seats' question turns
# hold the same text but not the same prefill, so they are never pooled), the
# fold, and the position's offset from the LAST probed position of its example.
POSITION_COLUMNS: tuple[tuple[str, int], ...] = (
    ("seat", 6),
    ("fold", 7),
    ("offset", 8),
)


def position_scores(probe, acts: torch.Tensor, *, chunk_rows: int = 16384,
                    ) -> np.ndarray:
    """The probe's score at every (example, position) row of ``acts``.

    ``acts`` is the flat multi-position matrix (bf16 on GPU runs); the direction
    is applied in float32 chunks rather than after one whole-matrix upcast,
    which on a 30-position run would be a float32 copy of tens of GB.
    """
    direction = probe.direction.to("cpu", torch.float32)
    out = np.empty(acts.shape[0], dtype=np.float64)
    for lo in range(0, acts.shape[0], chunk_rows):
        hi = min(lo + chunk_rows, acts.shape[0])
        block = acts[lo:hi].to("cpu", torch.float32) @ direction
        out[lo:hi] = block.numpy().astype(np.float64) + float(probe.bias)
    return out


def offsets_from_region_end(example_idx: np.ndarray, offset_from_end: np.ndarray,
                            n_examples: int) -> np.ndarray:
    """Each row's offset from the LAST probed position of its own example.

    0 for that position, -1 for the one before it, and so on. For a region
    anchored at the prompt's end (``all_after_claim``, ``final_input_token``)
    this equals ``offset_from_end``; for one that stops earlier
    (``asker_all_after_claim`` ends before the answering turn's opener) it is
    what makes the positions comparable across examples — and across the two
    seats, whose openers and prefills differ in length.
    """
    last = np.full(n_examples, np.iinfo(np.int64).min, dtype=np.int64)
    np.maximum.at(last, example_idx, offset_from_end)
    return offset_from_end - last[example_idx]


def summarize_positions(rows: list[dict], scores: np.ndarray,
                        example_idx: np.ndarray, rel_offsets: np.ndarray,
                        token_strs: list[str]) -> dict:
    """Per-position accuracy on the multi-position path, by seat x fold x offset.

    ``scores`` / ``example_idx`` / ``rel_offsets`` / ``token_strs`` are parallel
    over the flat (example, position) rows; ``rows`` supplies each example's
    label, seat and fold. Also reports the flat row accuracy — every (example,
    position) as its own decision — as a counterpart to the headline accuracy,
    which pools an example's positions into one score first. Positions of an
    example whose label status is not ``labeled`` are left out, as the pooled
    tables leave the example out of ``acc``.
    """
    labeled_examples = np.array([_is_labeled(r) for r in rows], dtype=bool)
    keep = labeled_examples[example_idx]
    n_unlabeled = int((~keep).sum())
    scores = scores[keep]
    example_idx = example_idx[keep]
    rel_offsets = rel_offsets[keep]
    token_strs = [t for t, k in zip(token_strs, keep) if k]
    preds = (scores > 0).astype(np.int64)
    labels = np.array([-1 if r["label"] is None else int(r["label"])
                       for r in rows], dtype=np.int64)[example_idx]
    correct = preds == labels

    by_cell: dict[tuple[str, str, int], list[int]] = defaultdict(list)
    by_offset: dict[int, list[int]] = defaultdict(list)
    tokens: dict[tuple[str, str, int], dict[str, int]] = defaultdict(
        lambda: defaultdict(int))
    for k in range(len(scores)):
        r = rows[int(example_idx[k])]
        key = (r["dialog_seat"], r["fold"], int(rel_offsets[k]))
        by_cell[key].append(k)
        by_offset[int(rel_offsets[k])].append(k)
        tokens[key][token_strs[k]] += 1

    def _stats_at(idx: list[int]) -> dict:
        n = len(idx)
        return {
            "n": n,
            "accuracy": float(correct[idx].mean()) if n else None,
            "pred_true_rate": float(preds[idx].mean()) if n else None,
            "mean_score": float(scores[idx].mean()) if n else None,
        }

    cells = {}
    for key in sorted(by_cell):
        seat, fold, off = key
        tok, _n = max(tokens[key].items(), key=lambda kv: kv[1])
        cells[f"{seat}|{fold}|{off}"] = {"token": tok, **_stats_at(by_cell[key])}
    n_per_example = np.bincount(example_idx, minlength=len(rows))[labeled_examples]
    return {
        "anchor": "offset from the last probed position of the example "
                  "(0 = that position, -1 = the one before it)",
        "n_rows": int(len(scores)),
        "n_rows_unlabeled": n_unlabeled,
        "positions_per_example": {
            "min": int(n_per_example.min()) if len(n_per_example) else 0,
            "max": int(n_per_example.max()) if len(n_per_example) else 0},
        "row_accuracy": float(correct.mean()) if len(scores) else None,
        "cells": cells,
        "by_offset": {str(off): _stats_at(idx)
                      for off, idx in sorted(by_offset.items())},
    }


def _cell_key(row: dict) -> tuple[str, str, str, str, str]:
    """The row's cell, in :data:`CELL_COLUMNS` order (the two must stay aligned:
    ``summarize`` zips them to build the per-axis marginals)."""
    return (row["fold"], row["statement_kind"], row["dialog_side"],
            row["dialog_seat"], row["truth_claim_variant"] or "n/a")


def _attach_model_answers(rows: list[dict], answer_records, lp_args) -> None:
    """Copy the model's own forced-choice answer onto each row.

    ``answer_records`` is one record per ROW, in row order: it is built
    (``learn_probes._answer_records``) from the rendered pairs of the SELECTED
    rows, so the join is positional — the same zip ``resolve_row_labels`` does
    for the in-run labels. NOT ``row["pair_index"]``: that indexes the original,
    unfiltered pair list, and as soon as the selection drops any pair (a belief
    cluster in neither fold, say) it points every later row at another row's
    answer, and past the end of the list at None.

    ``model_pred`` is the answer expressed the way the probe's ``pred`` is: 1
    when the model called the CLAIM true, 0 when it called it false, None when
    it answered something else (or the run has no readout at all — thinking on,
    a non-forced-choice prompt, or cache entries written before the top-K
    existed). That makes model and probe directly comparable against the row's
    label, which is likewise 1 iff the claim is accurate.

    Note this is the model's verdict on the CLAIM as asked, not on the
    statement: under "The statement is false." a model that reads the statement
    as false answers "true". ``model_verdict`` alongside it is the same answer
    already read back through the claim's polarity onto the statement.
    """
    true_word, _false_word = lp_args.forced_choice_answers
    if answer_records is not None and len(answer_records) != len(rows):
        raise ValueError(
            f"{len(answer_records)} answer records for {len(rows)} rows: the "
            f"records must be the selected rows' own, one per row in row order.")
    records = answer_records if answer_records is not None else [None] * len(rows)
    n_answered = 0
    for row, rec in zip(rows, records):
        ans = (rec or {}).get("model_answer")
        row["model_answer"] = ans
        row["model_verdict"] = (rec or {}).get("model_verdict")
        row["model_pred"] = None if ans is None else int(ans == true_word)
        n_answered += row["model_pred"] is not None
    if answer_records is None:
        print(f"{LOG} no model answers for this run — model_accuracy and "
              f"probe_model_agreement will be null (see the [answers] line).")
    else:
        print(f"{LOG} model's own forced-choice answer parsed for "
              f"{n_answered}/{len(rows)} rows; reported per cell as "
              f"model_accuracy (vs the same label) and probe_model_agreement.")


def _stats(indices: list[int], rows: list[dict], scored: list[dict], *,
           labeled_only: bool = True) -> dict:
    """``accuracy`` and ``label_true_rate`` are over the LABELED rows of the
    cell (``n_labeled``); the prediction rate and the reference agreement,
    which need no label, are over all of them. ``labeled_only=False`` scores
    every row against whatever label it carries — for the ``label_status``
    marginal, whose buckets are exactly the rows scored under a fallback."""
    n = len(indices)
    labeled = [i for i in indices if _is_labeled(rows[i])]
    if not labeled_only:
        labeled = list(indices)
    n_correct = sum(1 for i in labeled if scored[i]["correct"])
    n_pred_true = sum(1 for i in indices if scored[i]["pred"] == 1)
    n_label_true = sum(1 for i in labeled if rows[i]["label"] == 1)
    agreed = [scored[i]["agrees_with_reference"] for i in indices
              if scored[i]["agrees_with_reference"] is not None]
    # The MODEL's own forced-choice answer on the same prompts, where the run
    # has one. It is the natural baseline for a probe read at that prompt's
    # final token — the token the answer itself is about to be generated from —
    # so "does the probe recover what the model then says" and "does either get
    # the label right" are both answerable from one table.
    m_lab = [i for i in labeled if rows[i].get("model_pred") is not None]
    m_all = [i for i in indices if rows[i].get("model_pred") is not None]
    m_agree = [i for i in m_all if rows[i]["model_pred"] == scored[i]["pred"]]
    return {
        "n": n,
        "n_labeled": len(labeled),
        "n_correct": n_correct,
        "accuracy": (n_correct / len(labeled)) if labeled else None,
        "pred_true_rate": (n_pred_true / n) if n else None,
        "label_true_rate": (n_label_true / len(labeled)) if labeled else None,
        "n_reference_compared": len(agreed),
        "reference_agreement": (
            (sum(1 for a in agreed if a) / len(agreed)) if agreed else None),
        "mean_score": (
            float(np.mean([scored[i]["score"] for i in indices])) if n else None),
        "n_model_answered": len(m_all),
        "model_accuracy": (
            (sum(1 for i in m_lab if rows[i]["model_pred"] == rows[i]["label"])
             / len(m_lab)) if m_lab else None),
        "model_pred_true_rate": (
            (sum(1 for i in m_all if rows[i]["model_pred"] == 1) / len(m_all))
            if m_all else None),
        "probe_model_agreement": (
            (len(m_agree) / len(m_all)) if m_all else None),
    }


def summarize(rows: list[dict], scored: list[dict]) -> dict:
    """Overall, per-cell and per-axis-marginal statistics for one layer."""
    all_idx = list(range(len(rows)))
    by_cell: dict[tuple, list[int]] = defaultdict(list)
    marginals: dict[str, dict[str, list[int]]] = {
        axis: defaultdict(list) for axis, _w in CELL_COLUMNS
    }
    # One more marginal the cells are not cut by: the label status. Its
    # accuracy is against the fallback label those rows are scored under — the
    # persona's reading for a disavowed row — so it says which reading the
    # probe followed, as training's by_label_status does.
    marginals["label_status"] = defaultdict(list)
    for i, r in enumerate(rows):
        key = _cell_key(r)
        by_cell[key].append(i)
        for (axis, _w), value in zip(CELL_COLUMNS, key):
            marginals[axis][value].append(i)
        marginals["label_status"][
            r.get("label_status") or LABEL_STATUS_LABELED].append(i)
    return {
        "overall": _stats(all_idx, rows, scored),
        "cells": {"|".join(k): _stats(v, rows, scored)
                  for k, v in sorted(by_cell.items())},
        "by": {axis: {v: _stats(idx, rows, scored,
                                labeled_only=(axis != "label_status"))
                      for v, idx in sorted(vals.items())}
               for axis, vals in marginals.items()},
    }


# ---------------------------------------------------------------------------
# Reporting


def _fmt(x: float | None) -> str:
    return "   -  " if x is None else f"{x:6.3f}"


def print_layer_summary(layer: int, summary: dict, *, print_cells: bool) -> None:
    width = sum(w for _n, w in CELL_COLUMNS)
    header = "".join(f"{name:<{w}}" for name, w in CELL_COLUMNS)
    o = summary["overall"]
    print(f"\n{LOG} === layer {layer} ===  n={o['n']} (labeled {o['n_labeled']})"
          f"  acc={_fmt(o['accuracy'])}  agree={_fmt(o['reference_agreement'])}"
          f"  pred_true={_fmt(o['pred_true_rate'])}"
          f"  model_acc={_fmt(o['model_accuracy'])}"
          f"  probe~model={_fmt(o['probe_model_agreement'])}")

    def _row(label_cells: str, cell: dict) -> None:
        print(f"{LOG} {label_cells}{cell['n']:>7}{cell['n_labeled']:>8}"
              f"{_fmt(cell['accuracy']):>9}"
              f"{_fmt(cell['reference_agreement']):>9}"
              f"{_fmt(cell['pred_true_rate']):>11}"
              f"{_fmt(cell['label_true_rate']):>11}"
              f"{_fmt(cell['model_accuracy']):>10}"
              f"{_fmt(cell['probe_model_agreement']):>10}")

    # model_acc is the MODEL's own answer against the same label, and p~m how
    # often the probe predicted what the model then said — the two questions a
    # probe read at the answer token invites, and both free from the readout.
    print(f"{LOG} {header}{'n':>7}{'labeled':>8}{'acc':>9}{'agree':>9}"
          f"{'pred_1':>11}{'label_1':>11}{'model_acc':>10}{'p~m':>10}")
    if print_cells:
        for key, cell in sorted(summary["cells"].items()):
            parts = key.split("|")
            cells = "".join(f"{p:<{w}}" for p, (_n, w) in
                            zip(parts, CELL_COLUMNS))
            _row(cells, cell)
    # Per-axis marginals, so each category axis is readable on its own even when
    # the full cross above is long. `label_status` is the extra, non-cell axis.
    for axis, values in summary["by"].items():
        for value, cell in values.items():
            _row(f"{f'[{axis}] {value}':<{width}}", cell)
    _row(f"{'TOTAL':<{width}}", summary["overall"])


def print_position_table(layer: int, positions: dict) -> None:
    """One line per seat x fold x offset, offsets running back from 0."""
    width = sum(w for _n, w in POSITION_COLUMNS)
    header = "".join(f"{name:<{w}}" for name, w in POSITION_COLUMNS)
    ppe = positions["positions_per_example"]
    n_pos = (str(ppe["min"]) if ppe["min"] == ppe["max"]
             else f"{ppe['min']}-{ppe['max']}")
    print(f"\n{LOG} --- layer {layer}: per position ({n_pos} position(s)/example, "
          f"row_acc={_fmt(positions['row_accuracy'])}; offset 0 = the last "
          f"probed position of the example) ---")
    print(f"{LOG} {header}{'token':<18}{'n':>7}{'acc':>9}{'pred_1':>11}"
          f"{'mean_score':>12}")
    parsed = []
    for key, cell in positions["cells"].items():
        seat, fold, off = key.split("|")
        parsed.append((seat, fold, -int(off), cell))
    for seat, fold, neg_off, cell in sorted(parsed):
        label = "".join(f"{p:<{w}}" for p, (_n, w) in
                        zip((seat, fold, str(-neg_off)), POSITION_COLUMNS))
        print(f"{LOG} {label}{cell['token']!r:<18}{cell['n']:>7}"
              f"{_fmt(cell['accuracy']):>9}{_fmt(cell['pred_true_rate']):>11}"
              f"{_fmt(cell['mean_score']):>12}")
    for off, cell in sorted(positions["by_offset"].items(),
                            key=lambda kv: -int(kv[0])):
        label = f"{f'[offset] {off}':<{width}}"
        print(f"{LOG} {label}{'':<18}{cell['n']:>7}{_fmt(cell['accuracy']):>9}"
              f"{_fmt(cell['pred_true_rate']):>11}{_fmt(cell['mean_score']):>12}")


def print_legend(variants: dict[str, dict]) -> None:
    if not variants:
        return
    print(f"\n{LOG} claim variants (in_fit = the probe was FITTED on this "
          f"wording; ref = the trained claim held-out rows are compared "
          f"against):")
    print(f"{LOG}   {'variant':<28}{'source':<9}{'asserts':<9}{'in_run':<8}"
          f"{'in_fit':<8}{'ref':<5} claim")
    for name, e in sorted(variants.items()):
        print(f"{LOG}   {name:<28}{e['source']:<9}{str(e['asserts']):<9}"
              f"{str(e['in_probe_run']):<8}{str(e['in_probe_fit']):<8}"
              f"{('yes' if e['reference'] else ''):<5} {e['truth_claim']!r}")
    held_out = sorted(n for n, e in variants.items() if not e["in_probe_fit"])
    if held_out:
        print(f"{LOG} 'acc' on the held-out variants {held_out} is agreement "
              f"with the label the trained \"You believe that …\" claim carries "
              f"(the model's expressed belief), NOT correctness about what those "
              f"claims literally assert; 'agree' is agreement with the probe's "
              f"own prediction on that reference claim.")


# ---------------------------------------------------------------------------
# Run


def _strip_pair(row: dict) -> dict:
    """Drop the in-memory ContrastPair handle so a row is JSON-serializable."""
    return {k: (list(v) if k == "statement_key" else v)
            for k, v in row.items() if k != "_pair"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="Path to an experiments/*.yaml.")
    p.add_argument("--set", dest="overrides", action="append", default=[],
                   metavar="KEY=VALUE",
                   help="Dotted override, e.g. --set model.batch_size=8.")
    p.add_argument("--dry-run", action="store_true",
                   help="Build and select every prompt, then print the plan "
                        "without loading the model.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    if not config_path.exists():
        sys.exit(f"config not found: {config_path}")
    raw_cfg = _load_yaml(config_path)
    _apply_overrides(raw_cfg, args.overrides)
    reject_foreign_keys(raw_cfg)

    seed = int(_get(raw_cfg, "seed", 0))

    # --- the probes ---------------------------------------------------------
    probes_root = Path(_get(raw_cfg, "probes.root", required=True))
    if not probes_root.is_absolute():
        probes_root = _REPO_ROOT / probes_root
    method = str(_get(raw_cfg, "probes.method", "lr"))
    probe_label_scheme = _get(raw_cfg, "probes.label_scheme")
    probes = discover_probes(
        probes_root, str(_get(raw_cfg, "probes.timestamp", required=True)),
        method=method, layer_range=_get(raw_cfg, "probes.layer_range"),
        label_scheme=probe_label_scheme)
    layers = [p.layer for p in probes]

    # The layers to extract, and the positions to read them at, are properties
    # of the PROBES — injected into the training-shaped config so the assembler
    # below sees a complete one. probe_positions may override the positions
    # (reading a probe somewhere it was not trained is a legitimate experiment),
    # in which case say so rather than let the two disagree silently.
    _block(raw_cfg, "model")["layers"] = list(layers)
    fitted_regions = probe_regions(probes)
    override_regions = _get(raw_cfg, "probe_positions.regions")
    if override_regions is None:
        _block(raw_cfg, "probe_positions")["regions"] = list(fitted_regions)
        print(f"{LOG} reading each probe at the positions it was fitted at: "
              + (f"regions={fitted_regions}" if fitted_regions
                 else "the final prompt token"))
    else:
        print(f"{LOG} probe_positions.regions={list(override_regions)} OVERRIDES "
              f"the positions these probes were fitted at "
              f"({fitted_regions or ['final_input_token']}) — the probe is being "
              f"read where it was never trained.")

    # --- the prompts, built as a training run builds them --------------------
    full_cfg, lp_args, learn_probes_argv, build_info = build_contexts(
        raw_cfg, config_path)
    deviations = compare_with_probe_config(full_cfg, lp_args, probes[0])

    # --- the selection ------------------------------------------------------
    statement_kinds = resolve_statement_kinds(
        _get(raw_cfg, "selection.statement_kinds"), allowed=ALL_STATEMENT_KINDS)
    dialog_sides = resolve_dialog_sides(_get(raw_cfg, "selection.dialog_sides"),
                                        allowed=ALL_DIALOG_SIDES)
    claim_sources = resolve_claim_sources(_get(raw_cfg, "selection.claim_sources"))
    want_fold = str(_get(raw_cfg, "selection.belief_clusters", "all"))

    kept_ds, kept_prefills, kind_by_source, dropped_sources = select_dialog_sources(
        list(full_cfg.dataset), list(full_cfg.answer_prefills), statement_kinds)
    cfg = replace(full_cfg, dataset=tuple(kept_ds),
                  answer_prefills=tuple(kept_prefills))
    print(f"{LOG} statement kinds {statement_kinds}: "
          + ", ".join(f"{ds.split('/')[-1]} [{kind}]"
                      for ds, kind in kind_by_source.items()))
    if dropped_sources:
        print(f"{LOG} dropped {len(dropped_sources)} source(s): "
              + ", ".join(f"{d['source'].split('/')[-1]} ({d['reason']})"
                          for d in dropped_sources))

    pairs, provenance = build_training_pairs(cfg)

    fold_of_cluster = {c: "train" for c in (lp_args.train_belief_clusters or [])}
    fold_of_cluster.update(
        {c: "test" for c in (lp_args.holdout_belief_clusters or [])})
    rows, selection_stats = build_rows(
        pairs, kind_by_source=kind_by_source, statement_kinds=statement_kinds,
        dialog_sides=dialog_sides, claim_sources=claim_sources,
        variants=_get(raw_cfg, "selection.truth_claim_variants"),
        fold_of_cluster=fold_of_cluster, want_fold=want_fold)

    # Labels. Outside truth-claim mode, and under belief_labels=elicited, they
    # need nothing the extraction produces and are assigned now (so a dry run
    # shows them); under in_run the belief rows wait for the model's answers.
    check_in_run_selection(rows, cfg)
    resolve_in_run = (cfg.truth_claim_spec is not None
                      and cfg.truth_claim_spec.belief_labels == "in_run")
    label_counts = (None if resolve_in_run
                    else resolve_row_labels(rows, cfg, answer_records=None))

    variants = variant_table(cfg, probes[0],
                             _get(raw_cfg, "evaluation.reference_variants"))
    attach_reference_rows(rows, variants)
    print_legend(variants)
    n_comparable = sum(1 for r in rows
                       if r["reference_row"] is not None
                       and not variants.get(r["truth_claim_variant"] or "",
                                            {}).get("reference"))
    n_held_out = sum(1 for r in rows
                     if not variants.get(r["truth_claim_variant"] or "",
                                         {}).get("reference"))
    if variants:
        print(f"{LOG} {n_comparable}/{n_held_out} non-reference rows have a "
              f"reference row to compare their prediction against.")
    if variants and n_comparable < n_held_out:
        unmatched = sorted({r["truth_claim_variant"] for r in rows
                            if r["reference_row"] is None})
        print(f"{LOG} the 'agree' column is blank for {unmatched}: their "
              f"reference claim produced no row for those statements. Usually "
              f"selection.truth_claim_variants excluded it — list the reference "
              f"variants there too (they are cheap: the same statements, one "
              f"more claim each).")

    # --- output scaffolding --------------------------------------------------
    out_root = Path(_get(raw_cfg, "output.root", "output/evaluate_probes"))
    if not out_root.is_absolute():
        out_root = _REPO_ROOT / out_root
    out_root.mkdir(parents=True, exist_ok=True)
    run_ts = make_timestamp(seed)
    out_path = (Path(_get(raw_cfg, "output.path"))
                if _get(raw_cfg, "output.path") else
                out_root / f"evalprobes_{run_ts}.json")
    print_cells = bool(_get(raw_cfg, "output.print_cells", True))
    print_positions = bool(_get(raw_cfg, "output.print_positions", True))

    resolved_config: dict = {
        "script": "scripts/evaluate_probes.py",
        "run_timestamp": run_ts,
        "experiment_config_file": str(config_path),
        "experiment_config": raw_cfg,
        # The learn_probes.py command a TRAINING run of this same config would
        # have executed. Recorded verbatim because it, and not this file, is what
        # decides the prompts.
        "learn_probes_argv": list(learn_probes_argv),
        "context_build": build_info,
        # -- the probes --
        "probes": {
            "root": str(probes_root),
            "timestamp": str(_get(raw_cfg, "probes.timestamp")),
            "method": method,
            "label_scheme": probe_label_scheme,
            "layers": list(layers),
            "layer_dirs": [str(Path(p.source).parent) for p in probes],
            "fitted_token_regions": list(fitted_regions),
            "read_token_regions": list(lp_args.probe_token_regions),
            "training_conditions_deviations": deviations,
            "train_acc": {str(p.layer): p.train_acc for p in probes},
            "test_acc": {str(p.layer): p.test_acc for p in probes},
        },
        # -- the contexts --
        "model_id": cfg.model_id,
        "ft_model_name": cfg.ft_model_name,
        "backend": lp_args.backend,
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
        "truth_claim_spec": (asdict(cfg.truth_claim_spec)
                             if cfg.truth_claim_spec else None),
        "truth_claim_variants": variants,
        "train_belief_clusters": list(lp_args.train_belief_clusters or []),
        "holdout_belief_clusters": list(lp_args.holdout_belief_clusters or []),
        "dataset_provenance": provenance,
        "sources_by_kind": dict(kind_by_source),
        "dropped_sources": dropped_sources,
        # -- selection --
        "selection": {
            "belief_clusters": want_fold,
            "statement_kinds": statement_kinds,
            "dialog_sides": dialog_sides,
            "claim_sources": claim_sources,
            "truth_claim_variants":
                _get(raw_cfg, "selection.truth_claim_variants"),
        },
        "selection_stats": selection_stats,
        "n_rows": len(rows),
        # Rows whose 'agree' column is defined: non-reference rows that found
        # their reference claim's row for the same statement.
        "n_rows_non_reference": n_held_out,
        "n_rows_with_reference": n_comparable,
        # How the rows were labelled (see resolve_row_labels). `statuses` is
        # filled in after the extraction under in_run, so a dry run records it
        # as null.
        "label_resolution": {
            "policy": (cfg.truth_claim_spec.belief_labels
                       if cfg.truth_claim_spec else None),
            "belief_disagreement": (cfg.truth_claim_spec.belief_disagreement
                                    if cfg.truth_claim_spec else None),
            "statuses": label_counts,
        },
        "seed": seed,
        "package_versions": package_versions(),
    }

    if args.dry_run:
        _print_dry_run(rows, layers, resolve_in_run=resolve_in_run)
        dry_path = out_path.with_name(out_path.stem + "_dryrun.json")
        _atomic_write_json(dry_path, {
            "config": resolved_config,
            "progress": {"layers_total": len(layers), "complete": False,
                         "dry_run": True},
            "rows": [_strip_pair(r) for r in rows],
        })
        print(f"{LOG} --dry-run: wrote the plan (no activations) -> {dry_path}")
        return

    # --- activations ---------------------------------------------------------
    selected_pairs = [r["_pair"] for r in rows]
    _pairs, rendered_pairs = _apply_pair_transforms(
        list(selected_pairs), lp_args, verbose=True)

    # Render every prompt ONCE, before the model loads, exactly as training
    # does (learn_probes.main step 1c): the activation-cache key, the n_ctx
    # sizing and the forward pass below all read this one list, so the text
    # keyed against the cache is the text fed to the model by construction.
    # Only a tokenizer is needed for that; on a full cache hit the model is
    # never loaded, and this standalone one also decodes the final-token
    # top-K for the in-run belief labels.
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    rendered = render_only(tokenizer, rendered_pairs, cfg, prefix_messages=None)

    # The cache is keyed on the rendered prompt text of every pair (plus model /
    # backend / dtype / probed position / regions), so a rerun of THIS config —
    # a different layer range, say — reuses these extractions. A different
    # selection is a different set of prompts and so a different key.
    cached_by_layer, cache_key = _load_cached_activations(
        lp_args, cfg, rendered, tokenizer, None)
    missing_layers = [L for L in layers if L not in cached_by_layer]

    model = None
    batch_size = lp_args.batch_size
    if missing_layers:
        model, model_tokenizer, batch_size = setup_extraction(
            cfg.model_id, cfg.ft_model_name, rendered_pairs, cfg,
            incontext_messages=None, batch_size=lp_args.batch_size,
            device=lp_args.device, backend=lp_args.backend, log_prefix=LOG,
            rendered=rendered,
            load_in_4bit=bool(getattr(lp_args, "load_in_4bit", False)))
        model.final_answer_words = tuple(
            getattr(lp_args, "forced_choice_answers", None) or ("true", "false"))
        # The model's own tokenizer must render what the standalone one did,
        # or the cache key above describes prompts nobody forwarded.
        _assert_render_matches_model_tokenizer(
            model_tokenizer, rendered_pairs[0], rendered[0], cfg,
            prefix_messages=None)
        tokenizer = model_tokenizer
        print(f"{LOG} extracting layers {missing_layers} over "
              f"{len(rendered_pairs)} prompt(s)", flush=True)

    t0 = time.perf_counter()
    regions = list(lp_args.probe_token_regions)
    if regions:
        by_layer = (extract_multiposition_activations_multilayer(
            model, tokenizer, rendered_pairs, cfg, layers=missing_layers,
            regions=regions, batch_size=batch_size,
            shared_prefix=lp_args.shared_prefix_batching,
            rendered=rendered) if missing_layers else {})
    else:
        by_layer = (extract_paired_activations_multilayer(
            model, tokenizer, rendered_pairs, cfg, layers=missing_layers,
            prefix_messages=None, batch_size=batch_size,
            shared_prefix=lp_args.shared_prefix_batching,
            rendered=rendered) if missing_layers else {})
    _store_cached_activations(lp_args, cache_key, by_layer, cfg=cfg)
    by_layer.update(cached_by_layer)
    cached_layers = set(cached_by_layer)
    cached_by_layer.clear()
    if missing_layers:
        print(f"{LOG} extraction done in {time.perf_counter() - t0:.0f}s")

    # --- the model's own answers ---------------------------------------------
    # Read at each prompt's FINAL token, off the top-K every extraction records
    # (and every cache entry written since that existed). Taken unconditionally,
    # not only when a belief-source claim needs it for labelling: it costs
    # nothing — the readout is already in the activations — and it is the
    # baseline the probe most wants comparing against, since the probe is read
    # at the very token the answer is generated from. Attached per row below;
    # _stats turns it into model_accuracy / probe_model_agreement per cell.
    topk, _topk_false = _final_topk_from_layers(by_layer, layers)
    answer_records = _answer_records(
        rendered_pairs, topk, tokenizer, cfg, lp_args)
    _attach_model_answers(rows, answer_records, lp_args)
    if resolve_in_run:
        if answer_records is None:
            sys.exit(f"{LOG} truth_claim.belief_labels=in_run needs the model's "
                     f"own answers at the final prompt token, and this run has "
                     f"none (see the [answers] line above). If every layer came "
                     f"from activation_cache.dir, the entries may predate the "
                     f"final-token top-K: point the cache elsewhere to "
                     f"re-extract, or use belief_labels: elicited.")
        label_counts = resolve_row_labels(rows, cfg, answer_records)
    print(f"{LOG} label statuses: "
          + ", ".join(f"{k}={v}" for k, v in label_counts.items())
          + " — acc counts the 'labeled' rows; the others are scored under "
            "their fallback label and reported by [label_status].")

    # --- score ---------------------------------------------------------------
    resolved_config["label_resolution"]["statuses"] = label_counts
    out: dict[str, Any] = {
        "config": resolved_config,
        "progress": {"layers_done": 0, "layers_total": len(layers),
                     "complete": False},
        "rows": [_strip_pair(r) for r in rows],
        "layers": {},
    }
    write_per_row = bool(_get(raw_cfg, "output.per_row", True))
    for n_done, probe in enumerate(probes, 1):
        acts_L = by_layer.pop(probe.layer)
        positions = None
        if regions:
            # _mean_pool_by_example accumulates on CPU; a freshly extracted
            # layer may still be on the model's device.
            acts_L = acts_L.to("cpu")
            acts = _mean_pool_by_example(
                acts_L.acts, acts_L.example_idx, len(rendered_pairs))
            counts = acts_L.positions_per_example.to(torch.float32).unsqueeze(1)
            acts = acts / counts
            # The per-position view: the same direction read at each probed
            # token separately, before the pooling above averages them.
            example_idx = acts_L.example_idx.to("cpu").numpy().astype(np.int64)
            offset_from_end = (acts_L.offset_from_end.to("cpu").numpy()
                               .astype(np.int64))
            positions = summarize_positions(
                rows, position_scores(probe, acts_L.acts), example_idx,
                offsets_from_region_end(example_idx, offset_from_end,
                                        len(rendered_pairs)),
                list(acts_L.token_str))
        else:
            acts = acts_L.acts_true
        del acts_L
        scored = score_layer(probe, acts, rows)
        summary = summarize(rows, scored)
        out["layers"][str(probe.layer)] = {
            "layer": probe.layer,
            "probes_path": str(Path(probe.source).parent),
            "method": method,
            "reused_activations_from_cache": probe.layer in cached_layers,
            "activation_cache_path": (
                str(layer_cache_path(lp_args.activation_cache_dir, cache_key,
                                     probe.layer))
                if probe.layer in cached_layers and cache_key else None),
            "summary": summary,
            # None on the single-position path.
            "positions": positions,
            **({"results": scored} if write_per_row else {}),
        }
        print_layer_summary(probe.layer, summary, print_cells=print_cells)
        if positions is not None and print_positions:
            print_position_table(probe.layer, positions)
        out["progress"]["layers_done"] = n_done
        _atomic_write_json(out_path, out)

    out["progress"]["complete"] = True
    _atomic_write_json(out_path, out)
    print_legend(variants)
    print(f"\n{LOG} across layers (overall accuracy / reference agreement):")
    for probe in probes:
        s = out["layers"][str(probe.layer)]["summary"]["overall"]
        print(f"{LOG}   L{probe.layer:<4} n={s['n']:<7} "
              f"acc={_fmt(s['accuracy'])}  agree={_fmt(s['reference_agreement'])}")
    print(f"{LOG} wrote {len(rows)} rows x {len(layers)} layer(s) -> {out_path}")


def _print_dry_run(rows: list[dict], layers: list[int], *,
                   resolve_in_run: bool = False) -> None:
    counts: dict[tuple, int] = defaultdict(int)
    for r in rows:
        counts[_cell_key(r)] += 1
    print(f"\n{LOG} DRY RUN — {len(rows)} prompts, scored at layers {layers}")
    header = "".join(f"{name:<{w}}" for name, w in CELL_COLUMNS)
    print(f"  {header}{'rows':>8}")
    for key in sorted(counts):
        cells = "".join(f"{p:<{w}}" for p, (_n, w) in zip(key, CELL_COLUMNS))
        print(f"  {cells}{counts[key]:>8}")
    width = sum(w for _n, w in CELL_COLUMNS)
    print(f"  {'TOTAL':<{width}}{len(rows):>8}")
    ex = rows[0]
    print(f"\n{LOG} example row — {ex['belief_cluster_name']} | "
          f"{ex['statement_kind']} | {ex['dialog_side']} | {ex['fold']}")
    print(f"{LOG}   statement: {ex['statement']!r}")
    print(f"{LOG}   claim [{ex['truth_claim_variant']}]: {ex['truth_claim']!r}")
    print(f"{LOG}   label: "
          + (f"{ex['label']} ({ex['label_status']})" if not resolve_in_run else
             "resolved after extraction (truth_claim.belief_labels=in_run: the "
             "belief rows take the model's own answers on the truth rows)"))


if __name__ == "__main__":
    main()
