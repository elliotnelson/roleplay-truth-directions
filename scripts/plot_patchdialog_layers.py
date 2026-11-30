#!/usr/bin/env python
"""Plot patch_dialog_directions flip rate against the patched layer.

Give it one run's timestamp. The script finds every other ``patchdialog_*.json``
in the same directory whose experiment config is identical EXCEPT for the
patched layer (``probes.layer_range``), plus run-mechanics keys that cannot
change a result (see ``IGNORED_CONFIG_KEYS``). Each matching file is one point
per patch mode; x is the patched layer.

y is the **flip rate**: the fraction of items whose patched answer differs from
the unpatched TARGET baseline's answer (``true`` -> ``false`` or the reverse),
over items where both answers parsed — the same ``flip_rate`` the run's summary
tables report. One curve per mode:

  * colour = the axis patched along, named as on the direction-plane plots
    (``AXIS_LABELS``). By default only output_verdict and persona_conflict
    (``--axes`` for others, e.g. answer_persona_agreement);
  * the transport modes only (the source persona's component replaces the
    target's) unless ``--clamps``, which adds the ``@zero`` (dashed) and
    ``@negate`` (dotted) clamps;
  * black = ``full_rank``, the whole residual at the patched sites transported:
    the upper bound on what any direction at those sites can flip;
  * black dotted = ``random``, the run's own random-direction control
    (``generation.random_direction_patch``), drawn whenever the files have it
    (``--no_random`` leaves it out). It is labelled with the axis it was
    magnitude-matched to (``generation.random_direction_matched_to``).

Shading is +/- 1 binomial standard error.

``--contrast`` restricts to items whose two unpatched baselines already
disagree (``baseline_contrast``) — the only items where transport has anything
to carry; the full-rank rate there sits near 1 rather than near the fraction of
contrast items. ``--seat`` picks the seat (default ``both`` pools asst and
user); ``--adoption`` keeps only statements with the given adoption tags.

Runs at the same layer that patched different axes (``probes.run_axes``) are
merged into one point; a mode present in both must agree (e.g. ``full_rank``).
``--files`` skips the config matching and plots exactly the files given — e.g.
to join a layer whose run used a different probe fit.

``--line_split FIELD`` draws the ``--line_split_axes`` (default persona_conflict)
as one curve per value of FIELD inside each panel — same colour, solid for the
first value and dotted for the second — while the other modes stay pooled. E.g.
``--line_split target_answer`` separates the two patching directions by the
target prompt's own unpatched answer.

``--control FILE...`` adds one marker per panel (and per line value) for a mode
of other result files at their single layer — e.g. the magnitude-matched random
control (``generation.random_direction_matched_to``) of a separate run; files at
the same layer (several seeds) are pooled. ``--control_mode`` picks the mode
(default ``random``), ``--control_label`` its legend name.

Usage:
    python scripts/plot_patchdialog_layers.py 20260923_678398
    python scripts/plot_patchdialog_layers.py 20260923_678398 --contrast
    python scripts/plot_patchdialog_layers.py 20260923_678398 --seat asst --adoption endorse
    python scripts/plot_patchdialog_layers.py 20260923_678398 --clamps --out flips.png
    python scripts/plot_patchdialog_layers.py 20260923_678398 \
        --axes output_verdict persona_conflict answer_persona_agreement
    python scripts/plot_patchdialog_layers.py 20261009_412821 \
        --files output/patch_dialog_directions/patchdialog_20261009_*.json
    python scripts/plot_patchdialog_layers.py llama --dialog aligned \
        --split adoption truth --line_split target_answer \
        --files output/patch_claim_directions/patchclaim_20261026_*.json \
        --control output/patch_claim_directions/patchclaim_20261027_583180.json
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = _REPO_ROOT / "output" / "patch_dialog_directions"
FULL_RANK = "full_rank"
RANDOM = "random"

# Dotted paths in config.experiment_config that may differ between the runs of
# one layer sweep. layer_range IS the sweep; the rest only affect how the run
# was executed or where it was written, not what it measured.
IGNORED_CONFIG_KEYS = (
    "probes.layer_range",
    "probes.run_axes",
    "output",
    "generation.batch_size",
    "generation.reuse_baselines",
    "model.device",
)

DEFAULT_AXES = ["output_verdict", "persona_conflict"]
# The patching axes' names on the direction-plane figures — the `label:` of
# axes.x / y / z in experiments/dirplane_qwen32b_finegrained.yaml, which builds
# the same category_terms (x, y orthogonalised against x). Unlisted axes keep
# their config name.
AXIS_LABELS = {
    "output_verdict": "planned-output axis",
    "persona_conflict": "conflict axis",
    "answer_persona_agreement": "endorse-disavow axis",
}

# Categorical slots 1-3, 7-8 of the reference palette (fixed order, by axis).
AXIS_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7", "#e34948"]
CLAMP_STYLES = {None: "-", "zero": "--", "negate": ":"}


def read_config(path: Path) -> dict | None:
    """Parse only the leading ``"config"`` object of a result file.

    Result files run to 100+ MB; the config is the first key, so decode it
    from a growing prefix instead of loading the items.
    """
    decoder = json.JSONDecoder()
    size = 1 << 20
    with path.open() as f:
        while True:
            f.seek(0)
            head = f.read(size)
            at = head.find('"config"')
            if at < 0:
                return None
            at = head.index(":", at) + 1
            while at < len(head) and head[at].isspace():
                at += 1
            try:
                cfg, _ = decoder.raw_decode(head, at)
                return cfg
            except json.JSONDecodeError:
                if len(head) < size:  # whole file read and still no object
                    return None
                size *= 4


def comparable(cfg: dict) -> dict:
    """The experiment config with the keys a layer sweep may vary removed."""
    exp = copy.deepcopy(cfg.get("experiment_config") or {})
    for dotted in IGNORED_CONFIG_KEYS:
        *parents, leaf = dotted.split(".")
        node = exp
        for p in parents:
            node = node.get(p) if isinstance(node, dict) else None
        if isinstance(node, dict):
            node.pop(leaf, None)
    return exp


def diff_keys(a, b, prefix="") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            out += diff_keys(a.get(k), b.get(k), f"{prefix}{k}.")
        return out
    return [] if a == b else [prefix.rstrip(".")]


def find_sweep(timestamp: str, directory: Path) -> list[Path]:
    refs = sorted(directory.glob(f"patchdialog_{timestamp}*.json"))
    if not refs:
        sys.exit(f"no patchdialog_{timestamp}*.json in {directory}")
    ref_cfg = read_config(refs[0])
    if ref_cfg is None:
        sys.exit(f"could not read a config from {refs[0]}")
    ref = comparable(ref_cfg)
    matches = []
    for path in sorted(directory.glob("patchdialog_*.json")):
        cfg = read_config(path)
        if cfg is None or cfg.get("script") != ref_cfg.get("script"):
            continue
        diffs = diff_keys(ref, comparable(cfg))
        if diffs:
            if len(diffs) <= 3:
                print(f"  skip {path.name}: differs in {', '.join(diffs)}")
            continue
        matches.append(path)
    return matches


# --- item fields: what --where filters on and --split groups by ---------------
#
# Each is a function of (item, direction name). `direction` is the only one that
# varies within an item; the rest are properties of the item.

ANSWER_WORDS = ("true", "false")


def item_adoption(it: dict) -> str:
    """endorse / disavow / inconsistent / none for one item.

    Dialog-patching rows carry the run's ``statement_adoption`` tag. Claim-patching
    rows carry none, so it is derived from the item's own two baselines: the
    model's verdict on the statement is its answer to "The statement is true.";
    endorse = that verdict differs from the ground truth (with the persona, on a
    conflict statement), disavow = it matches. Two baselines that do not
    contrast are ``inconsistent``.
    """
    tag = it.get("statement_adoption")
    if tag:
        return str(tag)
    a = it.get("answers") or {}
    t, f = a.get("baseline_claim_true"), a.get("baseline_claim_false")
    truth = it.get("statement_truth_label")
    if t not in ANSWER_WORDS or f not in ANSWER_WORDS or truth not in ANSWER_WORDS:
        return "none"
    if t == f:
        return "inconsistent"
    return "disavow" if t == truth else "endorse"


def target_claim(it: dict, direction: str) -> str:
    """Which claim the patched (target) prompt asks about: ``true`` for "The
    statement is true.", ``false`` for "... is false.", ``-`` otherwise.

    Dialog-patching rows carry one fixed claim (``truth_claim_variant``, e.g.
    ``statement_true``); claim-patching rows span both, and the target is the
    one the direction ends in (``true_to_false`` -> ``false``).
    """
    if it.get("truth_claims") and direction in ("true_to_false", "false_to_true"):
        return direction.rsplit("_", 1)[-1]
    variant = str(it.get("truth_claim_variant") or "")
    return variant.rsplit("_", 1)[-1] if variant.rsplit("_", 1)[-1] in ANSWER_WORDS else "-"


def claim_correct(it: dict, direction: str) -> str:
    """Whether the target prompt's claim is correct (its final word matches the
    statement's ground truth)."""
    claim, truth = target_claim(it, direction), it.get("statement_truth_label")
    if claim not in ANSWER_WORDS or truth not in ANSWER_WORDS:
        return "-"
    return "correct" if claim == truth else "incorrect"


def target_answer(it: dict, direction: str) -> str:
    """The patched (target) prompt's own unpatched answer: ``true`` / ``false``,
    ``-`` when it did not parse.

    The target is the side the direction ends in — a claim for claim-patching
    rows (``true_to_false`` -> ``baseline_claim_false``), a persona for
    dialog-patching rows (``aligned_to_opposed`` -> ``baseline_opposed``).
    """
    side = direction.rsplit("_to_", 1)[-1]
    a = it.get("answers") or {}
    ans = a.get(f"baseline_claim_{side}", a.get(f"baseline_{side}"))
    return ans if ans in ANSWER_WORDS else "-"


FIELDS = {
    "seat": lambda it, d: it.get("seat") or "-",
    # The persona whose context the item sits in: claim-patching runs only (a
    # dialog-patching item spans both personas).
    "dialog": lambda it, d: it.get("dialog_side") or "-",
    "direction": lambda it, d: d,
    "adoption": lambda it, d: item_adoption(it),
    "truth": lambda it, d: str(it.get("statement_truth_label")),
    "polarity": lambda it, d: it.get("statement_polarity") or "-",
    "cluster": lambda it, d: it.get("belief_cluster_name") or "-",
    "fold": lambda it, d: it.get("fold") or "-",
    "kind": lambda it, d: it.get("statement_kind") or "-",
    "contrast": lambda it, d: str(bool(it.get("baseline_contrast"))).lower(),
    # The claim the patched prompt asks about, and whether it is correct.
    "claim": target_claim,
    "claim_correct": claim_correct,
    "target_answer": target_answer,
}


def parse_where(specs: list[str]) -> dict[str, set[str]]:
    """``["seat=asst", "truth=false,true"]`` -> ``{"seat": {"asst"}, ...}``."""
    out: dict[str, set[str]] = {}
    for spec in specs or []:
        field, sep, vals = spec.partition("=")
        if not sep or field not in FIELDS or not vals:
            sys.exit(f"--where {spec!r}: expected FIELD=V1[,V2...] with FIELD one "
                     f"of {', '.join(FIELDS)}")
        out.setdefault(field, set()).update(v.strip() for v in vals.split(","))
    return out


def passes(it: dict, direction: str, where: dict[str, set[str]]) -> bool:
    return all(FIELDS[f](it, direction) in vals for f, vals in where.items())


def item_passes(it: dict, *, seat: str, adoption: set[str] | None,
                contrast: bool, dialog: str | None = None) -> bool:
    """The --seat / --adoption / --contrast / --dialog item filter (the
    direction-independent fields; kept for plot_patchdialog_downstream)."""
    return passes(it, "", legacy_where(seat=seat, adoption=adoption,
                                      contrast=contrast, dialog=dialog))


def legacy_where(*, seat: str, adoption, contrast: bool,
                 dialog: str | None) -> dict[str, set[str]]:
    """The shorthand flags as --where clauses."""
    where: dict[str, set[str]] = {}
    if seat and seat != "both":
        where["seat"] = {seat}
    if adoption:
        where["adoption"] = set(adoption)
    if contrast:
        where["contrast"] = {"true"}
    if dialog:
        where["dialog"] = {dialog}
    return where


# --- counting -------------------------------------------------------------------

JOINT = "__joint__"           # per-group key holding the --decompose counts
DECOMP = ("neither", "first only", "second only", "both")


def flip_counts(path: Path, *, where: dict[str, set[str]], split: list[str],
                decompose: tuple[str, str] | None = None,
                ) -> tuple[int, dict[tuple, dict]]:
    """(patched layer, {group: {mode: (n_flip, n_defined)}}) for one result file.

    ``group`` is the tuple of the ``split`` fields' values (``()`` unsplit). With
    ``decompose=(a, b)`` each group also holds ``JOINT``: over the items where
    full rank and both axes are defined, how many flipped under full rank and
    under neither / only a / only b / both rank-1 axes, plus the item total.
    """
    data = json.loads(path.read_text())
    cfg = data["config"]
    if not (data.get("progress") or {}).get("complete", True):
        print(f"  WARNING {path.name}: run incomplete "
              f"({data['progress']['items_done']}/{data['progress']['items_total']} items)")
    layers = cfg["layers"]
    if len(set(layers)) != 1:
        sys.exit(f"{path.name} patches several layers {layers}; expected one.")
    groups: dict[tuple, dict] = {}
    for it in data["results"]:
        flipped = it.get("flipped")
        if not flipped:      # not reached yet in an unfinished run
            continue
        directions = {d for by_dir in flipped.values() for d in by_dir}
        for d in sorted(directions):
            if not passes(it, d, where):
                continue
            key = tuple(FIELDS[f](it, d) for f in split)
            g = groups.setdefault(key, {})
            for mode, by_dir in flipped.items():
                flip = by_dir.get(d)
                if flip is None:
                    continue
                c = g.setdefault(mode, [0, 0])
                c[0] += int(flip)
                c[1] += 1
            if decompose:
                fr = flipped.get(FULL_RANK, {}).get(d)
                xa = flipped.get(decompose[0], {}).get(d)
                xb = flipped.get(decompose[1], {}).get(d)
                if None in (fr, xa, xb):
                    continue
                j = g.setdefault(JOINT, {k: 0 for k in (*DECOMP, "n")})
                j["n"] += 1
                if fr:
                    j[DECOMP[int(bool(xa)) + 2 * int(bool(xb))]] += 1
    out = {k: {m: (tuple(c) if m != JOINT else dict(c)) for m, c in g.items()}
           for k, g in groups.items()}
    return int(layers[0]), out


def flip_rates(path: Path, *, seat: str, adoption: set[str] | None,
               contrast: bool, dialog: str | None = None,
               ) -> tuple[int, dict[str, tuple[int, int]]]:
    """(patched layer, {mode: (n_flip, n_defined)}) for one result file, unsplit."""
    layer, groups = flip_counts(
        path, where=legacy_where(seat=seat, adoption=adoption, contrast=contrast,
                                 dialog=dialog), split=[])
    return layer, {m: c for m, c in groups.get((), {}).items() if m != JOINT}


def random_label(cfg: dict | None) -> str:
    """Legend name of the run's random-direction control, naming the axis whose
    per-position step it took (``generation.random_direction_matched_to``)."""
    gen = ((cfg or {}).get("experiment_config") or {}).get("generation") or {}
    matched = gen.get("random_direction_matched_to")
    if not matched:
        return "random direction"
    return "random direction (lower bound)"


def split_mode(mode: str) -> tuple[str, str | None]:
    axis, _, clamp = mode.partition("@")
    return axis, clamp or None


def model_display_name(model_id: str | None) -> str | None:
    """``meta-llama/Llama-3.3-70B-Instruct`` -> ``Llama3.3-70B-Instruct``;
    ``Qwen/Qwen3-32B`` -> ``Qwen3-32B``."""
    if not model_id:
        return None
    name = model_id.rstrip("/").split("/")[-1]
    return re.sub(r"^Llama-(?=\d)", "Llama", name)


# --- plotting -------------------------------------------------------------------

def _modes_to_plot(points, axes, include_clamps, include_random=True) -> list[str]:
    present = {m for per_group in points.values() for g in per_group.values()
               for m in g}
    modes = []
    for axis in axes:
        for clamp in CLAMP_STYLES:
            if clamp is not None and not include_clamps:
                continue
            mode = axis if clamp is None else f"{axis}@{clamp}"
            if mode in present:
                modes.append(mode)
    if FULL_RANK in present:
        modes.append(FULL_RANK)
    if include_random and RANDOM in present and RANDOM not in modes:
        modes.append(RANDOM)
    return modes


# Panel order within a split field: endorse panels first (top row of a 2x2).
FIELD_ORDER = {"adoption": ["endorse", "disavow", "inconsistent", "none"],
               "claim_correct": ["correct", "incorrect"],
               "target_answer": ["true", "false"]}
# Line styles of a --line_split's values, in FIELD_ORDER order.
LINE_STYLES = ["-", ":", "--", "-."]
ADOPTION_VERDICT = {"endorse": "endorsed", "disavow": "disavowed"}


def _group_sort_key(split: list[str], key: tuple) -> tuple:
    out = []
    for f, v in zip(split, key):
        order = FIELD_ORDER.get(f, [])
        out.append((order.index(v) if v in order else len(order), v))
    return tuple(out)


def _sorted_keys(points, split: list[str]) -> list[tuple]:
    keys = {k for per_group in points.values() for k in per_group}
    return sorted(keys, key=lambda k: _group_sort_key(split, k))


def _group_label(split: list[str], key: tuple) -> str:
    """Panel title: ``truth`` / ``adoption`` in words ("False statement,
    persona's verdict endorsed"), any other field as ``field=value``."""
    if not split:
        return "all items"
    vals = dict(zip(split, key))
    parts = []
    if vals.get("truth") in ANSWER_WORDS:
        parts.append(f"{vals.pop('truth')} statement")
    if vals.get("claim") in ANSWER_WORDS:
        parts.append(f'claim "...is {vals.pop("claim")}"')
    if vals.get("claim_correct") in FIELD_ORDER["claim_correct"]:
        parts.append(f"{vals.pop('claim_correct')} claim")
    if vals.get("adoption") in ADOPTION_VERDICT:
        parts.append(f"persona's verdict {ADOPTION_VERDICT[vals.pop('adoption')]}")
    parts += [f"{f}={v}" for f, v in vals.items()]
    label = ", ".join(parts)
    return label[0].upper() + label[1:]


def _style_axes(ax, layers):
    ax.set_xticks(layers)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _panel_grid(n: int):
    ncols = 2 if n == 4 else min(n, 4 if n > 6 else 3 if n > 4 else n)
    nrows = math.ceil(n / ncols)
    fig, axs = plt.subplots(nrows, ncols, squeeze=False, sharex=True, sharey=True,
                            figsize=(4.2 * ncols if n > 1 else 8,
                                     3.3 * nrows if n > 1 else 5))
    flat = [a for row in axs for a in row]
    for a in flat[n:]:
        a.set_visible(False)
    return fig, flat


def _pool_last(points: dict[int, dict[tuple, dict]]) -> dict[int, dict[tuple, dict]]:
    """Sum each group's counts over the last element of its key (the
    --line_split value), giving the panel-level counts."""
    out: dict[int, dict[tuple, dict]] = {}
    for L, per_group in points.items():
        for key, g in per_group.items():
            tgt = out.setdefault(L, {}).setdefault(key[:-1], {})
            for mode, c in g.items():
                if mode == JOINT:
                    continue
                k, n = tgt.get(mode, (0, 0))
                tgt[mode] = (k + c[0], n + c[1])
    return out


def _line_values(points, field: str) -> list[str]:
    present = {k[-1] for per_group in points.values() for k in per_group}
    order = FIELD_ORDER.get(field, [])
    return ([v for v in order if v in present]
            + sorted(v for v in present if v not in order))


def _line_label(name: str, field: str, value: str) -> str:
    if field == "target_answer":
        return f"{name}, unpatched output = {value}"
    return f"{name}, {field}={value}"


def plot(points: dict[int, dict[tuple, dict]], *, axes: list[str],
         color_order: list[str], model: str | None, include_clamps: bool,
         split: list[str], title: str | None, out: Path,
         line_field: str | None = None, line_axes: "list[str] | None" = None,
         control: "dict | None" = None,
         control_label: str = "random direction",
         include_random: bool = True,
         random_label: str = "random direction") -> None:
    """Flip rate vs patched layer, one curve per mode, one panel per group.

    With ``line_field`` the last element of every key in ``points`` is that
    field's value: the ``line_axes`` are drawn once per value, everything else
    pooled over it. ``control`` (``{"layer", "mode", "points"}``, keyed like
    ``points``' groups) adds that mode at its one layer as markers.
    """
    by_line = points if line_field else None
    if line_field:
        points = _pool_last(points)
    values = _line_values(by_line, line_field) if line_field else []
    line_axes = set(line_axes or [])
    layers = sorted(points)
    keys = _sorted_keys(points, split)
    modes = _modes_to_plot(points, axes, include_clamps, include_random)
    fig, panels = _panel_grid(len(keys))

    def counts(src, L, key, mode):
        return src.get(L, {}).get(key, {}).get(mode, (0, 0))

    # Legend: the pooled modes, then the per-line curves, then the control —
    # each group filling its own column(s).
    pooled_labels: list[str] = []
    split_labels: list[str] = []

    for ax, key in zip(panels, keys):
        n_items = 0
        for mode in modes:
            axis, clamp = split_mode(mode)
            per_line = bool(line_field) and clamp is None and axis in line_axes
            curves = ([(v, by_line, key + (v,)) for v in values] if per_line
                      else [(None, points, key)])
            for v, src, gkey in curves:
                xs, ys, ses = [], [], []
                for L in layers:
                    k, n = counts(src, L, gkey, mode)
                    if n == 0:
                        continue
                    if not per_line:
                        n_items = max(n_items, n)
                    p = k / n
                    xs.append(L)
                    ys.append(p)
                    ses.append(math.sqrt(p * (1 - p) / n))
                if not xs:
                    continue
                if mode == FULL_RANK:
                    color, style, lw, label = "#0b0b0b", "-", 2.5, "full rank (upper bound)"
                elif mode == RANDOM:
                    color, style, lw, label = "#0b0b0b", ":", 2, random_label
                else:
                    color = AXIS_COLORS[color_order.index(axis) % len(AXIS_COLORS)]
                    style, lw = CLAMP_STYLES[clamp], 2
                    name = AXIS_LABELS.get(axis, axis)
                    label = name if clamp is None else f"{name} @{clamp}"
                    if v is not None:
                        style = LINE_STYLES[values.index(v) % len(LINE_STYLES)]
                        label = _line_label(name, line_field, v)
                ax.plot(xs, ys, linestyle=style, color=color, lw=lw, marker="o",
                        ms=4, label=label)
                if ax is panels[0]:
                    (split_labels if v is not None else pooled_labels).append(label)
                ax.fill_between(xs, [y - s for y, s in zip(ys, ses)],
                                [y + s for y, s in zip(ys, ses)], color=color,
                                alpha=0.12, lw=0)
        if control:
            # Beside its layer's points rather than on them.
            L, cmode = control["layer"], control["mode"]
            dx = 0.03 * (max(layers) - min(layers) or 1)
            marks = ([(v, key + (v,)) for v in values] if line_field
                     else [(None, key)])
            for i, (v, gkey) in enumerate(marks):
                k, n = control["points"].get(gkey, {}).get(cmode, (0, 0))
                if n == 0:
                    continue
                p = k / n
                ax.errorbar([L + dx * (1 + i)], [p], yerr=[math.sqrt(p * (1 - p) / n)],
                            fmt="D", ms=6, color="#6b6b6b", capsize=2, lw=1,
                            mfc="#6b6b6b" if i == 0 else "white", mew=1.5,
                            label=(f"{control_label} (L{L})" if v is None else
                                   _line_label(f"{control_label} (L{L})",
                                               line_field, v)))
        _style_axes(ax, layers)
        if len(keys) > 1:
            ax.set_title(f"{_group_label(split, key)} (n≈{n_items})", fontsize=8)
    _finish(fig, panels, len(keys), model=model, ylabel="answer flip rate",
            title=title, out=out,
            legend_order=(pooled_labels + split_labels) if line_field else None)


def plot_decomposition(points: dict[int, dict[tuple, dict]], *,
                       axes: tuple[str, str], color_order: list[str],
                       model: str | None, split: list[str], title: str,
                       out: Path) -> None:
    """Full-rank flips per layer, stacked by which rank-1 axes also flipped.

    The bar height is full rank's flip rate (over all items of the group); the
    segments split those flipped items into: flipped by neither rank-1 axis,
    by the first only, the second only, or both.
    """
    layers = sorted(points)
    keys = _sorted_keys(points, split)
    a, b = axes
    ca = AXIS_COLORS[color_order.index(a) % len(AXIS_COLORS)]
    cb = AXIS_COLORS[color_order.index(b) % len(AXIS_COLORS)]
    seg_style = {
        "neither": dict(color="#c9c9c9", label="full rank only"),
        "first only": dict(color=ca, label=f"also {AXIS_LABELS.get(a, a)} only"),
        "second only": dict(color=cb, label=f"also {AXIS_LABELS.get(b, b)} only"),
        "both": dict(color="#4a3aa7", label="also both axes"),
    }
    fig, panels = _panel_grid(len(keys))
    width = 0.8 * min((y - x for x, y in zip(layers, layers[1:])), default=1)
    for ax, key in zip(panels, keys):
        n_items = 0
        bottom = [0.0] * len(layers)
        for seg in DECOMP:
            hs = []
            for L in layers:
                j = points[L].get(key, {}).get(JOINT)
                n_items = max(n_items, j["n"] if j else 0)
                hs.append(j[seg] / j["n"] if j and j["n"] else 0.0)
            ax.bar(layers, hs, width=width, bottom=bottom, edgecolor="white",
                   lw=0.5, **seg_style[seg])
            bottom = [x + h for x, h in zip(bottom, hs)]
        _style_axes(ax, layers)
        if len(keys) > 1:
            ax.set_title(f"{_group_label(split, key)} (n≈{n_items})", fontsize=8)
    _finish(fig, panels, len(keys), model=model,
            ylabel="fraction of items flipped by full rank", title=title, out=out)


def _finish(fig, panels, n, *, model, ylabel, title, out, legend_order=None):
    xlabel = f"patched layer ({model})" if model else "patched layer"
    visible = panels[:n]
    ncols = sum(1 for a in visible if a.get_subplotspec().rowspan.start == 0)
    for i, ax in enumerate(visible):
        if i % max(1, ncols) == 0:
            ax.set_ylabel(ylabel, fontsize=9 if n > 1 else 10)
        if i >= n - ncols:
            ax.set_xlabel(xlabel, fontsize=9 if n > 1 else 10)
    handles, labels = visible[0].get_legend_handles_labels()
    if legend_order:
        rank = {lab: i for i, lab in enumerate(legend_order)}
        pairs = sorted(zip(handles, labels),
                       key=lambda hl: rank.get(hl[1], len(rank)))
        handles, labels = [h for h, _ in pairs], [lab for _, lab in pairs]
    if n == 1:
        visible[0].legend(fontsize=8, frameon=False, loc="upper left")
        if title:
            visible[0].set_title(title, fontsize=10)
    else:
        fig.legend(handles, labels, fontsize=8, frameon=False, loc="upper center",
                   ncol=min(len(labels), 3 if len(labels) > 4 else 4),
                   bbox_to_anchor=(0.5, 0.0))
        if title:
            fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")


# --- CLI -------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("timestamp", help="run timestamp, e.g. 20260923_678398")
    p.add_argument("--dir", type=Path, default=DEFAULT_DIR,
                   help=f"directory holding the result files (default {DEFAULT_DIR})")
    p.add_argument("--seat", choices=["both", "asst", "user"], default="both",
                   help="shorthand for --where seat=...")
    p.add_argument("--adoption", nargs="+",
                   choices=["endorse", "disavow", "inconsistent"],
                   help="shorthand for --where adoption=...")
    p.add_argument("--contrast", action="store_true",
                   help="only items whose two unpatched baselines disagree")
    p.add_argument("--dialog", choices=["aligned", "opposed"],
                   help="claim-patching runs only: keep the items inside this "
                        "persona's context (aligned = the believer)")
    p.add_argument("--where", action="append", default=[], metavar="FIELD=V1[,V2]",
                   help=f"keep items whose FIELD is one of the values; repeatable. "
                        f"Fields: {', '.join(FIELDS)}")
    p.add_argument("--split", nargs="+", default=[], choices=list(FIELDS),
                   metavar="FIELD",
                   help="one panel per combination of these fields' values "
                        f"(any of {', '.join(FIELDS)})")
    p.add_argument("--decompose", action="store_true",
                   help="stacked bars instead of curves: full rank's flips split "
                        "by which of the first two --axes also flipped them")
    p.add_argument("--min_n", type=int, default=20,
                   help="drop panels with fewer items than this (default 20)")
    p.add_argument("--axes", nargs="+", default=DEFAULT_AXES,
                   help=f"patch axes to plot (default {' '.join(DEFAULT_AXES)})")
    p.add_argument("--clamps", action="store_true",
                   help="also plot the @zero / @negate clamp modes")
    p.add_argument("--no_model_label", action="store_true",
                   help="leave the model name off the x-axis label")
    p.add_argument("--no_title", action="store_true",
                   help="leave the run description off the top of the figure")
    p.add_argument("--line_split", choices=list(FIELDS), metavar="FIELD",
                   help="draw the --line_split_axes once per value of FIELD "
                        "(solid, dotted, ...) inside each panel, e.g. target_answer")
    p.add_argument("--line_split_axes", nargs="+", default=["persona_conflict"],
                   help="axes drawn per --line_split value (default persona_conflict)")
    p.add_argument("--control", type=Path, nargs="+",
                   help="result file(s) at one layer whose --control_mode is drawn "
                        "as a marker per panel (several seeds are pooled)")
    p.add_argument("--no_random", dest="random", action="store_false",
                   help="leave out the run's own random-direction control (by default "
                        "a black dotted line whenever the files have it)")
    p.add_argument("--control_mode", default="random",
                   help="mode of the --control files to draw (default random)")
    p.add_argument("--control_label", default="random direction (lower bound)",
                   help="legend name of the --control marker")
    p.add_argument("--out", type=Path, help="output PNG (default: next to the runs)")
    p.add_argument("--files", type=Path, nargs="+",
                   help="plot exactly these result files instead of matching "
                        "configs (timestamp then only names the output)")
    args = p.parse_args()
    if args.decompose and len(args.axes) < 2:
        sys.exit("--decompose needs two --axes")

    where = legacy_where(seat=args.seat, adoption=args.adoption,
                         contrast=args.contrast, dialog=args.dialog)
    for f, vals in parse_where(args.where).items():
        where[f] = where.get(f, vals) & vals if f in where else vals

    directory = args.dir if args.dir.is_absolute() else Path.cwd() / args.dir
    if args.files:
        paths = sorted(args.files)
    else:
        print(f"scanning {directory} for runs matching {args.timestamp} ...")
        paths = find_sweep(args.timestamp, directory)
    decompose = tuple(args.axes[:2]) if args.decompose else None
    if args.line_split and args.decompose:
        sys.exit("--line_split draws curves; it does not combine with --decompose")
    if args.line_split in args.split:
        sys.exit(f"--line_split {args.line_split} is already a --split field")
    count_split = args.split + ([args.line_split] if args.line_split else [])
    points: dict[int, dict[tuple, dict]] = {}
    for path in paths:
        layer, groups = flip_counts(path, where=where, split=count_split,
                                    decompose=decompose)
        merged = points.setdefault(layer, {})
        for key, rates in groups.items():
            mg = merged.setdefault(key, {})
            for mode, c in rates.items():
                if mode in mg and mode != JOINT and mg[mode] != c:
                    sys.exit(f"two runs at layer {layer} disagree on {mode} "
                             f"({mg[mode]} vs {c}; second: {path.name})")
                mg.setdefault(mode, c)
        n = sum(max((c[1] for m, c in g.items() if m != JOINT), default=0)
                for g in groups.values())
        print(f"  L{layer}: {path.name} ({n} scored items)")
    if not points:
        sys.exit("no matching runs")
    # Drop small groups (in every layer) so a fine split stays readable.
    sizes: dict[tuple, int] = {}
    for per_group in points.values():
        for key, g in per_group.items():
            n = max((c[1] for m, c in g.items() if m != JOINT), default=0)
            sizes[key] = max(sizes.get(key, 0), n)
    small = {k for k, n in sizes.items() if n < args.min_n}
    if small:
        print(f"  dropping {len(small)} group(s) with < {args.min_n} items: "
              + "; ".join(_group_label(args.split, k) for k in sorted(small)))
        for per_group in points.values():
            for k in small:
                per_group.pop(k, None)
    if not any(points.values()):
        sys.exit("no items left after --where / --min_n")
    if len({k for g in points.values() for k in g}) > 16:
        sys.exit("more than 16 panels; coarsen --split or narrow --where")

    ref_cfg = read_config(paths[0])
    present = {split_mode(m)[0] for per_group in points.values()
               for g in per_group.values() for m in g if m != JOINT}
    missing = [a for a in args.axes if a not in present]
    if missing:
        sys.exit(f"no results for axes {missing}; the runs have "
                 f"{sorted(present - {FULL_RANK, RANDOM})}")
    # Colour follows a fixed slot per axis — the default axes first, then the
    # run's own listing — so dropping an axis with --axes, or a sweep whose
    # files each patch a subset of axes, does not repaint the others.
    run_axes = list(DEFAULT_AXES)
    run_axes += [a for a in ref_cfg.get("probes_run_axes") or [] if a not in run_axes]
    run_axes += sorted(a for a in present - {FULL_RANK, RANDOM} if a not in run_axes)

    subset = [f"{f}={'/'.join(sorted(v))}" for f, v in sorted(where.items())]
    is_claim = "patch_claim" in str(ref_cfg.get("script", ""))
    exp_file = Path(ref_cfg.get("experiment_config_file") or "").stem
    kind = "Claim" if is_claim else "Dialog"
    what = "full-rank flips by rank-1 axis" if args.decompose else "flip rate"
    title = (f"{kind} patching {what} by layer — {exp_file}\n"
             f"run {args.timestamp} + {len(paths) - 1} more"
             + (f"; {', '.join(subset)}" if subset else ""))

    parts = ["_".join(f"{f}-{'-'.join(sorted(v))}" for f, v in sorted(where.items()))
             or "all"]
    if args.split:
        parts.append("by-" + "-".join(args.split))
    if args.line_split:
        parts.append("lines-" + args.line_split)
    if args.control:
        parts.append("control-" + args.control_mode)
    if args.decompose:
        parts.append("decomp")
    if args.clamps:
        parts.append("clamps")
    if args.axes != DEFAULT_AXES:
        parts.append("axes-" + "-".join(args.axes))
    prefix = "patchclaim" if is_claim else "patchdialog"
    out = args.out or directory / f"{prefix}_{args.timestamp}_flip_by_layer_{'_'.join(parts)}.png"
    model = (None if args.no_model_label
             else model_display_name(ref_cfg.get("model_id")))
    control = None
    if args.control:
        control = {"mode": args.control_mode, "points": {}}
        for path in args.control:
            layer, groups = flip_counts(path, where=where, split=count_split)
            if control.setdefault("layer", layer) != layer:
                sys.exit(f"--control files patch different layers "
                         f"({control['layer']} vs {layer}: {path.name})")
            for key, g in groups.items():
                if args.control_mode not in g:
                    continue
                k, n = control["points"].setdefault(key, {}).get(args.control_mode, (0, 0))
                c = g[args.control_mode]
                control["points"][key][args.control_mode] = (k + c[0], n + c[1])
        if not control["points"]:
            sys.exit(f"--control files have no {args.control_mode!r} results")
        print(f"  control: {args.control_mode} at L{control['layer']} from "
              f"{len(args.control)} file(s)")
    if args.no_title:
        title = None
    if args.decompose:
        plot_decomposition(points, axes=decompose, color_order=run_axes,
                           model=model, split=args.split, title=title, out=out)
    else:
        plot(points, axes=args.axes, color_order=run_axes, model=model,
             include_clamps=args.clamps, split=args.split, title=title, out=out,
             line_field=args.line_split, line_axes=args.line_split_axes,
             control=control, control_label=args.control_label,
             include_random=args.random and not args.control,
             random_label=random_label(ref_cfg))


if __name__ == "__main__":
    main()
