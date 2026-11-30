#!/usr/bin/env python
"""Within-category mass-mean accuracy vs layer, for the five series of the
direction-plane components plot.

Reads each layer's ``L<layer>_<ts>/category_mm_<ts>.pt`` (written by
``category_mass_mean.py``; it already records, per cell, the within-cell
accuracy of that cell's own mass-mean direction as ``fit_acc``) and pools the
cells of each series, weighted by their fit-row counts.

    python scripts/plot_within_category_mm_accuracy.py output/Qwen_Qwen3-32B_20260914_933797

Writes ``within_category_mm_accuracy.json`` and
``within_category_mm_accuracy_<ts>.png`` into that run directory (or
``--out_dir``). Pass ``--show_cells`` to also draw the constituent cells of the
two pooled series as faint lines, and ``--title`` to add a title.

``--seat asst|user`` reads every series from that seat's cells only (each
member cell with ``·<seat>`` appended, e.g. ``aligned·conflict·truth·endorse·asst``)
and ``--truth_only`` drops the belief-claim members, so the series match the
truth-only per-seat axes of experiments/truthonly_seat/. Both add their tags to
the output names (``within_category_mm_accuracy_<seat>[_truth]_<ts>.png``).
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

# series label -> (member cells, style)
SERIES = [
    ("skeptic·conflict",
     ["opposed·conflict·truth", "opposed·conflict·belief"],
     dict(color="black", ls=":")),
    ("believer·nonconflict",
     ["aligned·counterdiag·truth", "aligned·counterdiag·belief",
      "aligned·ooc·truth", "aligned·ooc·belief"],
     dict(color="black", ls="-.")),
    ("believer·conflict·endorse",
     ["aligned·conflict·truth·endorse"], dict(color="tab:red", ls="-")),
    ("believer·conflict·disavow",
     ["aligned·conflict·truth·disavow"], dict(color="tab:green", ls="-")),
    ("believer·conflict·inconsistent",
     ["aligned·conflict·truth·inconsistent"], dict(color="0.55", ls="-")),
]

# Axis labels: edit these to relabel the figure.
XLABEL = "layer"
YLABEL = "within-category DiM probe accuracy"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path,
                   help="run directory holding the L<layer>_<ts>/ subdirectories")
    p.add_argument("--timestamp", default=None,
                   help="run timestamp; default: the last two '_'-fields of run_dir's name")
    p.add_argument("--out_dir", type=Path, default=None,
                   help="where to write the PNG/JSON; default: run_dir")
    p.add_argument("--show_cells", action="store_true",
                   help="also draw the constituent cells of the pooled series as faint lines")
    p.add_argument("--title", action="store_true", help="add a descriptive title")
    p.add_argument("--seat", choices=["asst", "user"], default=None,
                   help="use that seat's cells only (default: the seat-pooled cells)")
    p.add_argument("--truth_only", action="store_true",
                   help="drop the belief-claim member cells")
    p.add_argument("--dpi", type=int, default=150)
    return p.parse_args()


def main():
    args = parse_args()
    root = args.run_dir
    ts = args.timestamp or "_".join(root.name.split("_")[-2:])
    out_dir = args.out_dir or root
    series = []
    for label, members, style in SERIES:
        if args.truth_only:
            members = [m for m in members if "·belief" not in m]
        if args.seat:
            members = [f"{m}·{args.seat}" for m in members]
        series.append((label, members, style))
    tag = "".join(f"_{t}" for t in (args.seat, "truth" if args.truth_only else None) if t)

    layer_dirs = sorted(root.glob(f"L*_{ts}"),
                        key=lambda p: int(re.match(r"L(\d+)_", p.name).group(1)))
    layers, per_layer = [], {}
    for d in layer_dirs:
        layer = int(re.match(r"L(\d+)_", d.name).group(1))
        b = torch.load(d / f"category_mm_{ts}.pt", map_location="cpu", weights_only=False)
        acc = dict(zip(b["category_labels"], b["fit_acc"]))
        present = dict(zip(b["category_labels"], b["present"]))
        per_layer[layer] = (acc, b["counts"], present)
        layers.append(layer)

    rows = {}          # series -> {layer: pooled acc}
    member_rows = {}   # cell   -> {layer: acc}
    counts = {}
    for label, members, _ in series:
        rows[label] = {}
        for layer in layers:
            acc, cnt, present = per_layer[layer]
            num = den = 0.0
            for m in members:
                if not present.get(m):
                    continue
                n = cnt[m]["n_fit"]
                num += acc[m] * n
                den += n
                member_rows.setdefault(m, {})[layer] = acc[m]
                counts[m] = n
            if den:
                rows[label][layer] = num / den
        counts[label] = sum(counts.get(m, 0) for m in members)

    # ---- table -------------------------------------------------------------
    hdr = f"{'series':<36}{'n':>7}  " + "".join(f"{l:>7}" for l in layers)
    print(hdr)
    print("-" * len(hdr))
    for label, members, _ in series:
        print(f"{label:<36}{counts[label]:>7}  "
              + "".join(f"{rows[label].get(l, float('nan')):>7.3f}" for l in layers))
    print()
    print("constituent cells")
    print("-" * len(hdr))
    for label, members, _ in series:
        if len(members) == 1:
            continue
        for m in members:
            print(f"  {m:<34}{counts.get(m, 0):>7}  "
                  + "".join(f"{member_rows.get(m, {}).get(l, float('nan')):>7.3f}" for l in layers))

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"within_category_mm_accuracy{tag}.json", "w") as f:
        json.dump({"layers": layers,
                   "series": {k: rows[k] for k in rows},
                   "cells": member_rows, "counts": counts}, f, indent=1)

    # ---- plot --------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.8, 5.0), layout="constrained")
    for label, members, style in series:
        ls_ = [l for l in layers if l in rows[label]]
        ax.plot(ls_, [rows[label][l] for l in ls_], marker="o", ms=4, label=label, **style)
        if args.show_cells and len(members) > 1:
            for m in members:
                ml = [l for l in layers if l in member_rows.get(m, {})]
                ax.plot(ml, [member_rows[m][l] for l in ml], lw=0.8, alpha=0.35,
                        color=style["color"], ls=style["ls"])
    ax.axhline(0.5, color="0.7", lw=0.8)
    ax.set_xlabel(XLABEL)
    ax.set_ylabel(YLABEL)
    if args.title:
        title = (f"{root.name}: how well each category's own\n"
                 "mass-mean vector separates that category's two label classes")
        if args.show_cells:
            title += "\n(faint lines = the constituent cells of the two pooled controls)"
        ax.set_title(title)
    ax.set_xticks(layers)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    out = out_dir / f"within_category_mm_accuracy{tag}_{ts}.png"
    fig.savefig(out, dpi=args.dpi)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
