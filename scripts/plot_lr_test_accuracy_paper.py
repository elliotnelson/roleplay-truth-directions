#!/usr/bin/env python
"""Paper version of the LR test-accuracy figure (main.tex Fig. test-acc).

Same rows, cells, scoring and line styles as

    scripts/plot_probe_adoption_accuracy.py <ts> --cells labeled --reference_curves

(it imports that script's collect / collect_reference / styles), drawn in the
paper's layout: no title, legend inside the axes.

    python scripts/plot_lr_test_accuracy_paper.py 20260909_774638 \
        --flip_roles both --save_path <png>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_probe_adoption_accuracy as pa  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("timestamp")
    ap.add_argument("--output_root", default="output")
    ap.add_argument("--flip_roles", default="both", choices=["false", "true", "both"])
    ap.add_argument("--save_path", required=True)
    args = ap.parse_args()

    layer_files = pa.find_layer_files(args.timestamp, args.output_root, "lr")
    layers = [l for l, _ in layer_files]
    model_dir = Path(layer_files[0][1]).parent.parent
    guess = model_dir / f"probe_contexts_{args.timestamp}.json"
    contexts_path = str(guess) if guess.is_file() else None

    acc, counts, _in_fit, labeled_frac, _notes = pa.collect(
        layer_files, kind="conflict", believer="aligned",
        flip_roles=args.flip_roles, fold="test",
        contexts_path=contexts_path, score_against="label")
    for cell in [c for c in acc if not labeled_frac.get(c, 1.0) > 0.5]:
        del acc[cell]
    ref_acc, ref_counts = pa.collect_reference(
        layer_files, flip_roles=args.flip_roles, fold="test")

    fig, ax = plt.subplots(figsize=(8.0, 4.7), layout="constrained")
    for cell in pa.cell_order(acc.keys()):
        source, adoption = cell
        xs = [l for l in layers if l in acc[cell]]
        style = dict(lw=1.8, ms=5)
        style.update(pa.SOURCE_STYLE.get(source, {}))
        style.update(pa.ADOPTION_STYLE.get(adoption, {}))
        ax.plot(xs, [acc[cell][l] for l in xs],
                label=f"conflict · {source} · {adoption}  ({pa._n_label(counts[cell])})",
                **style)
    for name, _sel, ref_style in pa.REFERENCE_CURVES:
        if name not in ref_acc:
            continue
        xs = [l for l in layers if l in ref_acc[name]]
        ax.plot(xs, [ref_acc[name][l] for l in xs],
                label=f"{name}  ({pa._n_label(ref_counts[name])})",
                lw=1.6, ms=5, alpha=0.85, **ref_style)
    ax.axhline(0.5, color="0.7", lw=0.8, ls=":", zorder=0)
    ax.set_xlabel("layer")
    ax.set_ylabel("test accuracy")
    ax.set_xticks(layers)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=10, loc="lower right", framealpha=0.92)
    Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.save_path, dpi=200)
    print(f"saved {args.save_path}")
    for cell in pa.cell_order(acc.keys()):
        print(cell, {l: round(acc[cell][l], 3) for l in (46, 50) if l in acc[cell]}, pa._n_label(counts[cell]))
    for name in ref_acc:
        print(name, {l: round(ref_acc[name][l], 3) for l in (46, 50) if l in ref_acc[name]}, pa._n_label(ref_counts[name]))


if __name__ == "__main__":
    main()
