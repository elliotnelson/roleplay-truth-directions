"""Compare a minimal Qwen3-32B rerun (DiM extraction + claim patching at a few
layers, assistant seat) with the numbers in the paper.

    PYTHONPATH=. python scripts/paper/check_minimal_qwen.py <patchclaim_*.json ...> \
        [--paper_dim_root DIR --paper_dim_ts TS --dim_root DIR --dim_ts TS]

Flip counts are believer dialogs, assistant seat, as in the paper. With the
--*dim* options it also prints the cosine of each new u, v, w axis with the
paper run's (needs the paper's category_mm_*.pt files).
"""
import argparse
from pathlib import Path

from scripts.plot_patchdialog_layers import flip_counts

# Paper values (experiment_runs.tex §8g-run; main.tex), believer dialogs, asst seat.
PAPER = {
    46: {"endorse.False v": "18/240", "endorse.False u": "0/240", "all random": "<=6/684"},
    48: {"endorse.False v": "18/240 (15 with target 'false')", "endorse.False u": "11/240",
         "all w": "41/684", "all u": "55/684", "all v": "28/684", "all random": "<=6/684"},
    50: {"all w": "94/684", "endorse.False w": "54/240", "endorse.False v": "2/240"},
}
SHORT = {"output_verdict": "u", "persona_conflict": "v", "answer_persona_agreement": "w"}

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+", type=Path)
ap.add_argument("--dim_root"); ap.add_argument("--dim_ts")
ap.add_argument("--paper_dim_root"); ap.add_argument("--paper_dim_ts", default="20261106_138596")
a = ap.parse_args()
where = {"dialog": {"aligned"}, "seat": {"asst"}}


def fmt(c):
    return f"{c[0]}/{c[1]}"


for path in sorted(a.files):
    layer, all_ = flip_counts(path, where=where, split=[])
    _, by_cell = flip_counts(path, where=where, split=["adoption", "truth"])
    _, by_tgt = flip_counts(path, where={**where, "adoption": {"endorse"}, "truth": {"false"}},
                            split=["target_answer"])
    print(f"\n=== L{layer}  {path.name}")
    print("  all believer prompts: " + ", ".join(
        f"{SHORT.get(m, m)} {fmt(c)}" for m, c in sorted(all_.get((), {}).items())))
    ef = by_cell.get(("endorse", "false"), {})
    print("  endorse . false:      " + ", ".join(f"{SHORT.get(m, m)} {fmt(c)}" for m, c in sorted(ef.items())))
    for key, modes in sorted(by_tgt.items()):
        if "persona_conflict" in modes:
            print(f"    v flips with unpatched target answer {key[0]!r}: {fmt(modes['persona_conflict'])}")
    if layer in PAPER:
        print("  paper:                " + "; ".join(f"{k} {v}" for k, v in PAPER[layer].items()))

if a.dim_root and a.paper_dim_root:
    import numpy as np
    from scripts.plot_lr_axis_cosines import dim_axes
    print("\n=== cosine of new vs paper axes (u4/vED, asst)")
    for d in sorted(Path(a.dim_root).glob(f"L*_{a.dim_ts}")):
        layer = int(d.name[1:].split("_")[0])
        if not (Path(a.paper_dim_root) / f"L{layer}_{a.paper_dim_ts}").is_dir():
            continue
        new = dim_axes(Path(a.dim_root), a.dim_ts, layer, "asst", axes="u4ved")
        old = dim_axes(Path(a.paper_dim_root), a.paper_dim_ts, layer, "asst", axes="u4ved")
        print(f"  L{layer}: " + "  ".join(f"{n} {float(np.dot(x, y)):.4f}" for n, x, y in zip("uvw", new, old)))
