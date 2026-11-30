"""Table vpatch-downstream-u for the u4/vED axes (Qwen3-32B, assistant seat).

Runs make_truthonly_figures.downstream_table with the axes rebuilt as u4/vED
(the paper's Eqs. u-axis, v-axis, w-axis) instead of that script's default.

    PYTHONPATH=. python scripts/paper/downstream_table_u4ved.py \
        <dim_root> <dim_ts> <patchclaim_L48.json> [--layer 48] [--seat asst]

Paper run: dim_root output/Qwen_Qwen3-32B, dim_ts 20261106_138596,
patchclaim_20261108_467472.json (L48).
"""
import argparse
import json
import sys
import types

ap = argparse.ArgumentParser()
ap.add_argument("dim_root")
ap.add_argument("dim_ts")
ap.add_argument("patchclaim_json")
ap.add_argument("--layer", type=int, default=48)
ap.add_argument("--seat", default="asst")
args = ap.parse_args()

# The imported modules parse sys.argv at import time in places; hide ours.
sys.argv = [sys.argv[0]]

# Patch dim_axes to u4/vED BEFORE make_truthonly_figures imports it.
import scripts.plot_lr_axis_cosines as LC  # noqa: E402

_orig = LC.dim_axes
LC.dim_axes = lambda root, ts, layer, seat=None, axes="u4ved": _orig(root, ts, layer, seat, "u4ved")

import scripts.make_truthonly_figures as M  # noqa: E402

suite = types.SimpleNamespace(dim_root=args.dim_root, dim_ts=args.dim_ts, paper_runs=False)
print(json.dumps(M.downstream_table(suite, args.seat, [args.patchclaim_json], args.layer), indent=1))
