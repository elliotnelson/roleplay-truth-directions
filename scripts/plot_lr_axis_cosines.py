#!/usr/bin/env python
"""Cosine of a run's LR probe direction with the DiM axes u, v, w of a DiM run, by layer.

The axes are rebuilt exactly as plot_direction_plane.py builds them for
experiments/dirplane_qwen32b_finegrained.yaml (and as Eqs. xy_plane / w-axis of
the paper define them):

    u  sum of the unit vectors of the 20 per-seat no-conflict cells
    v  aligned/conflict/truth/{asst,user}, orthogonalised against u
    w  aligned/conflict/truth/endorse - .../disavow (seats pooled), orthogonalised
       against u only

The blob names the non-conflict cells ``agreement``; the plots call them
``counterdiag``.

    python scripts/plot_lr_axis_cosines.py \
        --dim_root output/Qwen_Qwen3-32B_20260914_933797 --dim_ts 20260914_933797 \
        --lr_root output/Qwen_Qwen3-32B_20260909_774638 --lr_ts 20260909_774638 \
        --layers 44 46 48 50 52 55 --out <png>

Writes <png> and a .json with the plotted numbers next to it.

``--seat asst|user`` builds the truth-only per-seat axes of
experiments/truthonly_seat/ instead (u = the five no-conflict truth cells of
that seat, v = aligned/conflict/truth/<seat>, w = endorse/<seat> - disavow/<seat>).
"""

from __future__ import annotations

import argparse
import fnmatch
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

U_TERMS = {p: 1 for p in ("opposed/*/truth/*", "opposed/*/belief/*",
                          "aligned/agreement/truth/*", "aligned/agreement/belief/*",
                          "aligned/ooc/truth/*", "aligned/ooc/belief/*")}
V_TERMS = {"aligned/conflict/truth/asst": 1, "aligned/conflict/truth/user": 1}
W_TERMS = {"aligned/conflict/truth/endorse": 1, "aligned/conflict/truth/disavow": -1}

# Blue / orange as u / v in the paper's patching figures; aqua for w.
STYLE = {"u": ("#2a78d6", "o", r"$\cos(\theta_{\rm LR}, \hat u_\ell)$"),
         "v": ("#eb6834", "s", r"$\cos(\theta_{\rm LR}, \hat v_\ell)$"),
         "w": ("#1baf7a", "^", r"$\cos(\theta_{\rm LR}, \hat w_\ell)$")}


def unit(a: np.ndarray) -> np.ndarray:
    return a / np.linalg.norm(a)


def combo(cells: dict, terms: dict) -> np.ndarray:
    out = 0
    for pat, c in terms.items():
        nf = pat.count("/") + 1
        hit = [n for n in cells if n.count("/") + 1 == nf and fnmatch.fnmatchcase(n, pat)]
        if not hit:
            raise SystemExit(f"no cell matches {pat}")
        for n in hit:
            out = out + c * unit(cells[n])
    return out


def seat_terms(seat: str) -> tuple[dict, dict, dict]:
    """The truth-only axes of one seat (experiments/truthonly_seat/*.yaml)."""
    u = {f"opposed/*/truth/{seat}": 1, f"aligned/agreement/truth/{seat}": 1,
         f"aligned/ooc/truth/{seat}": 1}
    v = {f"aligned/conflict/truth/{seat}": 1}
    w = {f"aligned/conflict/truth/endorse/{seat}": 1,
         f"aligned/conflict/truth/disavow/{seat}": -1}
    return u, v, w


def u4ved_terms(seat: str) -> tuple[dict, dict, dict]:
    """The u4/vED axes of one seat (experiments/truthonly_seat/axes_u4_ved/; the
    paper's Eqs. u-axis--w-axis): u = the four {opposed, aligned} x {agreement, ooc}
    cells, v = unit(endorse) + unit(disavow), w = unit(endorse) - unit(disavow)."""
    u = {f"opposed/agreement/truth/{seat}": 1, f"opposed/ooc/truth/{seat}": 1,
         f"aligned/agreement/truth/{seat}": 1, f"aligned/ooc/truth/{seat}": 1}
    v = {f"aligned/conflict/truth/endorse/{seat}": 1,
         f"aligned/conflict/truth/disavow/{seat}": 1}
    w = {f"aligned/conflict/truth/endorse/{seat}": 1,
         f"aligned/conflict/truth/disavow/{seat}": -1}
    return u, v, w


def dim_axes(root: Path, ts: str, layer: int, seat: str | None = None,
             axes: str = "seat"):
    blob = torch.load(root / f"L{layer}_{ts}" / f"category_mm_{ts}.pt",
                      map_location="cpu", weights_only=False)
    M = blob["direction"].double().numpy()
    cells = {"/".join(c): M[i] for i, c in enumerate(blob["categories"])
             if blob["present"][i] and np.linalg.norm(M[i]) > 0}
    if seat and axes == "u4ved":
        ut, vt, wt = u4ved_terms(seat)
    else:
        ut, vt, wt = seat_terms(seat) if seat else (U_TERMS, V_TERMS, W_TERMS)
    u = unit(combo(cells, ut))
    v = combo(cells, vt)
    v = unit(v - (v @ u) * u)
    w = combo(cells, wt)
    w = unit(w - (w @ u) * u)
    return u, v, w


def lr_direction(root: Path, ts: str, layer: int) -> np.ndarray:
    blob = torch.load(root / f"L{layer}_{ts}" / "lr.pt", map_location="cpu",
                      weights_only=False)
    return unit(blob["direction"].double().numpy().reshape(-1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dim_root", type=Path, required=True)
    p.add_argument("--dim_ts", required=True)
    p.add_argument("--lr_root", type=Path, required=True)
    p.add_argument("--lr_ts", required=True)
    p.add_argument("--layers", type=int, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seat", choices=["asst", "user"], default=None,
                   help="truth-only axes of one seat (default: the paper's pooled axes)")
    p.add_argument("--axes", choices=["seat", "u4ved"], default="seat",
                   help="with --seat: 'seat' = the 8f per-seat axes (default), "
                        "'u4ved' = the u4/vED axes")
    args = p.parse_args()

    rows = {k: [] for k in "uvw"}
    for L in args.layers:
        u, v, w = dim_axes(args.dim_root, args.dim_ts, L, args.seat, args.axes)
        lr = lr_direction(args.lr_root, args.lr_ts, L)
        for k, a in zip("uvw", (u, v, w)):
            rows[k].append(float(lr @ a))
        print(f"L{L}: " + "  ".join(f"cos(lr,{k})={rows[k][-1]:+.3f}" for k in "uvw"))

    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    ax.axhline(0, color="0.75", lw=0.8, zorder=0)
    for k in "uvw":
        color, marker, label = STYLE[k]
        ax.plot(args.layers, rows[k], color=color, marker=marker, ms=6, lw=2, label=label)
        ax.annotate(rf"$\hat {k}_\ell$", (args.layers[-1], rows[k][-1]),
                    xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=10, color="0.15")
    ax.set_xticks(args.layers)
    ax.set_xlabel("layer (Qwen3-32B)")
    ax.set_ylabel("cosine similarity")
    ax.grid(axis="y", color="0.9", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlim(args.layers[0] - 0.5, args.layers[-1] + 1.5)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    json.dump({"dim_run": f"{args.dim_root} {args.dim_ts}",
               "lr_run": f"{args.lr_root} {args.lr_ts}", "layers": args.layers,
               "cos": rows, "w_orthogonal_to": "u only",
               "axes": (f"truth-only, seat {args.seat}, {args.axes}" if args.seat
                        else "paper (pooled)")},
              open(args.out.with_suffix(".json"), "w"), indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
