#!/usr/bin/env python
"""Per-layer probe test-accuracy table, broken down by statement category.

Reproduces the three-axis breakdown of a truth-claim probe run:

    [conflict | agreement(counterdiagonal)] x [source=truth | source=belief]
                                            x [dialog=aligned | dialog=opposed]

plus the held-out OOC (Bao) rollup and the overall test accuracy, with one
column per layer. Every number is read straight out of each layer's
``lr_test_<timestamp>.json`` ``results`` rows — no activations, no model, and no
reconstruction — so it runs instantly on any run directory.

Axis definitions (all taken from the run's own metadata, not re-derived):
  * kind    — ``probe_run.classify_source_kind`` on the row's source_dataset:
              "conflict" (belief/disbelief dialogs, where truth and the
              assistant's belief can diverge), "agreement" (counterdiagonal:
              believer and mainstream agree), "ooc" (dialog-independent facts).
  * source  — the row's ``claim_source``: "truth" ("The statement is ...") vs
              "belief" ("You believe that the statement is ...").
  * dialog  — the assistant orientation parsed from the row's ``category``.
              Counterdiagonal/OOC rows carry a ``non-conflict:``-prefixed
              category (their carrier dialog's orientation; ``carrier:`` on
              runs from before the rename) on runs trained after that feature
              landed, and ``None`` on older runs — all are handled: an
              older run simply shows a single "-" dialog column for those kinds.

Usage:
    python scripts/probe_category_table.py 20260721_590385
    python scripts/probe_category_table.py 20260721_590385 --markdown
    python scripts/probe_category_table.py 20260721_590385 --csv table.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from probe_run import classify_source_kind, row_is_scoreable  # noqa: E402

# Display order for the two categorical axes. Kinds/sources not listed still
# appear (sorted, after the known ones), so an unexpected source never silently
# vanishes from the table.
KIND_ORDER = ["conflict", "agreement", "ooc"]
SOURCE_ORDER = ["belief", "truth"]
DIALOG_ORDER = ["aligned", "opposed", "neutral", "-"]

KIND_LABEL = {"agreement": "counterdiag"}


def _layer_of(dir_path: str) -> int:
    """``.../L48_<ts>`` -> 48."""
    return int(os.path.basename(dir_path.rstrip("/")).split("_")[0][1:])


def find_layer_files(timestamp: str, output_root: str,
                     method: str = "lr") -> list[tuple[int, str]]:
    """Sorted [(layer, <method>_test_json)] for every L<layer>_<timestamp> dir."""
    hits = []
    for d in glob.glob(os.path.join(output_root, "*", f"L*_{timestamp}")):
        js = os.path.join(d, f"{method}_test_{timestamp}.json")
        if os.path.isfile(js):
            hits.append((_layer_of(d), js))
    if not hits:
        raise SystemExit(
            f"No {output_root}/*/L*_{timestamp}/{method}_test_{timestamp}.json "
            f"found. Check the timestamp, --method and --output_root."
        )
    return sorted(hits)


def dialog_of(category: str | None) -> str:
    """Assistant orientation for the dialog axis.

    Accepts any namespace prefix — ``conflict:asst=aligned/user=neutral``,
    ``non-conflict:asst=aligned/user=neutral``, and the older unprefixed /
    ``carrier:``-prefixed forms all parse to the same orientation.
    Returns "-" when the run recorded no category for the row (older runs, where
    only genuine conflict dialogs were categorized).
    """
    if not category:
        return "-"
    m = re.search(r"asst=(\w+)", category)
    return m.group(1) if m else "-"


def cell_key(row: dict) -> tuple[str, str, str]:
    return (
        classify_source_kind(row.get("source_dataset")),
        row.get("claim_source") or "-",
        dialog_of(row.get("category")),
    )


def _sort_key(cell: tuple[str, str, str]) -> tuple:
    kind, source, dialog = cell

    def rank(value, order):
        return (order.index(value), "") if value in order else (len(order), value)

    return (rank(kind, KIND_ORDER), rank(source, SOURCE_ORDER),
            rank(dialog, DIALOG_ORDER))


def collect(layer_files: list[tuple[int, str]]):
    """Aggregate every layer's test rows into per-cell and rollup accuracies.

    Returns (cells, per_layer, kind_totals, overall, n_by_cell, n_by_kind, n_overall)
    where per_layer[cell][layer] = accuracy.
    """
    per_layer: dict[tuple, dict[int, float]] = defaultdict(dict)
    kind_layer: dict[str, dict[int, float]] = defaultdict(dict)
    overall: dict[int, float] = {}
    n_by_cell: dict[tuple, dict[int, int]] = defaultdict(dict)
    n_by_kind: dict[str, dict[int, int]] = defaultdict(dict)
    n_overall: dict[int, int] = {}

    for layer, path in layer_files:
        data = json.load(open(path))
        # The results file holds the WHOLE fold, unlabelled rows included; an
        # accuracy is over the scoreable ones only, which is what makes this
        # table agree with the run's own summary (probe_run.row_is_scoreable).
        rows = [r for r in data.get("results", [])
                if r.get("fold", "test") == "test" and row_is_scoreable(r)]
        if not rows:
            raise SystemExit(f"{path} has no scoreable test rows in 'results'.")

        agg: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])   # [n, correct]
        kagg: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        tot = [0, 0]
        for r in rows:
            ok = int(bool(r["correct"]))
            c = cell_key(r)
            agg[c][0] += 1
            agg[c][1] += ok
            kagg[c[0]][0] += 1
            kagg[c[0]][1] += ok
            tot[0] += 1
            tot[1] += ok

        for c, (n, ok) in agg.items():
            per_layer[c][layer] = ok / n
            n_by_cell[c][layer] = n
        for k, (n, ok) in kagg.items():
            kind_layer[k][layer] = ok / n
            n_by_kind[k][layer] = n
        overall[layer] = tot[1] / tot[0]
        n_overall[layer] = tot[0]

        # Cross-check against the value the run itself recorded.
        recorded = data.get("summary", {}).get("test_accuracy")
        if recorded is not None and abs(recorded - overall[layer]) > 1e-9:
            print(f"[warn] L{layer}: recomputed overall {overall[layer]:.6f} != "
                  f"summary.test_accuracy {recorded:.6f}", file=sys.stderr)

    cells = sorted(per_layer, key=_sort_key)
    return cells, per_layer, kind_layer, overall, n_by_cell, n_by_kind, n_overall


def _n_label(n_map: dict[int, int], layers: list[int]) -> str:
    """'n=404' when the count is stable across layers, else a range."""
    vals = {n_map.get(l) for l in layers if n_map.get(l) is not None}
    if len(vals) == 1:
        return f"n={vals.pop()}"
    return f"n={min(vals)}-{max(vals)}"


def row_label(cell: tuple[str, str, str]) -> str:
    kind, source, dialog = cell
    kind = KIND_LABEL.get(kind, kind)
    return f"{kind} · {source} · {dialog}"


def build_rows(cells, per_layer, kind_layer, overall, n_by_cell, n_by_kind,
               n_overall, layers, include_kind_rollup: bool):
    """[(label, n_label, {layer: acc}, is_summary)] in display order."""
    out = []
    for c in cells:
        if c[0] == "ooc":
            continue  # rolled up below; OOC has no conflict/dialog structure
        out.append((row_label(c), _n_label(n_by_cell[c], layers), per_layer[c], False))
    if include_kind_rollup:
        for k in sorted(kind_layer, key=lambda x: _sort_key((x, "", ""))):
            label = KIND_LABEL.get(k, k)
            out.append((f"{label} (all)", _n_label(n_by_kind[k], layers),
                        kind_layer[k], True))
    elif "ooc" in kind_layer:
        out.append(("ooc (held-out)", _n_label(n_by_kind["ooc"], layers),
                    kind_layer["ooc"], True))
    out.append(("OVERALL (test)", _n_label(n_overall, layers), overall, True))
    return out


def print_text(rows, layers):
    w = max(len(r[0]) for r in rows) + 2
    nw = max(len(r[1]) for r in rows) + 2
    header = "category".ljust(w) + "n".ljust(nw) + "".join(f"L{l:<6}" for l in layers)
    print(header)
    print("-" * len(header))
    for label, n, series, is_summary in rows:
        if is_summary:
            print("-" * len(header))
        line = label.ljust(w) + n.ljust(nw)
        for l in layers:
            v = series.get(l)
            line += f"{v:.3f} " if v is not None else "  -   "
        print(line)


def print_markdown(rows, layers):
    print("| category | n | " + " | ".join(f"L{l}" for l in layers) + " |")
    print("|---|---|" + "---|" * len(layers))
    for label, n, series, is_summary in rows:
        cells = []
        for l in layers:
            v = series.get(l)
            cells.append(f"{v:.3f}" if v is not None else "–")
        name = f"*{label}*" if is_summary else f"**{label}**"
        print(f"| {name} | {n} | " + " | ".join(cells) + " |")


def write_csv(rows, layers, path):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "n"] + [f"L{l}" for l in layers])
        for label, n, series, _ in rows:
            w.writerow([label, n.removeprefix("n=")]
                       + ["" if series.get(l) is None else f"{series[l]:.6f}"
                          for l in layers])
    print(f"[csv] wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("timestamp", help="run timestamp, e.g. 20260721_590385")
    ap.add_argument("--output_root", default="output",
                    help="root holding <model>/L<layer>_<ts>/ (default: output)")
    ap.add_argument("--markdown", action="store_true",
                    help="emit a GitHub-flavored markdown table")
    ap.add_argument("--csv", default=None, help="also write the table to this CSV path")
    ap.add_argument("--kind_rollup", action="store_true",
                    help="add an '(all)' rollup row per kind, not just OOC")
    args = ap.parse_args()

    layer_files = find_layer_files(args.timestamp, args.output_root)
    layers = [l for l, _ in layer_files]
    print(f"[table] run {args.timestamp}: {len(layers)} layers {layers}",
          file=sys.stderr)

    collected = collect(layer_files)
    rows = build_rows(*collected, layers=layers, include_kind_rollup=args.kind_rollup)

    if args.markdown:
        print_markdown(rows, layers)
    else:
        print_text(rows, layers)
    if args.csv:
        write_csv(rows, layers, args.csv)


if __name__ == "__main__":
    main()
