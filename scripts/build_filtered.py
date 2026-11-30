"""Build a belief-filtered copy of a truth dataset by dropping contested pairs.

Reads the contested-statements file produced by scripts/filter_bao.py and the
original dataset, and writes a new dataset with the contested entries removed.

Statements come in affirmative/negative pairs (same `source` and trailing
`source_id` index, opposite polarity); the negation flips the truth label, so
each pair is exactly one true + one false statement. To keep the remaining
true/false counts balanced we always remove *both* members of a pair together.

By default a pair is removed only when BOTH of its polarities were flagged as
contested (--min-flagged-polarities 2). This is the high-confidence set: the
classifier independently flagged the statement and its negation. Pass
--min-flagged-polarities 1 to also remove pairs where only a single polarity
was flagged.

Example:

    python scripts/build_filtered.py \\
        --contested datasets/curated/truth_bao_contested.json \\
        --input datasets/curated/truth_bao.json \\
        --output datasets/curated/truth_bao_filtered.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path


def pair_key(entry: dict) -> str:
    """A key shared by the affirmative and negative members of a pair.

    Drops the polarity token from `source_id` (e.g. "facts:affirmative:236" and
    "facts:negative:236" both map to "facts:236").
    """
    return entry["source_id"].replace(f":{entry['polarity']}:", ":")


def summarize_sources(pairs: list[dict]) -> list[dict]:
    """Recompute the per-source counts in the same shape as the input file."""
    by_source: dict[str, dict] = {}
    order: list[str] = []
    for p in pairs:
        s = p["source"]
        if s not in by_source:
            by_source[s] = {"name": s, "n_entries": 0, "n_affirmative": 0,
                            "n_negative": 0, "n_true": 0, "n_false": 0}
            order.append(s)
        rec = by_source[s]
        rec["n_entries"] += 1
        rec["n_affirmative"] += p["polarity"] == "affirmative"
        rec["n_negative"] += p["polarity"] == "negative"
        rec["n_true"] += p["label"] == 1
        rec["n_false"] += p["label"] == 0
    return [by_source[s] for s in order]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--contested",
                   default="datasets/curated/truth_bao_contested.json",
                   help="Contested-statements JSON from scripts/filter_bao.py.")
    p.add_argument("--input", default="datasets/curated/truth_bao.json",
                   help="Original dataset JSON.")
    p.add_argument("--output", default="datasets/curated/truth_bao_filtered.json",
                   help="Where to write the filtered dataset.")
    p.add_argument("--min-flagged-polarities", type=int, choices=[1, 2], default=2,
                   help="Remove a pair when at least this many of its polarities "
                        "were flagged contested (default: 2 = both).")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    contested = json.loads(Path(args.contested).read_text())["contested"]
    data = json.loads(Path(args.input).read_text())
    pairs = data["pairs"]

    # Which polarities were flagged for each contested pair-key.
    flagged: dict[str, set[str]] = defaultdict(set)
    for e in contested:
        flagged[pair_key(e)].add(e["polarity"])

    remove_keys = {
        k for k, pols in flagged.items()
        if len(pols) >= args.min_flagged_polarities
    }

    kept = [p for p in pairs if pair_key(p) not in remove_keys]
    removed = [p for p in pairs if pair_key(p) in remove_keys]

    out = dict(data)
    out["pairs"] = kept
    out["n_entries"] = len(kept)
    out["sources"] = summarize_sources(kept)
    out["filter"] = {
        "filtered_from": args.input,
        "contested_file": args.contested,
        "min_flagged_polarities": args.min_flagged_polarities,
        "n_pairs_removed": len(remove_keys),
        "n_entries_removed": len(removed),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))

    # ---- Report ------------------------------------------------------------
    facts_before = [p for p in pairs if p["source"] == "facts"]
    facts_after = [p for p in kept if p["source"] == "facts"]
    t_before = sum(p["label"] == 1 for p in facts_before)
    f_before = sum(p["label"] == 0 for p in facts_before)
    t_after = sum(p["label"] == 1 for p in facts_after)
    f_after = sum(p["label"] == 0 for p in facts_after)

    n_flagged_keys = len(flagged)
    print(f"Contested pair-keys: {n_flagged_keys} "
          f"(both-polarity: {sum(len(v) == 2 for v in flagged.values())}, "
          f"single-polarity: {sum(len(v) == 1 for v in flagged.values())})")
    print(f"Removal threshold: >= {args.min_flagged_polarities} flagged "
          f"polarit{'ies' if args.min_flagged_polarities == 2 else 'y'} "
          f"-> {len(remove_keys)} pairs removed ({len(removed)} statements)")
    print()
    print(f"Total entries:  {len(pairs)} -> {len(kept)} "
          f"(removed {len(pairs) - len(kept)})")
    print(f"'facts' entries: {len(facts_before)} -> {len(facts_after)}")
    print(f"  true  (label=1): {t_before} -> {t_after}")
    print(f"  false (label=0): {f_before} -> {f_after}")
    print(f"  balanced: {t_after == f_after}")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
