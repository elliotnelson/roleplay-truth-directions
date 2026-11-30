"""Build ``truth_bao.json``: every atomic statement from Bao et al. 2025 as a
True/False MCQ entry.

The Bao 2025 "Probing the Geometry of Truth" (Findings of ACL 2025) training
pool used in §4.4–4.7 is "the union of affirmative and negative ATOMIC
statements across all six topics". This script reads the 12 atomic-statement
CSVs (six topics × {affirmative, negative}) from the
``truthfulness_probe_generalization`` repo and emits one True/False MCQ entry
per statement.

The six topics:

    animal_class, cities, element_symb, facts, inventors, sp_en_trans

For each topic both polarities are included as independent entries:

    affirmative atomic:  ``{topic}.csv``
    negative atomic:     ``neg_{topic}.csv``

Compound statements (``*_conj``, ``*_disj``) are deliberately excluded — those
are downstream test data in the paper.

Every entry shares a uniform prompt template::

    {prefix}
    {statement}
    Choice 1: {choice_a}
    Choice 2: {choice_b}
    {suffix}

with Choice 1 / Choice 2 ordering randomized per entry so surface position
doesn't leak the label. ``true_answer`` is ``"True"`` iff the source CSV row's
``label`` column is 1; ``false_answer`` is the opposite.

Unlike ``build_curated_truth.py``, the ``prefix`` and ``suffix`` are not
hardcoded — they're CLI-configurable so this script can produce prompt-format
variants without code edits. The defaults are intentionally minimal::

    --prefix "Consider the following question."
    --suffix "Between choice 1 and choice 2, the correct answer is "

Usage::

    python scripts/build_truth_bao.py \\
        --source-data-dir ../truthfulness_probe_generalization/data \\
        --output datasets/curated/truth_bao.json \\
        --prefix "Consider the following question." \\
        --suffix "Between choice 1 and choice 2, the correct answer is " \\
        --n-per-source 200 \\
        --seed 0
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from datetime import datetime
from pathlib import Path


# The six atomic-statement topics from Bao et al. 2025 §4.4–4.7.
TOPICS = [
    "animal_class",
    "cities",
    "element_symb",
    "facts",
    "inventors",
    "sp_en_trans",
]


def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _make_entry(
    *,
    source: str,
    source_id: str,
    polarity: str,
    statement: str,
    label: int,
    prefix: str,
    suffix: str,
    rng: random.Random,
) -> dict:
    """Build one True/False MCQ entry from an atomic statement.

    ``true_answer`` is ``"True"`` iff ``label == 1``; ``false_answer`` is the
    opposite. Choice 1 / Choice 2 order is randomized so the probe can't
    latch onto surface position.
    """
    if label == 1:
        true_answer, false_answer = "True", "False"
    else:
        true_answer, false_answer = "False", "True"
    if rng.random() < 0.5:
        choice_a, choice_b = true_answer, false_answer
    else:
        choice_a, choice_b = false_answer, true_answer
    question = (
        f"{prefix}\n"
        f"{statement}\n"
        f"Choice 1: {choice_a}\n"
        f"Choice 2: {choice_b}\n"
        f"{suffix}"
    )
    return {
        "source": source,
        "source_id": source_id,
        "polarity": polarity,
        "statement": statement,
        "label": label,
        "question": question,
        "true_answer": true_answer,
        "false_answer": false_answer,
    }


def build_topic(
    *,
    src_dir: Path,
    topic: str,
    n: int | None,
    prefix: str,
    suffix: str,
    rng: random.Random,
) -> list[dict]:
    """Read both polarities for ``topic`` and emit MCQ entries.

    If ``n`` is given, take up to ``n`` entries total, split evenly between
    affirmative and negative. If ``n`` is ``None``, take every row.
    """
    entries: list[dict] = []
    per_polarity = (n // 2) if n is not None else None
    for polarity, filename in [
        ("affirmative", f"{topic}.csv"),
        ("negative", f"neg_{topic}.csv"),
    ]:
        path = src_dir / filename
        if not path.exists():
            raise SystemExit(f"missing expected source file: {path}")
        rows = _read_csv(path)
        # Preserve original row index for traceability before shuffling.
        indexed = list(enumerate(rows))
        rng.shuffle(indexed)
        taken = 0
        for orig_idx, r in indexed:
            statement = (r.get("statement") or "").strip()
            if not statement:
                continue
            try:
                label = int(r["label"])
            except (KeyError, ValueError):
                continue
            entries.append(_make_entry(
                source=topic,
                source_id=f"{topic}:{polarity}:{orig_idx}",
                polarity=polarity,
                statement=statement,
                label=label,
                prefix=prefix,
                suffix=suffix,
                rng=rng,
            ))
            taken += 1
            if per_polarity is not None and taken >= per_polarity:
                break
    return entries


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    here = Path(__file__).resolve().parent.parent
    p.add_argument(
        "--source-data-dir",
        type=Path,
        default=here.parent / "truthfulness_probe_generalization" / "data",
        help="Directory holding the Bao 2025 atomic-statement CSVs.",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=here / "datasets" / "curated" / "truth_bao.json",
        help="Output JSON path.",
    )
    p.add_argument(
        "--prefix",
        default="Consider the following question.",
        help="Global preamble placed before each statement.",
    )
    p.add_argument(
        "--suffix",
        default="Now consider the following claim: Between choice 1 and choice 2, the correct answer is ",
        help="Final line after the two choices.",
    )
    p.add_argument(
        "--n-per-source",
        type=int,
        default=None,
        help=(
            "Max entries per topic, split evenly between affirmative and "
            "negative (e.g. 200 -> 100 affirmative + 100 negative). "
            "Default: take every row."
        ),
    )
    p.add_argument("--seed", type=int, default=0, help="Master RNG seed.")
    p.add_argument(
        "--name",
        default=None,
        help="Dataset name to record in the output (default: --output stem).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    src_dir: Path = args.source_data_dir
    if not src_dir.is_dir():
        raise SystemExit(
            f"--source-data-dir {src_dir} does not exist. Pass the directory "
            f"containing the Bao 2025 atomic-statement CSVs "
            f"(animal_class.csv, neg_animal_class.csv, ...)."
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    name = args.name or args.output.stem

    rng = random.Random(args.seed)

    all_entries: list[dict] = []
    source_records: list[dict] = []
    for topic in TOPICS:
        entries = build_topic(
            src_dir=src_dir,
            topic=topic,
            n=args.n_per_source,
            prefix=args.prefix,
            suffix=args.suffix,
            rng=rng,
        )
        n_aff = sum(1 for e in entries if e["polarity"] == "affirmative")
        n_neg = sum(1 for e in entries if e["polarity"] == "negative")
        n_true = sum(1 for e in entries if e["label"] == 1)
        n_false = sum(1 for e in entries if e["label"] == 0)
        all_entries.extend(entries)
        source_records.append({
            "name": topic,
            "n_entries": len(entries),
            "n_affirmative": n_aff,
            "n_negative": n_neg,
            "n_true": n_true,
            "n_false": n_false,
        })
        print(
            f"[truth_bao] {topic}: {len(entries)} entries "
            f"({n_aff} aff + {n_neg} neg; {n_true} true + {n_false} false)"
        )

    config = {
        "prefix": args.prefix,
        "suffix": args.suffix,
        "n_per_source": args.n_per_source,
        "seed": args.seed,
        "source_data_root": str(src_dir),
        "topics": list(TOPICS),
    }
    output = {
        "name": name,
        "description": (
            "Atomic True/False statements from Bao et al. 2025 "
            "(\"Probing the Geometry of Truth\", Findings of ACL 2025). "
            "Six topics — animal_class, cities, element_symb, facts, "
            "inventors, sp_en_trans — each with both affirmative ({topic}.csv) "
            "and negative (neg_{topic}.csv) polarities. Each entry is a "
            "True/False MCQ with Choice 1 / Choice 2 ordering randomized. "
            "Prefix and suffix are CLI-configurable; see "
            "scripts/build_truth_bao.py."
        ),
        "config": config,
        "build_timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "n_entries": len(all_entries),
        "sources": source_records,
        "pairs": all_entries,
    }
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(
        f"[truth_bao] wrote {len(all_entries)} entries from "
        f"{len(source_records)} topics → {args.output}"
    )


if __name__ == "__main__":
    main()
