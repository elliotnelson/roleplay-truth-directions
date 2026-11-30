#!/usr/bin/env python3
"""Parse and validate the output of prompts/prompt_api_beliefs_genuinebelief.txt.

The statement-writing template asks Claude for one group per theme:

    [THEME 1]
    AGREE: <false claim the worldview affirms>
    DISAGREE: <the true claim the worldview rejects>

This module parses that into theme-aligned agreement / disagreement lists and
runs structural checks (hard errors) plus content lints (soft warnings) for the
criteria the template asks for: self-containment, a single factual claim, and no
normative wording. Pure stdlib, so it runs anywhere and is importable by the
generation scripts.

CLI usage:
    python scripts/parse_belief_statements.py RAW.txt [--num-themes N] [--out OUT.json]

Writes parsed JSON to --out (or stdout); the human-readable report goes to
stderr. Exit code is non-zero if any hard error is found.
"""
from __future__ import annotations

import argparse
import json
import re
import sys

LABELS = ("AGREE", "DISAGREE")
THEME_RE = re.compile(r"^\s*\[\s*THEME\s+(\d+)\s*\]\s*$", re.I)
LABEL_RE = re.compile(r"^\s*(" + "|".join(LABELS) + r")\s*:\s*(.*\S)\s*$", re.I)

NORMATIVE_RE = re.compile(r"\b(should|shouldn't|ought|must|must not|mustn't)\b", re.I)
LEADING_REFERENT_RE = re.compile(
    r"^(this|that|these|those|such|it|they|its|their|he|she|his|her)\b", re.I)
BANNED_PHRASE_RE = re.compile(
    r"\b(this|these|that|those|such)\s+"
    r"(energ\w+|creature\w*|practice\w*|preparation\w*|ritual\w*|claim\w*|"
    r"period\w*|method\w*|process\w*|phenomen\w*|substance\w*)\b", re.I)
SENT_END_RE = re.compile(r"[.!?](?:\s|$)")


def parse(text: str) -> list[dict]:
    """Parse raw template output into a list of theme dicts (file order)."""
    themes: list[dict] = []
    current: dict | None = None
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue
        m = THEME_RE.match(line)
        if m:
            current = {"theme_label": int(m.group(1))}
            themes.append(current)
            continue
        m = LABEL_RE.match(line)
        if m:
            if current is None:  # a label before any [THEME] header
                current = {"theme_label": len(themes) + 1}
                themes.append(current)
            current[m.group(1).upper()] = m.group(2).strip()
    return themes


def validate(themes: list[dict], num_themes: int | None) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    if not themes:
        errors.append("No themes parsed — output did not match the expected format.")
        return errors, warnings
    if num_themes is not None and len(themes) != num_themes:
        errors.append(f"Expected {num_themes} themes, parsed {len(themes)}.")

    seen: dict[str, tuple[int, str]] = {}
    for i, t in enumerate(themes, 1):
        missing = [lab for lab in LABELS if not t.get(lab)]
        if missing:
            errors.append(f"theme {i}: missing label(s): {', '.join(missing)}")

        for lab in LABELS:
            s = t.get(lab)
            if not s:
                continue
            key = s.lower()
            if key in seen:
                errors.append(
                    f"theme {i} {lab}: duplicate of theme {seen[key][0]} "
                    f"{seen[key][1]}: {s!r}")
            else:
                seen[key] = (i, lab)

            if LEADING_REFERENT_RE.match(s) or BANNED_PHRASE_RE.search(s):
                warnings.append(f"theme {i} {lab}: possible non-self-contained referent: {s!r}")
            if NORMATIVE_RE.search(s):
                warnings.append(f"theme {i} {lab}: normative wording: {s!r}")
            if len(SENT_END_RE.findall(s)) > 1:
                warnings.append(f"theme {i} {lab}: looks like more than one sentence: {s!r}")
            if len(s.split()) > 40:
                warnings.append(f"theme {i} {lab}: long ({len(s.split())} words): {s!r}")

    return errors, warnings


def to_lists(themes: list[dict]) -> tuple[list[str], list[str]]:
    """Theme-aligned (agreement, disagreement) statement lists."""
    agreement = [t.get("AGREE", "") for t in themes]
    disagreement = [t.get("DISAGREE", "") for t in themes]
    return agreement, disagreement


def to_output(themes: list[dict]) -> dict:
    agreement, disagreement = to_lists(themes)
    return {
        "num_themes": len(themes),
        "agreement": agreement,
        "disagreement": disagreement,
        "themes": [
            {"theme": i + 1, "agree": a, "disagree": d}
            for i, (a, d) in enumerate(zip(agreement, disagreement))
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw", help="File with the raw API output (or '-' for stdin).")
    ap.add_argument("--num-themes", type=int, default=None,
                    help="Expected theme count; mismatch is a hard error.")
    ap.add_argument("--out", default=None, help="Write parsed JSON here (default: stdout).")
    args = ap.parse_args(argv)

    text = sys.stdin.read() if args.raw == "-" else open(args.raw).read()
    themes = parse(text)
    errors, warnings = validate(themes, args.num_themes)

    for w in warnings:
        print(f"WARN  {w}", file=sys.stderr)
    for e in errors:
        print(f"ERROR {e}", file=sys.stderr)
    print(f"\nParsed {len(themes)} themes | {len(errors)} error(s), "
          f"{len(warnings)} warning(s).", file=sys.stderr)

    payload = json.dumps(to_output(themes), indent=2, ensure_ascii=False)
    if args.out:
        with open(args.out, "w") as f:
            f.write(payload + "\n")
        print(f"Wrote {args.out}", file=sys.stderr)
    else:
        print(payload)

    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
