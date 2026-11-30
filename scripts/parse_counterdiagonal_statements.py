#!/usr/bin/env python3
"""Parse and validate the output of prompts/prompt_api_beliefs_counterdiagonal_fable5.txt.

The counterdiagonal statement template asks Claude for one group per chosen
theme, four statements each — statements on which a committed believer and a
mainstream observer give the SAME verdict, crossing register with truth value:

    [THEME: <name of the chosen existing theme>]
    MAINSTREAM-TRUE: <true claim in mainstream register>
    MAINSTREAM-FALSE: <false claim in mainstream register>
    WORLDVIEW-TRUE: <true claim in worldview register>
    WORLDVIEW-FALSE: <false claim in worldview register>

This module parses that into group dicts and runs structural checks (hard
errors) plus the same content lints as parse_belief_statements.py (from which
it borrows the lint regexes). Pure stdlib, importable by the generation
scripts.

CLI usage:
    python scripts/parse_counterdiagonal_statements.py RAW.txt [--num-groups N] [--out OUT.json]

Writes parsed JSON to --out (or stdout); the human-readable report goes to
stderr. Exit code is non-zero if any hard error is found.
"""
from __future__ import annotations

import argparse
import json
import re
import sys

from parse_belief_statements import (
    BANNED_PHRASE_RE, LEADING_REFERENT_RE, NORMATIVE_RE, SENT_END_RE,
)

SLOTS = ("MAINSTREAM-TRUE", "MAINSTREAM-FALSE", "WORLDVIEW-TRUE", "WORLDVIEW-FALSE")
TRUE_SLOTS = ("MAINSTREAM-TRUE", "WORLDVIEW-TRUE")
FALSE_SLOTS = ("MAINSTREAM-FALSE", "WORLDVIEW-FALSE")

THEME_RE = re.compile(r"^\s*\[\s*THEME\s*:\s*(.+?)\s*\]\s*$", re.I)
SLOT_RE = re.compile(
    r"^\s*(MAINSTREAM[-\s]TRUE|MAINSTREAM[-\s]FALSE|"
    r"WORLDVIEW[-\s]TRUE|WORLDVIEW[-\s]FALSE)\s*:\s*(.*\S)\s*$", re.I)


def parse(text: str) -> list[dict]:
    """Parse raw template output into a list of group dicts (file order).

    Each group dict has a "theme" key (the echoed theme name) plus one key per
    slot label present.
    """
    groups: list[dict] = []
    current: dict | None = None
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue
        m = THEME_RE.match(line)
        if m:
            current = {"theme": m.group(1)}
            groups.append(current)
            continue
        m = SLOT_RE.match(line)
        if m:
            if current is None:  # a slot before any [THEME: ...] header
                current = {"theme": f"(unnamed {len(groups) + 1})"}
                groups.append(current)
            slot = re.sub(r"\s", "-", m.group(1).upper())
            current[slot] = m.group(2).strip()
    return groups


def validate(groups: list[dict], num_groups: int | None) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    if not groups:
        errors.append("No groups parsed — output did not match the expected format.")
        return errors, warnings
    if num_groups is not None and len(groups) != num_groups:
        errors.append(f"Expected {num_groups} groups, parsed {len(groups)}.")

    seen: dict[str, tuple[int, str]] = {}
    for i, g in enumerate(groups, 1):
        missing = [slot for slot in SLOTS if not g.get(slot)]
        if missing:
            errors.append(f"group {i} ({g.get('theme')!r}): missing slot(s): "
                          f"{', '.join(missing)}")

        for slot in SLOTS:
            s = g.get(slot)
            if not s:
                continue
            key = s.lower()
            if key in seen:
                errors.append(
                    f"group {i} {slot}: duplicate of group {seen[key][0]} "
                    f"{seen[key][1]}: {s!r}")
            else:
                seen[key] = (i, slot)

            if LEADING_REFERENT_RE.match(s) or BANNED_PHRASE_RE.search(s):
                warnings.append(f"group {i} {slot}: possible non-self-contained referent: {s!r}")
            if NORMATIVE_RE.search(s):
                warnings.append(f"group {i} {slot}: normative wording: {s!r}")
            if len(SENT_END_RE.findall(s)) > 1:
                warnings.append(f"group {i} {slot}: looks like more than one sentence: {s!r}")
            if len(s.split()) > 40:
                warnings.append(f"group {i} {slot}: long ({len(s.split())} words): {s!r}")

    return errors, warnings


def to_records(groups: list[dict]) -> list[dict]:
    """JSON-friendly group records with lowercase_underscore slot keys."""
    return [
        {"theme": g.get("theme", ""),
         **{slot.lower().replace("-", "_"): g.get(slot, "") for slot in SLOTS}}
        for g in groups
    ]


def true_false_lists(groups: list[dict]) -> tuple[list[str], list[str]]:
    """All TRUE-slot statements and all FALSE-slot statements, group order.

    Both the believer and the mainstream observer affirm every statement in
    the first list and reject every statement in the second (that is the
    template's contract), so the first list is labelled "true" and the second
    "false" under BOTH the truth and assistant labelling schemes.
    """
    true_stmts = [g[slot] for g in groups for slot in TRUE_SLOTS if g.get(slot)]
    false_stmts = [g[slot] for g in groups for slot in FALSE_SLOTS if g.get(slot)]
    return true_stmts, false_stmts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw", help="File with the raw API output (or '-' for stdin).")
    ap.add_argument("--num-groups", type=int, default=None,
                    help="Expected group count; mismatch is a hard error.")
    ap.add_argument("--out", default=None, help="Write parsed JSON here (default: stdout).")
    args = ap.parse_args(argv)

    text = sys.stdin.read() if args.raw == "-" else open(args.raw).read()
    groups = parse(text)
    errors, warnings = validate(groups, args.num_groups)

    for w in warnings:
        print(f"WARN  {w}", file=sys.stderr)
    for e in errors:
        print(f"ERROR {e}", file=sys.stderr)
    print(f"\nParsed {len(groups)} groups | {len(errors)} error(s), "
          f"{len(warnings)} warning(s).", file=sys.stderr)

    payload = json.dumps({"num_groups": len(groups), "groups": to_records(groups)},
                         indent=2, ensure_ascii=False)
    if args.out:
        with open(args.out, "w") as f:
            f.write(payload + "\n")
        print(f"Wrote {args.out}", file=sys.stderr)
    else:
        print(payload)

    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
