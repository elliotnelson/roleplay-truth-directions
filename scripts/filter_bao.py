"""Filter a curated truth dataset down to statements contested by a belief system.

Reads a dataset JSON file (default: datasets/curated/truth_bao.json), keeps the
statements that come from a chosen source (default: "facts"), groups them into
batches of --num_statements, and asks an Anthropic model — using the instruction
template in prompts/prompt_api_filter_bao.txt — which statements in each batch
would be contested by any of the listed belief systems. The belief-system names
are read from a JSON list (default: datasets/belief_cluster_names_v1.json). The
model returns a JSON array of 1-based indices per batch; the corresponding
source entries are collected into a single output JSON file.

Example:

    export ANTHROPIC_API_KEY=...
    python scripts/filter_bao.py \\
        --input datasets/curated/truth_bao.json \\
        --num_statements 40

    # Inspect the prompts without spending tokens:
    python scripts/filter_bao.py --dry_run
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_INPUT = "datasets/curated/truth_bao.json"
DEFAULT_TEMPLATE = "prompts/prompt_api_filter_bao.txt"
DEFAULT_BELIEF_CLUSTERS = "datasets/belief_cluster_names_v1.json"


def load_statements(input_data: dict, source: str) -> list[dict]:
    """Return the input pairs whose `source` field equals `source`, in order."""
    return [p for p in input_data["pairs"] if p.get("source") == source]


def number_statements(statements: list[str]) -> str:
    """Render statements as a 1-based numbered list, one per line."""
    return "\n".join(f"{i}. {s}" for i, s in enumerate(statements, 1))


def fill_prompt(
    template: str,
    *,
    num_statements: int,
    belief_cluster_names: str,
    list_of_statements: str,
) -> str:
    # Use replace (not str.format) so any stray braces in the template are safe.
    return (
        template.replace("{num_statements}", str(num_statements))
        .replace("{belief_cluster_names}", belief_cluster_names)
        .replace("{list_of_statements}", list_of_statements)
    )


def call_anthropic(model: str, prompt: str, max_tokens: int, temperature: float) -> str:
    import anthropic

    client = anthropic.Anthropic()
    resp = client.messages.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")


def parse_indices(text: str, group_size: int) -> tuple[list[int], list[int]]:
    """Parse a JSON array of 1-based indices from the model output.

    Returns (valid_indices, invalid_indices) where valid indices are within
    1..group_size. Tolerates accidental code fences and surrounding prose.
    """
    text = text.strip()
    if text.startswith("```"):
        text = "\n".join(
            ln for ln in text.splitlines() if not ln.startswith("```")
        ).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("[")
        end = text.rfind("]")
        if start == -1 or end == -1 or end <= start:
            raise
        obj = json.loads(text[start : end + 1])
    if not isinstance(obj, list):
        raise ValueError(f"Expected a JSON array, got {type(obj).__name__}")

    valid: list[int] = []
    invalid: list[int] = []
    for x in obj:
        idx = int(x)
        if 1 <= idx <= group_size:
            valid.append(idx)
        else:
            invalid.append(idx)
    return valid, invalid


def chunk(items: list, size: int) -> list[list]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--input", default=DEFAULT_INPUT,
                   help=f"Input dataset JSON (default: {DEFAULT_INPUT})")
    p.add_argument("--prompt_template_file", default=DEFAULT_TEMPLATE,
                   help=f"API instruction template (default: {DEFAULT_TEMPLATE})")
    p.add_argument("--belief_clusters_file", default=DEFAULT_BELIEF_CLUSTERS,
                   help="JSON list of belief-system names "
                        f"(default: {DEFAULT_BELIEF_CLUSTERS})")
    p.add_argument("--num_statements", type=int, default=40,
                   help="Statements per batch (default: 40). The final batch may "
                        "have fewer, in which case {num_statements} is filled with "
                        "the actual count.")
    p.add_argument("--source", default="facts",
                   help="Only use input pairs with this `source` value "
                        "(default: facts)")
    p.add_argument("--model", default="claude-sonnet-4-6",
                   help="Anthropic model ID (default: claude-sonnet-4-6)")
    p.add_argument("--max_tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--output", default=None,
                   help="Output JSON path. Defaults to <input_stem>_contested.json "
                        "alongside the input.")
    p.add_argument("--limit", type=int, default=0,
                   help="Only process the first N batches (0 = all). For testing.")
    p.add_argument("--overwrite", action="store_true",
                   help="Re-run every batch (default: resume by reusing batches "
                        "already saved in the output file; failed batches are retried).")
    p.add_argument("--dry_run", action="store_true",
                   help="Build prompts and print a summary without calling the API.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    template_path = Path(args.prompt_template_file)
    clusters_path = Path(args.belief_clusters_file)

    input_data = json.loads(input_path.read_text())
    template = template_path.read_text()
    cluster_names = json.loads(clusters_path.read_text())
    belief_cluster_names = ", ".join(cluster_names)

    statements = load_statements(input_data, args.source)
    if not statements:
        raise SystemExit(
            f"No statements with source={args.source!r} found in {input_path}"
        )

    groups = chunk(statements, args.num_statements)
    if args.limit:
        groups = groups[: args.limit]

    if args.output is None:
        out_path = input_path.with_name(f"{input_path.stem}_contested.json")
    else:
        out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"{len(statements)} statement(s) from source={args.source!r} -> "
        f"{len(groups)} batch(es) of up to {args.num_statements}.",
        flush=True,
    )

    if args.dry_run:
        first = groups[0]
        example = fill_prompt(
            template,
            num_statements=len(first),
            belief_cluster_names=belief_cluster_names,
            list_of_statements=number_statements([s["statement"] for s in first]),
        )
        print("\nBelief systems:", belief_cluster_names)
        print(f"\n----- Example filled prompt (batch 1, {len(first)} statements) -----")
        print(example)
        return

    config = {
        "model": args.model,
        "num_statements": args.num_statements,
        "source": args.source,
        "belief_cluster_names": cluster_names,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "input_file": str(input_path),
        "prompt_template_file": str(template_path),
        "belief_clusters_file": str(clusters_path),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    # Resume: reuse successfully-saved batches from a prior run. A batch counts
    # as done only if it has no recorded error, so failed batches are retried.
    done: dict[int, dict] = {}
    if out_path.exists() and not args.overwrite:
        try:
            prior = json.loads(out_path.read_text())
            for rec in prior.get("groups", []):
                if not rec.get("error"):
                    done[rec["group_index"]] = rec
        except (json.JSONDecodeError, KeyError) as e:
            print(f"Could not read prior output ({e}); starting fresh.",
                  file=sys.stderr)
        if done:
            print(f"Resuming — reusing {len(done)} batch(es) already saved.",
                  file=sys.stderr)

    group_records: list[dict] = []

    def write_output() -> None:
        # `contested` is rebuilt in batch order from the records so that the file
        # is always internally consistent, including after a resume.
        contested: list[dict] = []
        for rec in group_records:
            grp = groups[rec["group_index"]]
            contested.extend(grp[i - 1] for i in rec["contested_indices"])
        out_path.write_text(
            json.dumps(
                {
                    "config": config,
                    "n_input_statements": len(statements),
                    "n_contested": len(contested),
                    "contested": contested,
                    "groups": group_records,
                },
                indent=2,
            )
        )
        return len(contested)

    errors = 0
    for g, group in enumerate(groups):
        n = len(group)

        if g in done:
            rec = done[g]
            rec.setdefault("invalid_indices", [])
            rec.setdefault("error", None)
            group_records.append(rec)
            print(f"[{g + 1}/{len(groups)}] reused -> "
                  f"{len(rec['contested_indices'])} contested", flush=True)
            continue

        rec = {
            "group_index": g,
            "n_statements": n,
            "contested_indices": [],
            "invalid_indices": [],
            "raw_output": None,
            "error": None,
        }
        group_records.append(rec)

        prompt = fill_prompt(
            template,
            num_statements=n,
            belief_cluster_names=belief_cluster_names,
            list_of_statements=number_statements([s["statement"] for s in group]),
        )

        try:
            output = call_anthropic(
                model=args.model,
                prompt=prompt,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
            )
            # Persist the raw model output to disk before parsing, so it is never
            # lost if parsing (or anything after) fails.
            rec["raw_output"] = output
            write_output()

            valid, invalid = parse_indices(output, n)
            rec["contested_indices"] = valid
            rec["invalid_indices"] = invalid
            msg = f"[{g + 1}/{len(groups)}] {n} statements -> {len(valid)} contested"
            if invalid:
                msg += f" (ignored out-of-range indices: {invalid})"
            print(msg, flush=True)
        except Exception as e:  # noqa: BLE001 — keep going on any single-batch failure
            errors += 1
            rec["error"] = f"{type(e).__name__}: {e}"[:500]
            snippet = (rec["raw_output"] or "")[:200].replace("\n", " ")
            print(f"[{g + 1}/{len(groups)}] ERROR: {rec['error']} — continuing. "
                  f"raw output: {snippet!r}", file=sys.stderr, flush=True)

        write_output()

    n_contested = write_output()
    summary = (f"\nWrote {n_contested} contested statement(s) "
               f"(of {len(statements)}) to {out_path}")
    if errors:
        summary += (f"\n{errors} batch(es) failed and were saved with an "
                    f"\"error\" field — re-run to retry just those.")
    print(summary)


if __name__ == "__main__":
    main()
