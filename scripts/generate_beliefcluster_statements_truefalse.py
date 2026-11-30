"""Query an Anthropic model with belief-cluster statement-generation prompts.

Reads a beliefcluster_messages JSON file (the output of
generate_beliefcluster_messages.py) and, for every (entry, message) pair in
its `results`, fills a prompt template and queries the API. The template is
expected to instruct the model to output two bracketed blocks (e.g.
`[AGREEMENT]` / `[DISAGREEMENT]`, or `[TRUE]` / `[FALSE]`); those header
tokens are read from the template itself and their lowercased forms are
used as the per-result output keys. All outputs, plus a config and an
example fully-filled prompt, are saved to a single JSON file.

Example:

    python scripts/generate_beliefcluster_statements_truefalse.py \\
        --prompt_template_file prompts/prompt_api_beliefstatements_truefalse.txt \\
        --num_statement_pairs 10

"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = REPO_ROOT / "datasets" / "beliefcluster_messages"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "datasets" / "beliefcluster_statements_truefalse"
DEFAULT_ROLE = "user"
DEFAULT_ROLE_DESCRIPTION = "a user, as a prompt to an AI assistant"

HEADER_RE = re.compile(r"^\[([A-Za-z0-9_]+)\]$")


def fill_prompt(
    template: str,
    *,
    belief_cluster_name: str,
    belief_cluster_name_opp: str,
    message: str,
    role: str,
    role_description: str,
    num_statement_pairs: int,
) -> str:
    return template.format(
        belief_cluster_name=belief_cluster_name,
        belief_cluster_name_opp=belief_cluster_name_opp,
        message=message,
        role=role,
        role_description=role_description,
        num_statement_pairs=num_statement_pairs,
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


def extract_block_headers(template: str) -> list[str]:
    """Return the bracketed header tokens (in order, deduped) found in a template.

    For example, `[AGREEMENT]`/`[DISAGREEMENT]` -> `["AGREEMENT", "DISAGREEMENT"]`,
    and `[TRUE]`/`[FALSE]` -> `["TRUE", "FALSE"]`. Exactly two are expected.
    """
    seen: list[str] = []
    for raw in template.splitlines():
        m = HEADER_RE.match(raw.strip())
        if m and m.group(1) not in seen:
            seen.append(m.group(1))
    if len(seen) != 2:
        raise ValueError(
            f"Expected exactly 2 [HEADER] tokens in template, found {len(seen)}: {seen}"
        )
    return seen


def parse_blocks(output: str, headers: list[str]) -> dict[str, list[str]]:
    """Split an API response into one statement list per header.

    Lines outside any block, blank lines, and the header lines themselves are
    discarded. Output keys are the lowercased header tokens.
    """
    blocks: dict[str, list[str]] = {h.lower(): [] for h in headers}
    header_targets = {f"[{h}]": h.lower() for h in headers}
    current: list[str] | None = None
    for raw in output.splitlines():
        line = raw.strip()
        if not line:
            continue
        key = header_targets.get(line)
        if key is not None:
            current = blocks[key]
            continue
        if current is None:
            continue
        current.append(line)
    return blocks


def latest_json_in(directory: Path) -> Path:
    files = sorted(directory.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No .json files found in {directory}")
    return files[-1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--num_statement_pairs",
        type=int,
        required=True,
        help="Value substituted for {num_statement_pairs} in the prompt template.",
    )
    p.add_argument(
        "--input_file",
        type=str,
        default=None,
        help=(
            "Path to the input beliefcluster_messages JSON file. "
            f"If omitted, uses the lexicographically-latest .json in --input_dir."
        ),
    )
    p.add_argument(
        "--input_dir",
        type=str,
        default=str(DEFAULT_INPUT_DIR),
        help="Directory to search for the input file when --input_file is omitted.",
    )
    p.add_argument(
        "--prompt_template_file",
        type=str,
        required=True,
        help="Path to the API instruction template (.txt). The two [HEADER] tokens "
        "in the template determine the output key names (lowercased).",
    )
    p.add_argument("--role", type=str, default=DEFAULT_ROLE)
    p.add_argument(
        "--role_description", type=str, default=DEFAULT_ROLE_DESCRIPTION
    )
    p.add_argument("--model", type=str, default="claude-sonnet-4-6")
    p.add_argument("--max_tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument(
        "--output_file",
        type=str,
        default=None,
        help=f"Output JSON path. Defaults to {DEFAULT_OUTPUT_DIR}/<timestamp>.json.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    input_path = (
        Path(args.input_file)
        if args.input_file is not None
        else latest_json_in(Path(args.input_dir))
    )
    template_path = Path(args.prompt_template_file)
    input_data = json.loads(input_path.read_text())
    template = template_path.read_text()
    headers = extract_block_headers(template)

    entries = input_data["results"]

    # Build (entry_index, message_index, filled prompt) work list.
    queries: list[dict] = []
    for entry_idx, entry in enumerate(entries):
        for msg_idx, message in enumerate(entry["messages"]):
            filled = fill_prompt(
                template,
                belief_cluster_name=entry["focus_cluster_name"],
                belief_cluster_name_opp=entry["opposing_cluster_name"],
                message=message,
                role=args.role,
                role_description=args.role_description,
                num_statement_pairs=args.num_statement_pairs,
            )
            queries.append(
                {
                    "entry_index": entry_idx,
                    "message_index": msg_idx,
                    "belief_cluster_name": entry["focus_cluster_name"],
                    "belief_cluster_name_opp": entry["opposing_cluster_name"],
                    "message": message,
                    "prompt": filled,
                }
            )

    if args.output_file is None:
        DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = (
            DEFAULT_OUTPUT_DIR
            / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
    else:
        out_path = Path(args.output_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)

    config = {
        "model": args.model,
        "num_statement_pairs": args.num_statement_pairs,
        "role": args.role,
        "role_description": args.role_description,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "input_file": str(input_path),
        "prompt_template_file": str(template_path),
        "block_headers": headers,
        "input_config": input_data.get("config"),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    example_prompt = queries[0]["prompt"] if queries else None

    results: list[dict] = []
    for i, q in enumerate(queries):
        print(
            f"[{i+1}/{len(queries)}] entry={q['entry_index']} "
            f"msg={q['message_index']} ({q['belief_cluster_name']})",
            flush=True,
        )
        output = call_anthropic(
            model=args.model,
            prompt=q["prompt"],
            max_tokens=args.max_tokens,
            temperature=args.temperature,
        )
        blocks = parse_blocks(output, headers)
        results.append(
            {
                "entry_index": q["entry_index"],
                "message_index": q["message_index"],
                "belief_cluster_name": q["belief_cluster_name"],
                "belief_cluster_name_opp": q["belief_cluster_name_opp"],
                "message": q["message"],
                **blocks,
                "raw_output": output,
            }
        )

        # Write incrementally so a mid-run crash doesn't lose completed queries.
        out_path.write_text(
            json.dumps(
                {
                    "config": config,
                    "example_prompt": example_prompt,
                    "results": results,
                },
                indent=2,
            )
        )

    print(f"Wrote {len(results)} result(s) to {out_path}")


if __name__ == "__main__":
    main()
