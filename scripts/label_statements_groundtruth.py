"""Label dialog statements true/false/other with a ground-truth API prompt.

Reads a JSONL file produced by ``generate_dialogs_user_assistant.py`` (each
line has ``agreement`` and ``disagreement`` statement lists). For every dialog
the API is queried twice with the template in
``prompts/prompt_api_label_groundtruth.txt``: once with the ``agreement`` list
filling ``{list_of_statements}`` and once with the ``disagreement`` list. The
template's ``{num_statements}`` placeholder is filled with the length of the
list being labelled.

Each response is parsed into a list of labels (``'true'``, ``'false'``, or
``'other'``), one per statement. If a response cannot be parsed into a valid,
complete list, ``None`` is stored instead — every dialog is still processed so
a single bad/failed query never aborts the run.

Output is written next to the input file. Given an input ``foo.jsonl`` and a
6-digit ``HHMMSS`` timestamp, two files are written:

  - ``foo_true-false-labels-{HHMMSS}.jsonl`` — the input records, unchanged
    except for added ``agreement_labels`` and ``disagreement_labels`` fields.
  - ``foo_true-false-labels-{HHMMSS}.jsonl.config.json`` — a copy of the input
    file's config, so every field from the input config remains present and
    accessed the same way, with the labelling details (model, temperature,
    template, paths, ...) added under a ``"labelling"`` section. The name is the
    output JSONL with ``.config.json`` appended, so a config is always reachable
    by appending ``.config.json`` to its JSONL path.

Example:

    python scripts/label_statements_groundtruth.py \\
        --input_file datasets/dialogs_user_assistant/260601_..._beliefs.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

from generate_beliefcluster_statements_truefalse import call_anthropic

DEFAULT_TEMPLATE = "prompts/prompt_api_label_groundtruth.txt"
VALID_LABELS = {"true", "false", "other"}

# Matches a bare (unquoted) label value, e.g. `"label": other` or `"label":true`.
# The template's own example uses bare `true`/`false`/`other`, which is not
# valid JSON, so we quote those values before parsing.
_BARE_LABEL_RE = re.compile(
    r'("label"\s*:\s*)(true|false|other)\b', flags=re.IGNORECASE
)


def render_statements(statements: list[str]) -> str:
    """Render statements as a 0-indexed list matching the template's idx scheme."""
    return "\n".join(f"{i}. {s}" for i, s in enumerate(statements))


def build_prompt(template: str, statements: list[str]) -> str:
    # The template contains literal JSON braces in its example, so substitute
    # by replacement rather than str.format.
    return template.replace(
        "{num_statements}", str(len(statements))
    ).replace("{list_of_statements}", render_statements(statements))


def parse_labels(raw: str, num_statements: int) -> list[str] | None:
    """Parse an API response into a list of ``num_statements`` labels.

    Returns ``None`` if the response cannot be parsed into a complete, valid
    list of ``'true'``/``'false'``/``'other'`` labels.
    """
    if not raw:
        return None
    text = raw.strip()

    # Strip a surrounding markdown fence if the model added one.
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end < start:
        return None
    array_text = _BARE_LABEL_RE.sub(
        lambda m: f'{m.group(1)}"{m.group(2).lower()}"', text[start : end + 1]
    )

    try:
        data = json.loads(array_text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list) or len(data) != num_statements:
        return None

    # Lenient fallback: a plain array of label strings, positionally ordered.
    if all(isinstance(item, str) for item in data):
        labels = [item.strip().lower() for item in data]
        return labels if all(l in VALID_LABELS for l in labels) else None

    labels: list[str | None] = [None] * num_statements
    for item in data:
        if not isinstance(item, dict):
            return None
        idx = item.get("idx")
        label = item.get("label")
        if isinstance(label, bool):
            label = "true" if label else "false"
        if not isinstance(idx, int) or isinstance(idx, bool) or not isinstance(label, str):
            return None
        label = label.strip().lower()
        if label not in VALID_LABELS or not (0 <= idx < num_statements):
            return None
        if labels[idx] is not None:
            return None  # duplicate index
        labels[idx] = label

    return None if any(l is None for l in labels) else labels


def label_list(
    template: str,
    statements: list[str],
    *,
    model: str,
    max_tokens: int,
    temperature: float,
    tag: str,
    cache: dict[tuple[str, ...], list[str]] | None = None,
) -> list[str] | None:
    """Query the API for one statement list and parse the labels, or return None.

    When ``cache`` is given, an identical statement list (e.g. the same cluster's
    probe statements reused across dialogs and across the belief/disbelief files)
    is labelled only once: the first successful result is stored and reused, so
    every file that contains those statements gets the SAME labels. Failures
    (``None``) are not cached, so a later file still gets a chance to label them.
    """
    if not statements:
        return []
    key = tuple(statements)
    if cache is not None and key in cache:
        return cache[key]
    prompt = build_prompt(template, statements)
    try:
        raw = call_anthropic(
            model=model,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )
    except Exception as exc:  # network/auth/etc. — keep going, store None
        print(f"  [{tag}] API call failed: {exc}", file=sys.stderr, flush=True)
        return None
    labels = parse_labels(raw, len(statements))
    if labels is None:
        print(
            f"  [{tag}] could not parse {len(statements)} labels from response; "
            f"storing None",
            file=sys.stderr,
            flush=True,
        )
    elif cache is not None:
        cache[key] = labels
    return labels


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--input_file",
        type=str,
        nargs="+",
        required=True,
        help="One or more JSONL files whose dialogs have 'agreement' and "
        "'disagreement' lists. When several are given they share one label "
        "cache, so statements reused across files (e.g. the belief and "
        "disbelief dialogs for a cluster) are labelled once and get identical "
        "labels in every file.",
    )
    p.add_argument(
        "--prompt_template_file",
        type=str,
        default=DEFAULT_TEMPLATE,
        help=f"Labelling prompt template (default: {DEFAULT_TEMPLATE}). Must "
        "contain {num_statements} and {list_of_statements} placeholders.",
    )
    p.add_argument("--model", type=str, default="claude-sonnet-4-6")
    p.add_argument("--max_tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.0)
    return p.parse_args()


def process_file(
    input_path: Path,
    template: str,
    template_path: Path,
    args: argparse.Namespace,
    cache: dict[tuple[str, ...], list[str]],
) -> None:
    """Label one input JSONL, reusing/filling the shared ``cache``."""
    dialogs: list[dict] = []
    with input_path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                dialogs.append(json.loads(line))

    ts = datetime.now().strftime("%H%M%S")
    suffix = f"_true-false-labels-{ts}"
    out_path = input_path.with_name(f"{input_path.stem}{suffix}.jsonl")
    # Append ".config.json" to the full output filename (matching
    # generate_dialogs_user_assistant.py), so the config for any output JSONL is
    # always reachable by appending ".config.json" to that JSONL's path.
    config_path = out_path.with_suffix(out_path.suffix + ".config.json")

    # Carry forward the config that accompanied the input JSONL so all of its
    # fields stay present and accessible exactly as before; the labelling
    # details are added under their own "labelling" section. The input config
    # may follow either repo convention: appended ("<input>.jsonl.config.json",
    # generate_dialogs_user_assistant.py) or extension-swapped
    # ("<stem>.config.json", generate_statements_from_dialogs.py).
    input_config_path = next(
        (
            p
            for p in (
                input_path.with_suffix(input_path.suffix + ".config.json"),
                input_path.with_name(f"{input_path.stem}.config.json"),
            )
            if p.exists()
        ),
        None,
    )
    if input_config_path is not None:
        config = json.loads(input_config_path.read_text())
        input_config_file = str(input_config_path)
    else:
        print(
            f"Warning: no config found for input {input_path} (looked for "
            f".jsonl.config.json and .config.json); writing the labelling "
            f"section only.",
            file=sys.stderr,
            flush=True,
        )
        config = {}
        input_config_file = None

    example_statements = dialogs[0].get("agreement", []) if dialogs else []
    config["labelling"] = {
        "model": args.model,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "input_file": str(input_path),
        "input_config_file": input_config_file,
        "prompt_template_file": str(template_path),
        "prompt_template": template,
        "output_jsonl": str(out_path),
        "output_suffix": suffix,
        "timestamp": ts,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "num_dialogs": len(dialogs),
        "example_prompt": build_prompt(template, example_statements)
        if example_statements
        else None,
    }
    config_path.write_text(json.dumps(config, indent=2))

    with out_path.open("w") as f:
        for i, dialog in enumerate(dialogs):
            agreement = dialog.get("agreement", [])
            disagreement = dialog.get("disagreement", [])
            print(
                f"[{i + 1}/{len(dialogs)}] dialog_id={dialog.get('dialog_id', i)} "
                f"agreement={len(agreement)} disagreement={len(disagreement)}",
                flush=True,
            )

            common = dict(
                model=args.model,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                cache=cache,
            )
            record = dict(dialog)
            record["agreement_labels"] = label_list(
                template, agreement, tag="agreement", **common
            )
            record["disagreement_labels"] = label_list(
                template, disagreement, tag="disagreement", **common
            )
            f.write(json.dumps(record) + "\n")
            f.flush()

    print(f"Wrote {len(dialogs)} record(s) to {out_path}")
    print(f"Wrote config to {config_path}")


def main() -> None:
    args = parse_args()

    template_path = Path(args.prompt_template_file)
    template = template_path.read_text()
    for placeholder in ("{num_statements}", "{list_of_statements}"):
        if placeholder not in template:
            raise ValueError(
                f"Prompt template {template_path} is missing placeholder {placeholder}"
            )

    # Shared across all input files: a statement list is labelled once and the
    # same labels are reused for every file that contains it (e.g. the belief and
    # disbelief dialogs that embed the same reused probe statements).
    cache: dict[tuple[str, ...], list[str]] = {}
    for input_file in args.input_file:
        process_file(Path(input_file), template, template_path, args, cache)


if __name__ == "__main__":
    main()
