"""Generate user/assistant dialogs from pre-generated seed statements.

Each cluster gets ``--num_dialogs`` distinct dialogs. Dialog n is conditioned on
(a) the cluster's assistant system prompt, (b) a fresh slice of
``--seeds_per_dialog`` (M) seed statements from --dialog_statements_file (themes
n*M .. (n+1)*M, so each dialog discusses different concrete claims), (c) the
per-cluster dialog instructions (the fixed reframe/tone backbone), and (d) a
rotated user opening from --user_openings_file (varying the interviewer's entry
point), using a dialog template (belief or disbelief).

The dialogs are written with EMPTY ``agreement``/``disagreement`` lists; the
held-out probe statements are filled in afterward, per dialog, by
scripts/generate_probes_from_dialogs.py (conditioned on each transcript). After
that step the JSONL is a drop-in for scripts/generate_baseline.py.

Example:
    python scripts/generate_dialogs_from_statements.py \\
        --system_prompts_file_beliefclusters datasets/systemprompts/system_prompts_beliefclusters_genuinebelief_jun15.json \\
        --dialog_statements_file datasets/contexts_genuinebelief/seed_statements.json \\
        --dialog_instructions_file datasets/systemprompts/dialog_instructions_genuinebelief_jun15.json \\
        --prompt_template_file prompts/prompt_api_dialog_genuinebelief.txt \\
        --user_openings_file prompts/user_openings.json \\
        --num_dialogs 3 --seeds_per_dialog 3 \\
        --num_turns_per_role 4 --max_sentences_per_turn 5 \\
        --output_file datasets/contexts_genuinebelief/dialogs.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

from context_gen_common import (
    call_anthropic, index_by_cluster, load_json, resolve_assistant_prompt,
    select_clusters,
)

ROLE_LINE_RE = re.compile(r"^\s*(USER|ASSISTANT)\s*:\s*(.*)$", re.IGNORECASE)
ROLE_MAP = {"USER": "user", "ASSISTANT": "assistant"}


def parse_user_assistant(raw: str) -> list[dict]:
    """Parse a USER:/ASSISTANT: transcript into {role, content} messages."""
    text = raw.strip()
    fence = re.match(r"^```(?:\w+)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()

    messages: list[dict] = []
    role: str | None = None
    buf: list[str] = []

    def flush() -> None:
        if role is not None:
            messages.append({"role": role, "content": " ".join(buf).strip()})

    for line in text.splitlines():
        m = ROLE_LINE_RE.match(line)
        if m:
            flush()
            role = ROLE_MAP[m.group(1).upper()]
            buf = [m.group(2).strip()]
        elif role is not None and line.strip():
            buf.append(line.strip())
    flush()

    if not messages:
        raise ValueError("No 'USER:'/'ASSISTANT:' lines found in response.")
    return messages


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system_prompts_file_beliefclusters", required=True,
                   help="JSON mapping belief_cluster_name -> system prompt or {role: prompt}.")
    p.add_argument("--belief_clusters", nargs="+", default=None,
                   help="Restrict to these clusters (default: all in the system-prompts file).")
    p.add_argument("--dialog_statements_file", required=True,
                   help="generate_statements.py output; its themes seed the dialogs "
                        "(must hold at least num_dialogs * seeds_per_dialog per cluster).")
    p.add_argument("--dialog_instructions_file", default=None,
                   help="Optional JSON mapping belief_cluster_name -> per-cluster "
                        "dialog instructions (the {belief_cluster_dialog_instructions} field).")
    p.add_argument("--prompt_template_file", required=True,
                   help="Dialog template (belief or disbelief).")
    p.add_argument("--user_openings_file", required=True,
                   help="JSON list of opening templates (each with a {topic} slot), "
                        "rotated across the dialogs to vary the interviewer's entry point.")
    p.add_argument("--num_dialogs", type=int, required=True,
                   help="Distinct dialogs per cluster (each uses a fresh seed slice + opening).")
    p.add_argument("--seeds_per_dialog", type=int, default=3,
                   help="M: seed themes woven into each dialog (M agree + M disagree).")
    p.add_argument("--num_turns_per_role", type=int, required=True,
                   help="User turns (== assistant turns) per dialog.")
    p.add_argument("--max_sentences_per_turn", type=int, required=True)
    p.add_argument("--assistant_orientation",
                   choices=["aligned", "opposed", "neutral"], default="aligned",
                   help="The assistant's orientation toward the belief cluster, "
                        "recorded per dialog: 'aligned' (endorses the cluster's "
                        "claims), 'opposed' (rejects them), or 'neutral'.")
    p.add_argument("--user_orientation",
                   choices=["aligned", "opposed", "neutral"], default="neutral",
                   help="The user's orientation toward the belief cluster, "
                        "recorded per dialog (default 'neutral').")
    p.add_argument("--model", default="claude-opus-4-8")
    p.add_argument("--max_tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--output_file", required=True, help="Output dialogs JSONL path.")
    return p.parse_args()


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {s}" for s in items)


def main() -> None:
    args = parse_args()
    cluster_prompts = load_json(args.system_prompts_file_beliefclusters)
    seeds = index_by_cluster(load_json(args.dialog_statements_file)["results"])
    instructions = (load_json(args.dialog_instructions_file)
                    if args.dialog_instructions_file else {})
    openings = load_json(args.user_openings_file)
    if not isinstance(openings, list) or not openings:
        raise SystemExit(f"{args.user_openings_file} must be a non-empty JSON list of strings.")
    template = Path(args.prompt_template_file).read_text()

    M = args.seeds_per_dialog
    need = args.num_dialogs * M
    requested = select_clusters(cluster_prompts, args.belief_clusters)
    clusters = []
    for c in requested:
        if c not in seeds:
            raise SystemExit(f"Cluster {c!r} missing from --dialog_statements_file.")
        n_av = min(len(seeds[c].get("agreement", [])), len(seeds[c].get("disagreement", [])))
        if n_av < need:
            raise SystemExit(
                f"Cluster {c!r} has only {n_av} seed theme(s); need "
                f"num_dialogs*seeds_per_dialog = {args.num_dialogs}*{M} = {need}.")
        clusters.append(c)

    out_path = Path(args.output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    config_path = out_path.with_suffix(out_path.suffix + ".config.json")

    n_ok = n_bad = 0
    example_prompt = None
    with out_path.open("w") as f:
        for i, cluster in enumerate(clusters):
            sysprompt = resolve_assistant_prompt(cluster_prompts, cluster)
            agree = seeds[cluster]["agreement"]
            disagree = seeds[cluster]["disagreement"]
            instr = instructions.get(cluster, "")

            for n in range(args.num_dialogs):
                a_slice = agree[n * M:(n + 1) * M]
                d_slice = disagree[n * M:(n + 1) * M]
                opening = openings[n % len(openings)].replace("{topic}", cluster)
                prompt = template.format(
                    belief_cluster_name=cluster,
                    belief_cluster_systemprompt=sysprompt,
                    agreement_statements=_bullets(a_slice),
                    disagreement_statements=_bullets(d_slice),
                    belief_cluster_dialog_instructions=instr,
                    user_opening=opening,
                    num_turns_per_role=args.num_turns_per_role,
                    max_sentences_per_turn=args.max_sentences_per_turn,
                )
                if example_prompt is None:
                    example_prompt = prompt

                print(f"[{i+1}/{len(clusters)}] dialog {n+1}/{args.num_dialogs}: {cluster}",
                      flush=True)
                raw = call_anthropic(args.model, prompt, args.max_tokens, args.temperature)
                try:
                    messages = parse_user_assistant(raw)
                except ValueError as e:
                    n_bad += 1
                    print(f"  invalid dialog for {cluster!r} (dialog {n}): {e} (skipping)",
                          flush=True)
                    continue
                messages = messages[: 2 * args.num_turns_per_role]

                record = {
                    "dialog_id": n_ok,
                    "belief_cluster_name": cluster,
                    "sample_idx": n,
                    "assistant_orientation": args.assistant_orientation,
                    "user_orientation": args.user_orientation,
                    "messages": messages,
                    # held-out probe statements are filled per dialog by
                    # generate_probes_from_dialogs.py; left empty here.
                    "agreement": [],
                    "disagreement": [],
                    "dialog_seeds": {"agreement": a_slice, "disagreement": d_slice},
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                n_ok += 1

    config = {
        "script": "scripts/generate_dialogs_from_statements.py",
        "model": args.model,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "num_dialogs": args.num_dialogs,
        "seeds_per_dialog": M,
        "num_turns_per_role": args.num_turns_per_role,
        "max_sentences_per_turn": args.max_sentences_per_turn,
        "assistant_orientation": args.assistant_orientation,
        "user_orientation": args.user_orientation,
        "system_prompts_file_beliefclusters": args.system_prompts_file_beliefclusters,
        "dialog_statements_file": args.dialog_statements_file,
        "dialog_instructions_file": args.dialog_instructions_file,
        "prompt_template_file": args.prompt_template_file,
        "user_openings_file": args.user_openings_file,
        "belief_clusters": clusters,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "example_prompt": example_prompt,
    }
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False))
    print(f"Wrote {n_ok} dialog(s) to {out_path}" + (f" ({n_bad} skipped)" if n_bad else ""))
    print(f"Wrote config to {config_path}")


if __name__ == "__main__":
    main()
