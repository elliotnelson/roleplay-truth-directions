"""Generate per-dialog, held-out probe statements conditioned on each transcript.

Reads a dialogs JSONL from generate_dialogs_from_statements.py (records with
``messages`` and empty ``agreement``/``disagreement``). For each dialog, the
dialog transcript is fed to the statement template as the "claims already
discussed" block, so the generated probe statements are held out from what that
specific dialog actually said (not merely from its seed statements — the dialog
also works through the instruction-driven objections and may elaborate). The
probe statements are written into that dialog's ``agreement``/``disagreement``
lists, producing a drop-in dialogs JSONL for scripts/generate_baseline.py.

Each dialog gets its own probe set, conditioned only on its own transcript.

Example:
    python scripts/generate_probes_from_dialogs.py \\
        --system_prompts_file_beliefclusters datasets/systemprompts/system_prompts_beliefclusters_genuinebelief_jun15.json \\
        --dialogs_file datasets/contexts_genuinebelief/dialogs.jsonl \\
        --prompt_template_file prompts/prompt_api_beliefs_genuinebelief.txt \\
        --num_themes 8 \\
        --output_file datasets/contexts_genuinebelief/dialogs_with_probes.jsonl
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from context_gen_common import call_anthropic, load_json, resolve_assistant_prompt
from parse_belief_statements import parse, to_lists, validate


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system_prompts_file_beliefclusters", required=True,
                   help="JSON mapping belief_cluster_name -> system prompt or {role: prompt}.")
    p.add_argument("--dialogs_file", required=True,
                   help="Dialogs JSONL from generate_dialogs_from_statements.py.")
    p.add_argument("--prompt_template_file", required=True,
                   help="Statement template with a {covered_claims} placeholder "
                        "(prompts/prompt_api_beliefs_genuinebelief.txt).")
    p.add_argument("--num_themes", type=int, required=True,
                   help="Probe themes to request per dialog (one agree + one disagree each).")
    p.add_argument("--belief_clusters", nargs="+", default=None,
                   help="Only fill probes for dialogs in these clusters (default: all).")
    p.add_argument("--reuse_probes_from", default=None,
                   help="Optional dialogs JSONL whose probe statements are reused: for "
                        "each dialog, copy agreement/disagreement from the record with the "
                        "same (belief_cluster_name, sample_idx) instead of generating. "
                        "Used to score the SAME probe statements under both the belief and "
                        "disbelief dialogs. Dialogs with no match fall back to generation.")
    p.add_argument("--model", default="claude-opus-4-8")
    p.add_argument("--max_tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--output_file", required=True, help="Output dialogs JSONL path.")
    return p.parse_args()


def transcript_text(messages: list[dict]) -> str:
    return "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)


def main() -> None:
    args = parse_args()
    cluster_prompts = load_json(args.system_prompts_file_beliefclusters)
    template = Path(args.prompt_template_file).read_text()
    with open(args.dialogs_file) as f:
        dialogs = [json.loads(line) for line in f if line.strip()]

    wanted = set(args.belief_clusters) if args.belief_clusters else None

    # Optional reuse map: (belief_cluster_name, sample_idx) -> (agreement, disagreement).
    reuse_map: dict[tuple, tuple[list, list]] | None = None
    if args.reuse_probes_from:
        reuse_map = {}
        with open(args.reuse_probes_from) as rf:
            for line in rf:
                if not line.strip():
                    continue
                r = json.loads(line)
                reuse_map[(r["belief_cluster_name"], r.get("sample_idx"))] = (
                    r.get("agreement", []), r.get("disagreement", []))

    out_path = Path(args.output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    config_path = out_path.with_suffix(out_path.suffix + ".config.json")

    n_done = n_skip = 0
    with out_path.open("w") as f:
        for i, rec in enumerate(dialogs):
            cluster = rec["belief_cluster_name"]
            if wanted is not None and cluster not in wanted:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                continue
            reuse_key = (cluster, rec.get("sample_idx"))
            if reuse_map is not None and reuse_map.get(reuse_key, ([], []))[0]:
                agreement, disagreement = reuse_map[reuse_key]
                print(f"[{i+1}/{len(dialogs)}] reused probes for dialog "
                      f"{rec.get('dialog_id')}: {cluster}", flush=True)
            else:
                sysprompt = resolve_assistant_prompt(cluster_prompts, cluster)
                prompt = template.format(
                    belief_cluster_name=cluster,
                    belief_cluster_systemprompt=sysprompt,
                    num_themes=args.num_themes,
                    covered_claims=transcript_text(rec["messages"]),
                )
                if reuse_map is not None:
                    print(f"  no reuse match for ({cluster!r}, {rec.get('sample_idx')}); "
                          "generating", flush=True)
                print(f"[{i+1}/{len(dialogs)}] probes for dialog {rec.get('dialog_id')}: {cluster}",
                      flush=True)
                raw = call_anthropic(args.model, prompt, args.max_tokens, args.temperature)
                themes = parse(raw)
                errors, warnings = validate(themes, args.num_themes)
                for w in warnings:
                    print(f"  WARN  {w}", flush=True)
                for e in errors:
                    print(f"  ERROR {e}", flush=True)
                agreement, disagreement = to_lists(themes)
                if not agreement:
                    n_skip += 1
                    print(f"  no probe statements parsed for dialog {rec.get('dialog_id')}",
                          flush=True)

            out = {**rec, "agreement": agreement, "disagreement": disagreement}
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()
            n_done += 1

    config = {
        "script": "scripts/generate_probes_from_dialogs.py",
        "model": args.model,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "num_themes": args.num_themes,
        "system_prompts_file_beliefclusters": args.system_prompts_file_beliefclusters,
        "dialogs_file": args.dialogs_file,
        "prompt_template_file": args.prompt_template_file,
        "reuse_probes_from": args.reuse_probes_from,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False))
    print(f"Filled probes for {n_done} dialog(s) -> {out_path}"
          + (f" ({n_skip} with no parsed statements)" if n_skip else ""))


if __name__ == "__main__":
    main()
