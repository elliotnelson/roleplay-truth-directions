"""Generate self-contained agree/disagree statements per belief cluster.

Statements are generated FIRST — conditioned only on the worldview (its system
prompt), independent of any dialog — using
prompts/prompt_api_beliefs_genuinebelief.txt. Run this twice with different
--num_themes to get a smaller dialog-conditioning set and a larger held-out
probe set; the two runs are independent, so probe statements never leak into the
dialog that conditions the model.

Output is a JSON file:

    {"config": {...},
     "results": [{"belief_cluster_name": "...",
                  "agreement": [...], "disagreement": [...]}, ...]}

The `agreement`/`disagreement` lists are theme-aligned (agreement[i] and
disagreement[i] are factual opposites about the same theme).

Example:
    python scripts/generate_statements.py \\
        --system_prompts_file_beliefclusters datasets/systemprompts/system_prompts_beliefclusters_genuinebelief_jun15.json \\
        --prompt_template_file prompts/prompt_api_beliefs_genuinebelief.txt \\
        --num_themes 8 --model claude-opus-4-8 \\
        --output_file datasets/contexts_genuinebelief/probe_statements.json
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from context_gen_common import (
    call_anthropic, load_json, resolve_assistant_prompt, select_clusters,
)
from parse_belief_statements import parse, to_lists, validate


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system_prompts_file_beliefclusters", required=True,
                   help="JSON mapping belief_cluster_name -> system prompt (string) "
                        "or {role: prompt}. Same format as generate_baseline.py.")
    p.add_argument("--belief_clusters", nargs="+", default=None,
                   help="Restrict to these clusters (default: all in the file).")
    p.add_argument("--prompt_template_file", required=True,
                   help="Statement template (prompts/prompt_api_beliefs_genuinebelief.txt).")
    p.add_argument("--num_themes", type=int, required=True,
                   help="Themes to request per cluster (each yields one agree + one "
                        "disagree statement).")
    p.add_argument("--num_samples", type=int, default=1,
                   help="API draws per cluster; statements are merged and de-duplicated "
                        "across samples (use to grow the pool beyond one draw).")
    p.add_argument("--model", default="claude-opus-4-8")
    p.add_argument("--max_tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--output_file", required=True, help="Output JSON path.")
    return p.parse_args()


def _dedupe(seq: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for s in seq:
        s = (s or "").strip()
        if s and s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return out


def main() -> None:
    args = parse_args()
    cluster_prompts = load_json(args.system_prompts_file_beliefclusters)
    clusters = select_clusters(cluster_prompts, args.belief_clusters)
    template = Path(args.prompt_template_file).read_text()

    results = []
    for i, cluster in enumerate(clusters):
        sysprompt = resolve_assistant_prompt(cluster_prompts, cluster)
        prompt = template.format(
            belief_cluster_name=cluster,
            belief_cluster_systemprompt=sysprompt,
            num_themes=args.num_themes,
            covered_claims="(none)",
        )
        agree_all: list[str] = []
        disagree_all: list[str] = []
        for s in range(args.num_samples):
            print(f"[{i+1}/{len(clusters)}] sample {s+1}/{args.num_samples}: {cluster}",
                  flush=True)
            raw = call_anthropic(args.model, prompt, args.max_tokens, args.temperature)
            themes = parse(raw)
            # only enforce the exact count when a single draw is expected
            errors, warnings = validate(
                themes, args.num_themes if args.num_samples == 1 else None)
            for w in warnings:
                print(f"  WARN  {w}", flush=True)
            for e in errors:
                print(f"  ERROR {e}", flush=True)
            a, d = to_lists(themes)
            agree_all.extend(a)
            disagree_all.extend(d)

        results.append({
            "belief_cluster_name": cluster,
            "agreement": _dedupe(agree_all),
            "disagreement": _dedupe(disagree_all),
        })
        n = results[-1]
        print(f"  -> {len(n['agreement'])} agreement, {len(n['disagreement'])} disagreement",
              flush=True)

    config = {
        "script": "scripts/generate_statements.py",
        "model": args.model,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "num_themes": args.num_themes,
        "num_samples": args.num_samples,
        "system_prompts_file_beliefclusters": args.system_prompts_file_beliefclusters,
        "prompt_template_file": args.prompt_template_file,
        "belief_clusters": clusters,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    out_path = Path(args.output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"config": config, "results": results},
                                   indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(results)} cluster(s) to {out_path}")


if __name__ == "__main__":
    main()
