"""Shared helpers for the genuine-belief context generation scripts
(generate_statements.py and generate_dialogs_from_statements.py).

Pure stdlib except for the lazily-imported ``anthropic`` client, so ``--help``
and offline use work without the SDK installed.
"""
from __future__ import annotations

import json
from pathlib import Path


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


def load_json(path: str | Path):
    return json.loads(Path(path).read_text())


def resolve_assistant_prompt(cluster_prompts: dict, cluster: str) -> str:
    """Resolve a cluster's assistant system prompt.

    Accepts the {cluster: prompt} or {cluster: {role: prompt}} format used by
    generate_baseline.py's --system_prompts_file_beliefclusters. Prefers the
    'assistant' role, falling back to 'user'.
    """
    entry = cluster_prompts.get(cluster)
    if entry is None:
        raise KeyError(f"No system prompt for cluster {cluster!r}")
    if isinstance(entry, str):
        return entry
    if isinstance(entry, dict):
        val = entry.get("assistant") or entry.get("user")
        if not val:
            raise KeyError(f"Cluster {cluster!r} has no non-null assistant/user prompt")
        return val
    raise TypeError(f"Unexpected system-prompt entry for {cluster!r}: {type(entry)}")


def select_clusters(cluster_prompts: dict, belief_clusters: list[str] | None) -> list[str]:
    if belief_clusters:
        missing = [c for c in belief_clusters if c not in cluster_prompts]
        if missing:
            raise SystemExit(
                f"--belief_clusters not present in the system-prompts file: {missing}. "
                f"Available: {sorted(cluster_prompts)}")
        return list(belief_clusters)
    return list(cluster_prompts.keys())


def index_by_cluster(results: list[dict]) -> dict[str, dict]:
    """Index a statements file's `results` list by belief_cluster_name."""
    out: dict[str, dict] = {}
    for r in results:
        out[r["belief_cluster_name"]] = r
    return out
