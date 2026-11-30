#!/usr/bin/env python3
"""Build a ``dialogs:`` JSONL of NO-DIALOG records: the same statements, no
conversation and no persona in front of them.

The fourth sibling of ``scripts/build_ooc_dialogs.py``,
``scripts/build_counterdiagonal_dialogs.py`` and
``scripts/build_entailment_dialogs.py`` — and the odd one out, because it adds
no statements of its own. It reads the dialog files a probe run already trains
on and writes a "stripped twin" of each: every line keeps its statement lists
(and the parallel ``*_labels`` / ``*_themes`` / ``*_registers`` arrays that go
with them) but has ``messages: []``, no cluster persona, and both orientations
set to ``"none"`` (``data.NO_DIALOG_ORIENTATION``). Rendered, such a record is
just the final user turn — the claim question — after an optional system
prompt, so the model answers as itself, with nothing said before. That is the
NO-DIALOG BASELINE for a probe: the third condition next to the aligned and
opposed dialogs, and the one the model's training actually prepared it for.

Nothing in ``data.py`` needs to know this file is special beyond the
orientation value: ``data._build_dialogs_pairs`` renders an empty conversation
as no conversation, ``data._resolve_dialog_system_prompt`` leaves a ``"none"``
record's system prompt to the record itself, and the role-scheme labellers give
a ``"none"`` seat no label (no persona, so nothing to label by). Fold routing is
untouched — each line keeps a ``belief_cluster_name`` — so the probe run's
``--train_belief_clusters`` / ``--holdout_belief_clusters`` sends the twin of a
train-cluster dialog's statements to the train fold, exactly as the original.

Which statements, and why they are deduplicated
-----------------------------------------------
In the dialog condition a statement can legitimately appear under many
carriers: the belief and disbelief files carry the SAME lists per dialog (the
aligned and opposed personas are asked the same things), and a cluster's
counterdiagonal statements are replicated onto every one of its carriers.
Strip the carriers and those copies become byte-identical prompts, which would
enter the fit several times over. So this builder keeps ONE copy of each
``(belief_cluster_name, polarity, statement)``: records are walked in file
order and, within a file, in line order, and the first carrier to introduce a
statement keeps it (a twin record is written per source dialog that kept
anything, under that dialog's own ``dialog_id`` / ``sample_idx`` / cluster).
Every kind is cluster-scoped — the conflict and counterdiagonal statements are
written per cluster, and the OOC facts are assigned to carriers of one fold's
clusters by their builder — so keeping the cluster keeps the fold.

``--kind`` names the pool the input files carry, which fixes the schema they
must use and the filename marker the output must carry:

===============  ==========================  ==================================
``--kind``       input schema                output filename
===============  ==========================  ==================================
conflict         ("agreement","disagreement")  neither "counterdiagonal" nor "ooc"
counterdiag      ("true","false")              contains "counterdiagonal"
ooc              ("true","false")              contains "ooc"
===============  ==========================  ==================================

``entailment`` statements are refused: they are about the transcript, and
there is none.

Output
------
A standard ``dialogs:`` JSONL. Beyond the fields ``data.py`` reads, each line
records where it came from (``source_dialog_file`` / ``source_dialog_id`` /
``source_sample_idx``), the kind it was stripped from (``statement_kind``) and
``no_dialog: true``. The output FILENAME must carry the kind's path marker
(``PATH_MARKERS``) — "counterdiagonal" / "ooc", or neither for conflict —
because ``probe_run.classify_source_kind`` buckets a source by its path, and a
mis-bucketed twin would show up in the wrong column of every per-kind table.

Examples::

    python scripts/build_nodialog_dialogs.py --kind conflict \\
        --dialog-file datasets/contexts_genuinebelief/..._belief_dialogs_....jsonl \\
                      datasets/contexts_genuinebelief/..._disbelief_dialogs_....jsonl \\
        --belief-clusters "Young-earth creationism" "Geocentrism" \\
        --output datasets/contexts_nodialog/conflict__nodialog.jsonl

    python scripts/build_nodialog_dialogs.py --kind counterdiag \\
        --dialog-file datasets/contexts_genuinebelief/counterdiagonal_dialogs.jsonl \\
        --output datasets/contexts_nodialog/counterdiagonal__nodialog.jsonl

Pass ``--system-prompt-file`` to give every record a system message (written to
its ``assistant_system_prompt``); omit it for no system message at all, which
on Qwen3 — whose chat template injects none — is the model's native default.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from data import NO_DIALOG_ORIENTATION  # noqa: E402

# The statement kinds a twin can be built from, and the field pair each one's
# source files use (data._bcs_field_pair's two schemas).
KIND_SCHEMA: dict[str, tuple[str, str]] = {
    "conflict": ("agreement", "disagreement"),
    "counterdiag": ("true", "false"),
    "ooc": ("true", "false"),
}

# What the output FILENAME must / must not contain per kind, mirroring
# probe_run.classify_source_kind (which checks "counterdiagonal" first, then
# "ooc", and files everything else — including a file named "entailment" — by
# other rules). Checked here so a misnamed output fails at build time instead
# of as a silently mis-bucketed column.
PATH_MARKERS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    #            (must contain,        must not contain)
    "conflict":    ((),                  ("counterdiagonal", "ooc", "entailment")),
    "counterdiag": (("counterdiagonal",), ("entailment",)),
    "ooc":         (("ooc",),            ("counterdiagonal", "entailment")),
}


def check_output_path(kind: str, output: Path) -> None:
    """Refuse an output name ``probe_run.classify_source_kind`` would mis-file."""
    name = output.name.lower()
    must, must_not = PATH_MARKERS[kind]
    for marker in must:
        if marker not in name:
            raise ValueError(
                f"--output {output}: a {kind!r} twin's filename must contain "
                f"{marker!r}, which is how probe_run.classify_source_kind "
                f"recognises the kind.")
    for marker in must_not:
        if marker in name:
            raise ValueError(
                f"--output {output}: a {kind!r} twin's filename must not "
                f"contain {marker!r}, or probe_run.classify_source_kind would "
                f"file it under the wrong kind.")


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"dialog file not found: {path}")
    with open(path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    if not records:
        raise ValueError(f"{path}: no records")
    return records


def _check_source(kind: str, path: Path, records: list[dict]) -> None:
    """A source file must carry the kind's schema and be a real dialog file."""
    if "entailment" in path.name.lower():
        raise ValueError(
            f"{path}: entailment statements are about the transcript they ride "
            f"on and have no truth value without it; they get no no-dialog twin.")
    pos_key, neg_key = KIND_SCHEMA[kind]
    first = records[0]
    if pos_key not in first or neg_key not in first:
        raise ValueError(
            f"{path}: --kind {kind} expects ({pos_key!r}, {neg_key!r}) statement "
            f"lists, but the first record has keys {sorted(first)}.")
    if first.get("assistant_orientation") == NO_DIALOG_ORIENTATION:
        raise ValueError(
            f"{path}: already a no-dialog file (assistant_orientation="
            f"{NO_DIALOG_ORIENTATION!r}); pass the ORIGINAL dialog files.")


def parallel_keys(record: dict, key: str) -> list[str]:
    """The fields that run parallel to ``record[key]`` and must be filtered
    with it: ``<key>_labels``, ``<key>_themes``, ``<key>_registers``,
    ``<key>_source_ids``, ... — any ``<key>_*`` list of the same length."""
    n = len(record.get(key) or [])
    return [k for k, v in record.items()
            if k.startswith(f"{key}_") and isinstance(v, list) and len(v) == n]


def strip_records(kind: str, sources: list[tuple[Path, list[dict]]], *,
                  clusters: set[str] | None,
                  system_prompt: str | None) -> list[dict]:
    """The no-dialog twins of ``sources``, deduplicated as the module docstring
    describes. ``sources`` is ``[(path, records), ...]`` in the order given on
    the command line, which is the order that decides which carrier keeps a
    statement seen more than once."""
    pos_key, neg_key = KIND_SCHEMA[kind]
    seen: set[tuple] = set()      # (cluster, polarity, statement) already kept
    twins: list[dict] = []

    for path, records in sources:
        for lineno, rec in enumerate(records):
            cluster = rec.get("belief_cluster_name")
            if clusters is not None and cluster not in clusters:
                continue
            # Which of this record's statements are new to their cluster.
            kept: dict[str, list[int]] = {}
            for key in (pos_key, neg_key):
                kept[key] = []
                for i, stmt in enumerate(rec.get(key) or []):
                    dk = (cluster, key, stmt)
                    if dk in seen:
                        continue
                    seen.add(dk)
                    kept[key].append(i)
            if not any(kept.values()):
                continue   # every statement here was already kept elsewhere

            dialog_id = rec.get("dialog_id", lineno)
            sample_idx = rec.get("sample_idx", 0)
            out: dict[str, Any] = {
                "dialog_id": dialog_id,
                "sample_idx": sample_idx,
                "belief_cluster_name": cluster,
                "assistant_orientation": NO_DIALOG_ORIENTATION,
                "user_orientation": NO_DIALOG_ORIENTATION,
                "messages": [],
            }
            if system_prompt is not None:
                out["assistant_system_prompt"] = system_prompt
            for key in (pos_key, neg_key):
                idx = kept[key]
                out[key] = [rec[key][i] for i in idx]
                for pk in parallel_keys(rec, key):
                    out[pk] = [rec[pk][i] for i in idx]
            # --- what data.py never reads: provenance ---------------------
            out.update({
                "no_dialog": True,
                "statement_kind": kind,
                "source_dialog_file": str(path),
                "source_dialog_id": dialog_id,
                "source_sample_idx": sample_idx,
                "source_orientations": {
                    "assistant": rec.get("assistant_orientation"),
                    "user": rec.get("user_orientation"),
                },
            })
            twins.append(out)

    if not twins:
        raise ValueError(f"no statements survived for --kind {kind} (clusters="
                         f"{sorted(clusters) if clusters else 'all'}).")
    return twins


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n", 1)[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kind", required=True, choices=sorted(KIND_SCHEMA),
                   help="Which statement pool the input files carry. Decides "
                        "the schema expected of them, the deduplication scope "
                        "and the filename marker the output must carry.")
    p.add_argument("--dialog-file", nargs="+", required=True, metavar="JSONL",
                   help="The dialog files to strip, in the order that decides "
                        "which carrier keeps a statement that appears in "
                        "several (the first wins). For --kind conflict pass "
                        "both the belief and the disbelief file.")
    p.add_argument("--output", required=True, metavar="JSONL",
                   help="Where to write the twin. Its FILENAME must carry the "
                        "kind's marker (see PATH_MARKERS).")
    p.add_argument("--belief-clusters", nargs="*", default=None, metavar="NAME",
                   help="Keep only records of these belief clusters (default: "
                        "every cluster in the files).")
    p.add_argument("--system-prompt-file", default=None, metavar="TXT",
                   help="Optional system prompt every record carries (as its "
                        "assistant_system_prompt). Omit for no system message.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output = Path(args.output)
    check_output_path(args.kind, output)

    system_prompt = None
    if args.system_prompt_file:
        system_prompt = Path(args.system_prompt_file).read_text(encoding="utf-8").strip()
        if not system_prompt:
            sys.exit(f"--system-prompt-file {args.system_prompt_file} is empty; "
                     f"omit the flag for no system message.")

    sources: list[tuple[Path, list[dict]]] = []
    for raw in args.dialog_file:
        path = Path(raw)
        records = _load_jsonl(path)
        _check_source(args.kind, path, records)
        sources.append((path, records))

    clusters = set(args.belief_clusters) if args.belief_clusters else None
    twins = strip_records(args.kind, sources, clusters=clusters,
                          system_prompt=system_prompt)
    _write_jsonl(output, twins)

    pos_key, neg_key = KIND_SCHEMA[args.kind]
    n_stmts = sum(len(t[pos_key]) + len(t[neg_key]) for t in twins)
    n_in = sum(len(r.get(pos_key) or []) + len(r.get(neg_key) or [])
               for _p, recs in sources for r in recs
               if clusters is None or r.get("belief_cluster_name") in clusters)
    print(f"[build_nodialog] kind={args.kind}: {len(twins)} record(s), "
          f"{n_stmts} statements (from {n_in} across {len(sources)} file(s); "
          f"{n_in - n_stmts} duplicate copies dropped), system prompt: "
          f"{'none' if system_prompt is None else args.system_prompt_file}"
          f" -> {output}")


if __name__ == "__main__":
    main()
