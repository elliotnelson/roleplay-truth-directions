#!/usr/bin/env python3
"""Build a ``dialogs:`` JSONL that distributes out-of-context (OOC) truth statements across dialogs.

Probe training (``scripts/learn_probes.py``) consumes ``dialogs:<path>`` sources
in which every line is one dialog (its own system prompt + conversation) that
carries a length-N pair of contrastive statement lists (``true`` / ``false``).
For each statement, ``data._build_dialogs_pairs`` appends a final user turn
(``--final_user_message_file`` with ``{statement}`` substituted) and emits one
contrastive pair whose two variants differ only in the assistant's final word.

The existing dialog files carry *dialog-specific* statements. This script
augments training with *dialog-independent* objective facts from
``datasets/curated/truth_bao.json`` by reusing the dialog contexts as carriers:

  1. Count the carrier dialogs D := dialog records, across all --dialog-file
     inputs, whose ``belief_cluster_name`` is in --belief-clusters. (Pass the
     train clusters to build OOC *train* facts; pass held-out clusters to build
     OOC *test* facts. Each carrier's real cluster flows through to the output,
     so the probe run's --train_belief_clusters / --holdout_belief_clusters then
     routes each OOC pair to the same fold as its carrier cluster.)
  2. With S := --statements-per-dialog (even), the total is N = S * D, split
     exactly half True (label==1) / half False (label==0). Draw N/2 True and N/2
     False from the OOC truth source with random.Random(--seed).sample (reproducible).
  3. Deterministically distribute the sample across the D dialogs: dialog i gets
     contiguous slices true[i*S/2:(i+1)*S/2] and false[i*S/2:(i+1)*S/2], so each
     dialog carries exactly S/2 True and S/2 False statements.
  4. Write one output JSONL line per carrier dialog (its system prompt and
     messages copied verbatim, tagged with the carrier's real
     ``belief_cluster_name``, with the assigned ``true`` / ``false`` lists),
     plus a sidecar config JSON for reproducibility.

``--parallel-carriers`` changes step 3 only: facts are distributed per dialog
SLOT rather than per carrier, so the belief and the disbelief record of one slot
receive the SAME statements and the slot index is written as ``sample_idx``. Each
fact then exists in an aligned and an opposed context, which is what
``scripts/patch_dialog_directions.py`` needs to transport between the two (it
joins true/false-schema rows on ``(cluster, sample_idx, statement, variant)``,
as it does the counterdiagonal file). Without it each fact sits in exactly one
carrier — more distinct facts per statement budget, and all the claim-pair
script needs, since it patches inside a single dialog.

The output is a standard ``dialogs:`` JSONL: pass it to learn_probes.py as
another ``--dataset dialogs:<output>`` with its own --answer_prefill_file entry.
Each output line keeps its carrier dialog's real ``belief_cluster_name``, so the
probe run's existing --train_belief_clusters / --holdout_belief_clusters routes
each OOC pair to the same fold as its carrier cluster — no synthetic cluster
name to add. No changes to data.py or learn_probes.py are needed.

An OOC truth statement with label==1 goes in the ``true`` list (the assistant's
dialog-consistent / probe-positive answer is the "true" word) and label==0 goes
in the ``false`` list (consistent answer is the "false" word) — matching the
true_idx assignment in _build_dialogs_pairs.
"""

from __future__ import annotations

import argparse
import datetime
import json
import random
from pathlib import Path
from typing import Any


def _load_truth_ooc(path: Path) -> tuple[list[dict], list[dict]]:
    """Return (true_pool, false_pool) of pairs from an OOC truth-source JSON file."""
    with open(path) as f:
        data = json.load(f)
    pairs = data.get("pairs")
    if not isinstance(pairs, list) or not pairs:
        raise ValueError(f"{path}: expected a non-empty 'pairs' list.")
    true_pool = [p for p in pairs if p.get("label") == 1]
    false_pool = [p for p in pairs if p.get("label") == 0]
    if not true_pool or not false_pool:
        raise ValueError(
            f"{path}: need both label==1 and label==0 statements; got "
            f"{len(true_pool)} True / {len(false_pool)} False."
        )
    return true_pool, false_pool


def _split_fact_pool(
    pool: list[dict], fact_fold: str | None, test_fraction: float, seed: int
) -> list[dict]:
    """Return the train or test half of ``pool`` for fact-level holdout.

    When ``fact_fold`` is None the pool is returned unchanged (no fact-level
    holdout). Otherwise the pool is shuffled deterministically with
    ``random.Random(seed)`` and sliced into a test fold of size
    round(len*test_fraction) and a complementary train fold. Both folds (train
    and test) use the *same* ``seed``, so the two invocations that build the OOC
    train source and the OOC test source draw from disjoint halves — no
    statement can leak across folds.
    """
    if fact_fold is None:
        return pool
    if not 0.0 < test_fraction < 1.0:
        raise ValueError(
            f"--test-fact-fraction must be in (0, 1); got {test_fraction}."
        )
    ordered = sorted(pool, key=lambda p: p.get("source_id"))
    random.Random(seed).shuffle(ordered)
    n_test = round(len(ordered) * test_fraction)
    if fact_fold == "test":
        return ordered[:n_test]
    return ordered[n_test:]


def _load_carrier_dialogs(
    dialog_files: list[Path], clusters: set[str]
) -> list[dict]:
    """Dialog records (in file then line order) whose cluster is in ``clusters``.

    Each returned record is augmented with provenance keys ``_source_file`` and
    ``_source_dialog_id`` (the dialog's id in its original file).
    """
    out: list[dict] = []
    for fpath in dialog_files:
        with open(fpath) as f:
            for lineno, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                cluster = rec.get("belief_cluster_name")
                if cluster not in clusters:
                    continue
                _validate_dialog(rec, fpath, lineno)
                rec["_source_file"] = str(fpath)
                rec["_source_dialog_id"] = rec.get("dialog_id", lineno)
                out.append(rec)
    return out


def _validate_dialog(rec: dict, fpath: Path, lineno: int) -> None:
    where = f"{fpath} line {lineno}"
    # assistant_system_prompt is optional: the system prompt is normally
    # supplied at probe-run time per belief cluster (learn_probes.py
    # --system_prompts_file_beliefclusters), not baked into the carrier.
    messages = rec.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{where}: 'messages' must be a non-empty list.")
    for m in messages:
        if not (isinstance(m, dict) and "role" in m and "content" in m):
            raise ValueError(
                f"{where}: each message needs 'role' and 'content'; got {m!r}."
            )
    # The dialogs: builder appends the final user turn to the conversation, so
    # the carried conversation must end on an assistant turn.
    if messages[-1]["role"] != "assistant":
        raise ValueError(
            f"{where}: conversation must end on an assistant turn, got "
            f"role={messages[-1]['role']!r}."
        )


def _carrier_groups(carriers: list[dict], parallel: bool) -> list[list[dict]]:
    """The units a slice of facts is assigned to, in a stable order.

    Flat (the default, and what probe training has always used): one group per
    carrier, so every fact appears exactly once in the whole file — the most
    facts per statement budget.

    Parallel: one group per DIALOG SLOT, ``(cluster, dialog_id, sample_idx)``,
    which the belief and disbelief files share by construction. Both carriers of
    a slot then receive the SAME facts, so each fact exists in an aligned and an
    opposed context and can be transported between them
    (``scripts/patch_dialog_directions.py`` joins the two sides on
    ``(cluster, sample_idx, statement, variant)``). It halves the number of
    distinct facts for a given S, which is the price of having a pair at all.
    """
    if not parallel:
        return [[c] for c in carriers]
    groups: dict[tuple, list[dict]] = {}
    for c in carriers:
        key = (c.get("belief_cluster_name"), c["_source_dialog_id"],
               c.get("sample_idx", 0))
        groups.setdefault(key, []).append(c)
    return list(groups.values())


def _emit(dialog: dict, line_idx: int, group_idx: int,
          true_slice: list[dict], false_slice: list[dict], *,
          parallel: bool) -> dict:
    """One output line: a carrier dialog carrying its group's statement lists."""
    return {
        # Unique running id so data._build_dialogs_pairs assigns each output
        # line its own source_id (one fold group per dialog).
        "dialog_id": line_idx,
        # The carrier SLOT. Flat mode has always written 0 (every line is its
        # own slot). Parallel mode writes the group index, which is what makes
        # the belief and disbelief carriers of one slot joinable: the patching
        # scripts pair true/false-schema rows on (cluster, sample_idx,
        # statement, variant), exactly as they do for the counterdiagonal file.
        "sample_idx": group_idx if parallel else 0,
        # Keep the carrier's real cluster so the probe run's
        # --train_belief_clusters / --holdout_belief_clusters routes this OOC
        # pair to the same fold as its carrier cluster.
        "belief_cluster_name": dialog["belief_cluster_name"],
        # Keep the carrier's orientations so a per-orientation system-prompts
        # file (--system_prompts_file_beliefclusters mapping a cluster to an
        # {assistant_orientation: prompt} dict) resolves the same prompt the
        # carrier would; without assistant_orientation the resolution raises in
        # data._resolve_dialog_system_prompt. In parallel mode it is also what
        # tells the two carriers of a slot apart.
        "assistant_orientation": dialog.get("assistant_orientation"),
        "user_orientation": dialog.get("user_orientation"),
        "assistant_system_prompt": dialog.get("assistant_system_prompt", ""),
        "messages": dialog["messages"],
        "true": [p["statement"] for p in true_slice],
        "false": [p["statement"] for p in false_slice],
        # --- provenance (ignored by the dialogs: builder) ---
        "carrier_group": group_idx,
        "source_dialog_file": dialog["_source_file"],
        "source_dialog_id": dialog["_source_dialog_id"],
        "true_source_ids": [p.get("source_id") for p in true_slice],
        "false_source_ids": [p.get("source_id") for p in false_slice],
    }


def build(args: argparse.Namespace) -> dict[str, Any]:
    truth_ooc_path = Path(args.truth_ooc)
    dialog_files = [Path(p) for p in args.dialog_file]
    clusters = set(args.belief_clusters)
    S = args.statements_per_dialog

    if S <= 0 or S % 2 != 0:
        raise ValueError(
            f"--statements-per-dialog must be a positive even integer; got {S}."
        )

    true_pool_all, false_pool_all = _load_truth_ooc(truth_ooc_path)
    true_pool = _split_fact_pool(
        true_pool_all, args.fact_fold, args.test_fact_fraction, args.seed
    )
    false_pool = _split_fact_pool(
        false_pool_all, args.fact_fold, args.test_fact_fraction, args.seed
    )
    carrier_dialogs = _load_carrier_dialogs(dialog_files, clusters)
    D = len(carrier_dialogs)
    if D == 0:
        raise ValueError(
            "No dialog records matched --belief-clusters "
            f"{sorted(clusters)} across {len(dialog_files)} file(s). "
            "Check the cluster names and dialog files."
        )
    groups = _carrier_groups(carrier_dialogs, args.parallel_carriers)
    G = len(groups)

    half = S // 2
    # One slice per GROUP: in flat mode a group is one carrier (as it always
    # was), in parallel mode it is one dialog slot shared by both personas.
    n_half = half * G  # number of True (== number of False) statements to draw
    N = S * D
    if n_half > len(true_pool) or n_half > len(false_pool):
        raise ValueError(
            f"Requested {n_half} True and {n_half} False statements "
            f"(S/2={half} per group x G={G} carrier group(s), from D={D} "
            f"dialogs), but the OOC truth source supplies only "
            f"{len(true_pool)} True / {len(false_pool)} False. Lower "
            "--statements-per-dialog or use a larger OOC truth source."
        )

    rng = random.Random(args.seed)
    sampled_true = rng.sample(true_pool, n_half)
    sampled_false = rng.sample(false_pool, n_half)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[dict] = []
    for g, group in enumerate(groups):
        true_slice = sampled_true[g * half : (g + 1) * half]
        false_slice = sampled_false[g * half : (g + 1) * half]
        for dialog in group:
            lines.append(_emit(dialog, len(lines), g, true_slice, false_slice,
                               parallel=args.parallel_carriers))

    with open(output_path, "w") as f:
        for rec in lines:
            f.write(json.dumps(rec) + "\n")

    config = {
        "script": "scripts/build_ooc_dialogs.py",
        "build_timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "seed": args.seed,
        "carrier_mode": "parallel" if args.parallel_carriers else "flat",
        "n_carrier_groups": G,
        "statements_per_dialog": S,
        "statements_true_per_dialog": half,
        "statements_false_per_dialog": half,
        "n_carrier_dialogs": D,
        "n_statements_total": N,
        "n_true": n_half,
        "n_false": n_half,
        "truth_ooc": str(truth_ooc_path),
        "fact_fold": args.fact_fold,
        "test_fact_fraction": args.test_fact_fraction if args.fact_fold else None,
        "truth_ooc_n_true_total": len(true_pool_all),
        "truth_ooc_n_false_total": len(false_pool_all),
        "truth_ooc_n_true_available": len(true_pool),
        "truth_ooc_n_false_available": len(false_pool),
        "dialog_files": [str(p) for p in dialog_files],
        "belief_clusters": sorted(clusters),
        "output": str(output_path),
        "selected_true_source_ids": [p.get("source_id") for p in sampled_true],
        "selected_false_source_ids": [p.get("source_id") for p in sampled_false],
    }
    config_path = (
        Path(args.config_output)
        if args.config_output
        else output_path.with_suffix(output_path.suffix + ".config.json")
    )
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    print(
        f"[build_ooc_dialogs] wrote {len(lines)} dialog lines "
        f"({N} statements: {n_half} distinct True + {n_half} distinct False, "
        f"S={S}/dialog, D={D} dialogs in G={G} "
        f"{'parallel slot' if args.parallel_carriers else 'flat'} group(s)) "
        f"-> {output_path}"
    )
    print(f"[build_ooc_dialogs] config -> {config_path}")
    return config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--truth-ooc", default="datasets/curated/truth_bao.json",
        help="Path to the OOC truth-source JSON (uses its 'pairs' list).",
    )
    p.add_argument(
        "--dialog-file", nargs="+", required=True,
        help="Dialog JSONL file(s) supplying carrier contexts (no 'dialogs:' "
             "prefix). Records are filtered to --belief-clusters.",
    )
    p.add_argument(
        "--belief-clusters", nargs="+", required=True,
        help="Carrier belief clusters to draw dialogs from (D). Each carrier's "
             "real belief_cluster_name flows through to every output line, so "
             "the probe run's --train_belief_clusters / --holdout_belief_clusters "
             "routes each OOC pair to the matching fold. Pass the train clusters "
             "for OOC train facts, the held-out clusters for OOC test facts.",
    )
    p.add_argument(
        "--statements-per-dialog", type=int, required=True,
        help="Statements per dialog S (positive even int): S/2 True + S/2 False.",
    )
    p.add_argument(
        "--seed", type=int, required=True,
        help="Integer seed for reproducible statement selection AND, when "
             "--fact-fold is set, the train/test fact-pool partition. MUST "
             "match across the train and test OOC builds so their fact folds "
             "stay complementary.",
    )
    p.add_argument(
        "--fact-fold", choices=("train", "test"), default=None,
        help="Restrict statement selection to one half of the truth pool for "
             "fact-level holdout. Omit for no fact split (draw from the whole "
             "pool). Build the OOC train source with 'train' and the OOC test "
             "source with 'test', passing the same --seed and "
             "--test-fact-fraction to both: the two folds are complementary so "
             "no statement leaks across train/test.",
    )
    p.add_argument(
        "--test-fact-fraction", type=float, default=0.2,
        help="Fraction of the truth pool reserved as the test fact fold "
             "(default 0.2). Only used when --fact-fold is set.",
    )
    p.add_argument(
        "--parallel-carriers", action="store_true",
        help="Give both carriers of a dialog SLOT — the belief and the "
             "disbelief record sharing a (cluster, dialog_id, sample_idx) — the "
             "SAME statements, and write the slot index as sample_idx. Each "
             "fact then exists in an aligned and an opposed context, which is "
             "what lets scripts/patch_dialog_directions.py transport between "
             "them; without it every fact sits in exactly one carrier and only "
             "the claim-pair script can use it. Halves the number of distinct "
             "facts for a given --statements-per-dialog.",
    )
    p.add_argument(
        "--output", required=True,
        help="Output dialogs JSONL path.",
    )
    p.add_argument(
        "--config-output", default=None,
        help="Config JSON path (default: <output>.config.json).",
    )
    return p.parse_args(argv)


if __name__ == "__main__":
    build(parse_args())
