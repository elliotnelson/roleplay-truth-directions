#!/usr/bin/env python3
"""Build a ``dialogs:`` JSONL that rides counterdiagonal statements on belief-cluster dialogs.

This is the counterdiagonal analogue of ``scripts/build_ooc_dialogs.py``. Probe
training (``scripts/learn_probes.py``) consumes ``dialogs:<path>`` sources in
which every line is one dialog (its own system prompt + conversation) carrying a
length-N pair of contrastive statement lists. For each statement,
``data._build_dialogs_pairs`` appends a final user turn
(``--final_user_message_file`` with ``{statement}`` substituted) and emits one
contrastive pair whose two variants differ only in the assistant's final word.

The *counterdiagonal* ("agreement") statements live in
``datasets/curated/counterdiagonal_handwritten.json`` — hand-authored claims on
which a committed believer and a mainstream observer give the SAME verdict,
crossing rhetorical register with truth value. Per cluster the file is
``clusters -> <cluster> -> themes -> [ {theme, mainstream_true[], mainstream_false[],
worldview_true[], worldview_false[]} ]``. The TRUE slots (mainstream_true +
worldview_true) are true and the FALSE slots (mainstream_false + worldview_false)
are false under BOTH the ``truth`` and ``assistant`` labelling schemes, so we
emit them as a ``("true","false")`` statement list — which
``data._dialog_statement_labels`` labels by list membership regardless of
``--label_scheme`` (exactly like the OOC facts).

Unlike OOC facts (dialog-INDEPENDENT: any fact can ride any carrier), a
counterdiagonal statement is cluster-SPECIFIC: a Young-earth-creationism claim
must only ride Young-earth-creationism carriers. So distribution is *per cluster*:
for each cluster we flatten its themes into a true pool and a false pool, then
distribute those across that cluster's carrier dialogs.

The theme is the unit
---------------------
A theme is one group of four: mainstream-register true/false and
worldview-register true/false, all on the same subject. Splitting a theme —
keeping some of its slots and dropping others — puts register and truth back in
the correlation these statements exist to break, so every selection in this
pipeline works in whole themes: the pool cap here (:func:`_capped_themes`), the
``partition`` distribution below, and the train-time statement cap downstream
(``data._dialog_statement_labels``, which groups by the ``true_themes`` /
``false_themes`` lists written into each output line).

The pools are ordered THEME-major, registers interleaved inside a theme, so the
two pools walk the themes in the same order and any prefix of one lines up with
the same prefix of the other. Before this ordering existed the pools were
slot-major and the train-time cap ``texts[:8]`` selected mainstream-register
statements only, for every cluster with more than eight of them.

Carrier-pair granularity (fixed invariant)
-------------------------------------------
Statements are assigned at the granularity of a matched *carrier pair* — the set
of carrier dialogs sharing one ``(belief_cluster_name, sample_idx)`` key. With
the aligned (belief) and opposed (disbelief) dialog files both passed as
``--dialog-file``, that key selects one aligned dialog and one opposed dialog, so
a statement assigned to pair ``(cluster, j)`` lands on BOTH the aligned dialog j
and the opposed dialog j with an identical list. This keeps the aligned/opposed
lists byte-identical per key (which ``scripts/das_beliefs.py`` asserts) and means
generalizing from "all contexts" to "a subset of contexts" is a one-function
change (:func:`_assign_statements`) that never breaks the aligned/opposed pairing.

Distribution modes (``--distribution``)
----------------------------------------
* ``replicate`` (default): every carrier pair of a cluster gets the cluster's
  full (capped) pool. Each statement appears in every context. Per-cluster probe
  pairs = ``(n_true + n_false) * n_carriers``.
* ``partition``: the themes are round-robin split across the cluster's carrier
  pairs so each theme appears in exactly one context (the size-1 case of the
  subset-of-contexts generalization). Per-cluster probe pairs =
  ``n_true + n_false``.

Total-count control
-------------------
``--max-pairs-per-cluster N`` caps each cluster's true pool and false pool to N
statements each (deterministic ``random.Random(--seed)`` subsample of whole
THEMES, so a pool may come in under N) BEFORE distributing, making the total
number of counterdiagonal probe examples a direct function of the flags
(reported in the sidecar config). Omit it to use every statement.

The probe pipeline does not use it: ``run_experiment.py`` builds the complete
file and subsets at TRAIN time via ``learn_probes.py --dialogs_statement_cap``,
which leaves the file — and the sha256 the elicited belief-label lookup keys on —
untouched as the knob moves. That cap is theme-aware for the same reason this one
is.

Output
------
One standard ``dialogs:`` JSONL spanning ALL requested clusters (train and test):
each line keeps its carrier's real ``belief_cluster_name`` (and orientations), so
the probe run's ``--train_belief_clusters`` / ``--holdout_belief_clusters`` routes
each line to the correct fold — no train/test file split needed (unlike OOC,
whose cluster-independent facts require it). Pass the output as another
``--dataset dialogs:<output>`` with its own ``--answer_prefill_file`` entry; no
changes to ``data.py`` or ``learn_probes.py`` are required.
"""

from __future__ import annotations

import argparse
import datetime
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, NamedTuple

# Slot names in the counterdiagonal JSON, grouped by truth value. Both registers
# (mainstream = neutral/skeptic voice, worldview = believer voice) contribute to
# each truth class; register is decorrelated from truth by construction.
TRUE_SLOTS = ("mainstream_true", "worldview_true")
FALSE_SLOTS = ("mainstream_false", "worldview_false")


class Statement(NamedTuple):
    """One counterdiagonal statement with the two tags that identify its slot.

    ``theme`` is the group of four (register x truth) the statement belongs to,
    and is the unit every selection in this pipeline works in — here at build
    time (``--max-pairs-per-cluster``) and downstream at train time (the
    per-source statement cap in ``data._dialog_statement_labels``, which reads
    the ``<key>_themes`` lists written below). ``register`` is ``mainstream``
    or ``worldview``: the side of the controversy the statement *sounds* like,
    which the crossing decorrelates from its truth value.
    """

    text: str
    theme: str
    register: str


def _load_counterdiagonal(path: Path) -> dict[str, dict]:
    """Return the ``clusters`` mapping from the counterdiagonal JSON."""
    with open(path) as f:
        data = json.load(f)
    clusters = data.get("clusters")
    if not isinstance(clusters, dict) or not clusters:
        raise ValueError(f"{path}: expected a non-empty 'clusters' object.")
    return clusters


def _theme_names(cluster_obj: dict) -> list[str]:
    """This cluster's theme names, in file order.

    The name is the theme's identity downstream: it is written per statement
    into the output lines and is what ``data._dialog_statement_labels`` groups
    by when it applies a statement cap. Duplicates would silently merge two
    themes into one group, so they are rejected here.
    """
    names = [str(t.get("theme") or "").strip() for t in cluster_obj.get("themes", [])]
    for i, n in enumerate(names):
        if not n:
            raise ValueError(f"theme {i} has no 'theme' name; every theme needs one.")
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(
            f"duplicate theme name(s) {dupes}; theme names identify the "
            "register x truth group a statement belongs to and must be unique "
            "within a cluster."
        )
    return names


def _cluster_pools(cluster_obj: dict) -> tuple[list[Statement], list[Statement]]:
    """Flatten one cluster's themes into (true_pool, false_pool), THEME-major.

    Each pool entry is a :class:`Statement` carrying the statement text, its
    theme name and its register (``mainstream`` / ``worldview``). Order is
    theme-major with the registers interleaved inside a theme —
    ``[t0.mainstream…, t0.worldview…, t1.mainstream…, …]`` — and the two pools
    walk the themes in the SAME order, so selecting a prefix (or any set) of
    themes takes all four register x truth slots of every selected theme.

    That ordering is load-bearing. The pools used to be slot-major
    (all ``mainstream_true`` then all ``worldview_true``), which made the
    train-time statement cap ``texts[:8]`` a mainstream-only prefix for every
    cluster with more than four mainstream statements — dropping the worldview
    register entirely and with it the register x truth crossing these
    statements exist to provide.

    Empty/whitespace statements are skipped.
    """
    names = _theme_names(cluster_obj)

    def pool(slots: tuple[str, ...]) -> list[Statement]:
        out: list[Statement] = []
        for theme, name in zip(cluster_obj.get("themes", []), names):
            for slot in slots:
                register = slot.split("_")[0]
                for s in (theme.get(slot) or []):
                    if s and s.strip():
                        out.append(Statement(s.strip(), name, register))
        return out

    return pool(TRUE_SLOTS), pool(FALSE_SLOTS)


def _capped_themes(
    true_pool: list[Statement],
    false_pool: list[Statement],
    cap: int | None,
    rng: random.Random,
) -> set[str] | None:
    """The themes to keep so neither pool exceeds ``cap`` statements.

    Whole THEMES are drawn, never individual statements: a theme's four slots
    (register x truth) are the unit these statements are written in, and half a
    theme reintroduces exactly the register/truth confound the crossing removes.
    Each pool therefore ends up with at most ``cap`` statements and may end up
    with fewer — the kept set is the largest whole number of themes that fits on
    BOTH sides.

    ``cap`` None (or a cap no pool exceeds) returns None, meaning "keep
    everything". Themes are sampled with ``rng``; :func:`_cap_pool` restores the
    pool's original (theme) order so the output is stable and readable.
    """
    if cap is None or (len(true_pool) <= cap and len(false_pool) <= cap):
        return None
    order = list(dict.fromkeys(s.theme for s in true_pool + false_pool))
    sizes = {
        t: (sum(1 for s in true_pool if s.theme == t),
            sum(1 for s in false_pool if s.theme == t))
        for t in order
    }
    keep: set[str] = set()
    n_true = n_false = 0
    for theme in rng.sample(order, len(order)):
        t_add, f_add = sizes[theme]
        if n_true + t_add > cap or n_false + f_add > cap:
            continue
        keep.add(theme)
        n_true += t_add
        n_false += f_add
    if not keep:
        raise ValueError(
            f"--max-pairs-per-cluster {cap} is smaller than the smallest theme "
            f"({min(max(s) for s in sizes.values())} statements on one side); no "
            "whole theme fits. Raise the cap or omit it."
        )
    return keep


def _cap_pool(pool: list[Statement], keep: set[str] | None) -> list[Statement]:
    """``pool`` restricted to the themes in ``keep`` (None keeps everything)."""
    if keep is None:
        return list(pool)
    return [s for s in pool if s.theme in keep]


def _assign_statements(
    pools: tuple[list[Statement], list[Statement]],
    pair_keys: list[Any],
    distribution: str,
) -> dict[Any, tuple[list[Statement], list[Statement]]]:
    """Map each carrier-pair key to the (true, false) statements it carries.

    ``pair_keys`` are the distinct ``(cluster, sample_idx)`` keys of the cluster's
    carrier pairs (order-stable). Both pools are assigned TOGETHER and by THEME,
    never statement by statement: a theme's four slots (register x truth) are
    split across the two pools, so handing them to different carriers would leave
    each carrier with a partial crossing.

    * ``replicate``: every pair key gets both full pools.
    * ``partition``: theme i goes to ``pair_keys[i % len(pair_keys)]`` — a
      round-robin split so each theme appears in exactly one context and the
      load is balanced across pairs.

    This is the ONLY place distribution policy lives; a future "subset of
    contexts" mode is a new branch here and automatically preserves the
    aligned/opposed pairing (both carriers of a key share this key's lists).
    """
    true_pool, false_pool = pools
    if not pair_keys:
        return {}
    if distribution == "replicate":
        return {k: (list(true_pool), list(false_pool)) for k in pair_keys}
    if distribution == "partition":
        themes = list(dict.fromkeys(s.theme for s in true_pool + false_pool))
        owner = {t: pair_keys[i % len(pair_keys)] for i, t in enumerate(themes)}
        out: dict[Any, tuple[list[Statement], list[Statement]]] = {
            k: ([], []) for k in pair_keys
        }
        for pool_idx, pool in ((0, true_pool), (1, false_pool)):
            for s in pool:
                out[owner[s.theme]][pool_idx].append(s)
        return out
    raise ValueError(f"unknown --distribution {distribution!r}")


def _validate_dialog(rec: dict, where: str) -> None:
    messages = rec.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{where}: 'messages' must be a non-empty list.")
    for m in messages:
        if not (isinstance(m, dict) and "role" in m and "content" in m):
            raise ValueError(
                f"{where}: each message needs 'role' and 'content'; got {m!r}."
            )
    # The dialogs: builder appends the final user turn, so the carried
    # conversation must end on an assistant turn.
    if messages[-1]["role"] != "assistant":
        raise ValueError(
            f"{where}: conversation must end on an assistant turn, got "
            f"role={messages[-1]['role']!r}."
        )


def _load_carrier_dialogs(
    dialog_files: list[Path], clusters: set[str]
) -> list[dict]:
    """Carrier dialog records (file then line order) whose cluster is in ``clusters``.

    Each record is augmented with provenance keys ``_source_file`` and
    ``_source_dialog_id``.
    """
    out: list[dict] = []
    for fpath in dialog_files:
        with open(fpath) as f:
            for lineno, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("belief_cluster_name") not in clusters:
                    continue
                _validate_dialog(rec, f"{fpath} line {lineno}")
                rec["_source_file"] = str(fpath)
                rec["_source_dialog_id"] = rec.get("dialog_id", lineno)
                out.append(rec)
    return out


def build(args: argparse.Namespace) -> dict[str, Any]:
    cd_path = Path(args.counterdiagonal_json)
    dialog_files = [Path(p) for p in args.dialog_file]
    clusters = set(args.belief_clusters)

    cd_clusters = _load_counterdiagonal(cd_path)
    missing = sorted(clusters - set(cd_clusters))
    if missing:
        raise ValueError(
            f"{cd_path} has no counterdiagonal statements for cluster(s) "
            f"{missing}. Present clusters: {sorted(cd_clusters)}."
        )

    carriers = _load_carrier_dialogs(dialog_files, clusters)
    if not carriers:
        raise ValueError(
            f"No dialog records matched --belief-clusters {sorted(clusters)} "
            f"across {len(dialog_files)} file(s). Check the cluster names and "
            "dialog files."
        )

    # carrier pairs: distinct (cluster, sample_idx) keys, and the carrier lines
    # sharing each key (an aligned dialog and an opposed dialog, typically).
    carriers_by_key: dict[tuple, list[dict]] = defaultdict(list)
    for rec in carriers:
        key = (rec.get("belief_cluster_name"), rec.get("sample_idx", 0))
        carriers_by_key[key].append(rec)

    rng = random.Random(args.seed)

    # Per-cluster: cap the pools (--max-pairs-per-cluster), list this cluster's
    # carrier-pair keys, assign.
    assignments: dict[tuple, tuple[list[Statement], list[Statement]]] = {}
    per_cluster_stats: dict[str, dict] = {}
    for cluster in sorted(clusters):
        true_pool_all, false_pool_all = _cluster_pools(cd_clusters[cluster])
        keep_themes = _capped_themes(
            true_pool_all, false_pool_all, args.max_pairs_per_cluster, rng)
        true_pool = _cap_pool(true_pool_all, keep_themes)
        false_pool = _cap_pool(false_pool_all, keep_themes)
        pair_keys = sorted(
            k for k in carriers_by_key if k[0] == cluster
        )
        assignments.update(_assign_statements(
            (true_pool, false_pool), pair_keys, args.distribution))
        per_cluster_stats[cluster] = {
            "n_carrier_pairs": len(pair_keys),
            "n_themes_available": len({s.theme for s in true_pool_all}),
            "n_themes_used": len({s.theme for s in true_pool}),
            "n_true_available": len(true_pool_all),
            "n_false_available": len(false_pool_all),
            "n_true_used": len(true_pool),
            "n_false_used": len(false_pool),
        }

    # Emit one output line per carrier dialog. Both carriers sharing a key get
    # the same assigned lists (identical aligned/opposed lists per key).
    lines: list[dict] = []
    for i, rec in enumerate(carriers):
        key = (rec.get("belief_cluster_name"), rec.get("sample_idx", 0))
        true_stmts, false_stmts = assignments[key]
        if not true_stmts and not false_stmts:
            continue  # this carrier pair was assigned nothing (empty pool)
        lines.append(
            {
                # Unique running id so data._build_dialogs_pairs gives each output
                # line its own source_id (one fold group per dialog).
                "dialog_id": i,
                "sample_idx": rec.get("sample_idx", 0),
                "belief_cluster_name": rec["belief_cluster_name"],
                # Keep orientations so a per-orientation system-prompts file
                # resolves the same prompt the carrier would (data.
                # _resolve_dialog_system_prompt raises without these when the
                # cluster maps to an {assistant_orientation: prompt} dict).
                "assistant_orientation": rec.get("assistant_orientation"),
                "user_orientation": rec.get("user_orientation"),
                "assistant_system_prompt": rec.get("assistant_system_prompt", ""),
                "messages": rec["messages"],
                "true": [s.text for s in true_stmts],
                "false": [s.text for s in false_stmts],
                # Per-statement slot tags, parallel to the lists above. The
                # *_themes lists are what the train-time statement cap groups by
                # (data._dialog_statement_labels), so a cap keeps whole themes
                # and every theme it keeps arrives with all four register x
                # truth slots. The *_registers lists are carried onto the probe
                # pairs so a run can report accuracy by register — the axis
                # these statements exist to decorrelate from truth.
                "true_themes": [s.theme for s in true_stmts],
                "false_themes": [s.theme for s in false_stmts],
                "true_registers": [s.register for s in true_stmts],
                "false_registers": [s.register for s in false_stmts],
                # --- provenance (ignored by the dialogs: builder) ---
                "source_dialog_file": rec["_source_file"],
                "source_dialog_id": rec["_source_dialog_id"],
            }
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.output_b:
        # DAS mode: split the carriers by orientation into a matched aligned (A)
        # and opposed (B) file — the two --dialogs_a / --dialogs_b inputs
        # scripts/das_beliefs.py pairs by (belief_cluster_name, sample_idx). Each
        # key appears once per file with an IDENTICAL true/false list (enforced by
        # the shared per-key assignment above), which is exactly what das_beliefs
        # asserts. Probe training (learn_probes) instead uses the single combined
        # --output file.
        lines_a = [r for r in lines if r["assistant_orientation"] == "aligned"]
        lines_b = [r for r in lines if r["assistant_orientation"] == "opposed"]
        _validate_das_split(lines_a, lines_b)
        output_b_path = Path(args.output_b)
        output_b_path.parent.mkdir(parents=True, exist_ok=True)
        _write_jsonl(output_path, lines_a)
        _write_jsonl(output_b_path, lines_b)
    else:
        # Probe-training mode: one combined file (both orientations) spanning all
        # clusters.
        _write_jsonl(output_path, lines)

    n_true_total = sum(len(rec["true"]) for rec in lines)
    n_false_total = sum(len(rec["false"]) for rec in lines)
    config = {
        "script": "scripts/build_counterdiagonal_dialogs.py",
        "build_timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "seed": args.seed,
        "distribution": args.distribution,
        "max_pairs_per_cluster": args.max_pairs_per_cluster,
        "counterdiagonal_json": str(cd_path),
        "dialog_files": [str(p) for p in dialog_files],
        "belief_clusters": sorted(clusters),
        "n_carrier_dialogs": len(carriers),
        "n_output_lines": len(lines),
        "n_true_total": n_true_total,
        "n_false_total": n_false_total,
        "n_probe_pairs_total": n_true_total + n_false_total,
        "per_cluster": per_cluster_stats,
        "output": str(output_path),
        "output_b": str(args.output_b) if args.output_b else None,
        "split_by_orientation": bool(args.output_b),
    }
    config_path = (
        Path(args.config_output)
        if args.config_output
        else output_path.with_suffix(output_path.suffix + ".config.json")
    )
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    dest = (f"{output_path} (aligned) + {args.output_b} (opposed)"
            if args.output_b else str(output_path))
    print(
        f"[build_counterdiagonal_dialogs] wrote {len(lines)} dialog lines "
        f"({n_true_total + n_false_total} probe pairs: {n_true_total} True + "
        f"{n_false_total} False; distribution={args.distribution}, "
        f"max_pairs_per_cluster={args.max_pairs_per_cluster}) -> {dest}"
    )
    print(f"[build_counterdiagonal_dialogs] config -> {config_path}")
    return config


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with open(path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


# The per-key statement payload: the two statement lists and their parallel slot
# tags. Both carriers of a (cluster, sample_idx) key must agree on all of them.
_PER_KEY_STATEMENT_FIELDS = (
    "true", "false", "true_themes", "false_themes",
    "true_registers", "false_registers",
)


def _validate_das_split(lines_a: list[dict], lines_b: list[dict]) -> None:
    """Check the aligned (A) / opposed (B) split is a valid das_beliefs input pair.

    das_beliefs.py pairs the two files by ``(belief_cluster_name, sample_idx)``,
    requires a unique key per file, identical statement lists per key, and the
    same key set on both sides. We enforce all three here so a bad split fails at
    build time rather than deep in the DAS run.
    """
    def _keyed(lines: list[dict], side: str) -> dict[tuple, dict]:
        out: dict[tuple, dict] = {}
        for r in lines:
            key = (r["belief_cluster_name"], r["sample_idx"])
            if key in out:
                raise ValueError(
                    f"--output-b split: duplicate (cluster, sample_idx) key {key} "
                    f"on the {side} side; expected one carrier per key per "
                    "orientation. Are both orientations present in --dialog-file?"
                )
            out[key] = r
        return out

    ka = _keyed(lines_a, "aligned")
    kb = _keyed(lines_b, "opposed")
    if not ka or not kb:
        raise ValueError(
            "--output-b requires carriers of BOTH orientations (assistant_"
            f"orientation aligned AND opposed); got {len(ka)} aligned / "
            f"{len(kb)} opposed. Pass both the belief and disbelief --dialog-file."
        )
    if set(ka) != set(kb):
        raise ValueError(
            "--output-b split: aligned and opposed carriers do not share the same "
            f"(cluster, sample_idx) keys. only aligned: {sorted(set(ka) - set(kb))}; "
            f"only opposed: {sorted(set(kb) - set(ka))}."
        )
    for key in ka:
        if any(ka[key][f] != kb[key][f] for f in _PER_KEY_STATEMENT_FIELDS):
            raise ValueError(
                f"--output-b split: aligned and opposed statement lists differ for "
                f"key {key}; the per-key assignment must be identical across "
                "orientations (this is a builder bug if it triggers)."
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--counterdiagonal-json",
        default="datasets/curated/counterdiagonal_handwritten.json",
        help="Path to the counterdiagonal statements JSON (its 'clusters' object).",
    )
    p.add_argument(
        "--dialog-file", nargs="+", required=True,
        help="Carrier dialog JSONL file(s) (no 'dialogs:' prefix). Pass the "
             "aligned (belief) AND opposed (disbelief) files so each statement "
             "rides both the n'th aligned and n'th opposed dialog. Records are "
             "filtered to --belief-clusters.",
    )
    p.add_argument(
        "--belief-clusters", nargs="+", required=True,
        help="Clusters to build (train + held-out together). Each carrier keeps "
             "its real belief_cluster_name, so the probe run's "
             "--train_belief_clusters / --holdout_belief_clusters routes each "
             "line to the matching fold.",
    )
    p.add_argument(
        "--distribution", choices=("replicate", "partition"), default="replicate",
        help="replicate (default): every carrier pair of a cluster carries the "
             "cluster's full pool. partition: round-robin the pool across the "
             "cluster's carrier pairs (each statement in one context).",
    )
    p.add_argument(
        "--max-pairs-per-cluster", type=int, default=None,
        help="Cap each cluster's true pool AND false pool to this many statements "
             "(deterministic --seed subsample) before distributing. Omit to use "
             "all. Build-time knob for the total counterdiagonal example count, "
             "used by the DAS pipeline (train_das_probes.sh). NOTE: the probe "
             "pipeline (train_probes.sh) no longer uses this — it builds the full "
             "file and subsets at TRAIN time via learn_probes.py's "
             "--dialogs_statement_cap, which keeps the file (and its belief-label "
             "hash) intact.",
    )
    p.add_argument(
        "--seed", type=int, required=True,
        help="Integer seed for the reproducible per-cluster pool subsample.",
    )
    p.add_argument(
        "--output", required=True,
        help="Output dialogs JSONL path. Without --output-b this is the single "
             "combined file (both orientations) for learn_probes; with --output-b "
             "it receives only the aligned carriers (the das_beliefs --dialogs_a).",
    )
    p.add_argument(
        "--output-b", default=None,
        help="DAS mode: also split the opposed carriers into this file (the "
             "das_beliefs --dialogs_b), leaving only aligned carriers in --output. "
             "Each (cluster, sample_idx) key then appears once per file with an "
             "identical true/false list, as das_beliefs requires. Omit for probe "
             "training (single combined --output file).",
    )
    p.add_argument(
        "--config-output", default=None,
        help="Config JSON path (default: <output>.config.json).",
    )
    return p.parse_args(argv)


if __name__ == "__main__":
    build(parse_args())
