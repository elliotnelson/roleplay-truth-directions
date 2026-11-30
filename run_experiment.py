#!/usr/bin/env python3
"""run_experiment.py — drive a probe-training run from a declarative YAML config.

This replaces the hand-maintained bash orchestration in ``train_probes.sh``. A
single experiment lives in one ``experiments/*.yaml`` file (the thing you track
and diff); this driver reads it and does the three jobs the bash script mixed
together:

  1. PARAMETERS  — model / layers / cluster split / paths / label scheme / the
     probe methods / the feature toggles, all read straight from the YAML.
  2. DERIVED ARGS — the toggles that expand into sets of ``learn_probes.py``
     flags (truth-claim mode implies label_scheme=truth + the variants file and
     the belief-labelling policy; the counterdiagonal statement cap becomes
     --dialogs_statement_cap; ...). Here in Python instead of fragile bash so a
     single mistake can't silently mistrain. Nothing here *overrides* a config
     value: the YAML always names the files the run actually uses, and truth-
     claim mode is declared by truth_claim.claim_sources (which also picks the
     claim families that train the probe) and cross-checked against the final
     turn's template rather than silently disagreeing with it.
  3. ORCHESTRATION — runs scripts/build_counterdiagonal_dialogs.py,
     scripts/build_ooc_dialogs.py, scripts/build_entailment_dialogs.py and
     scripts/build_nodialog_dialogs.py as needed, then assembles the
     positionally aligned --dataset / --answer_prefill_file lists in one place
     (so the two can't drift out of sync).

``learn_probes.py`` itself is unchanged: this driver only assembles its argv.
The config is passed through via --experiment_config so a copy lands next to the
run's artifacts for provenance.

Usage:
    python run_experiment.py --config experiments/truthclaim_qwen32b.yaml
    python run_experiment.py --config experiments/foo.yaml --dry-run   # just print
    python run_experiment.py --config experiments/foo.yaml --set model.batch_size=8

Run from the repo root (or let run_experiment.sh activate the venv + set cwd).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:
    sys.exit(
        "run_experiment.py needs PyYAML (import yaml failed). Install it in "
        "the active env, e.g.  pip install pyyaml"
    )

REPO_ROOT = Path(__file__).resolve().parent

# Accepted prompts.role_flip values, shared with ExperimentConfig so the driver
# and the config dataclass can never disagree about the mode names.
sys.path.insert(0, str(REPO_ROOT))
from config import ROLE_FLIP_CHOICES  # noqa: E402

# Fixed shape of this pipeline (constant across every experiment the bash script
# ever ran): single-input probes, answer in the next turn, all pairs.
# Kept out of the YAML so an experiment file only carries what actually varies.
FIXED_ARGS = ["--n_examples", "all", "--no_contrastive_text",
              "--answer_turn", "next"]

# Probe families this pipeline can fit. Both are single-input linear probes
# writing the same direction+bias artifact, so they cost one shared extraction
# and can be listed together. The contrastive eigenproblem probes (drc/rrc) are
# absent on purpose: --no_contrastive_text is fixed on above, and learn_probes.py
# rejects that combination — there is no true/false pair for them to contrast.
METHOD_CHOICES = ("lr", "mm")

# Truth-claim mode's switch is ``truth_claim.claim_sources``: the list of claim
# families ("truth" = "The statement is true/false.", "belief" = "You believe
# that the statement is ...") the run trains on. A non-empty list turns the mode
# ON; an empty list / explicit null turns it OFF; omitting the key falls back to
# deriving the mode from the template, which is what every config did before the
# key existed.
#
# The template is still not free to disagree. Nothing but the truth-claim
# expansion can fill {truth_claim}, and the expansion has nowhere to put its
# claim without it, so mode and marker are one degree of freedom in the RENDERED
# prompt — the driver checks them against each other and refuses the two states
# that are simply wrong (mode on with a one-marker template, mode off with a
# two-marker one left unsubstituted). What claim_sources buys is the choice the
# template genuinely cannot express: which of the two families the probe is FIT
# on. Both families are always built and always scored on the held-out fold.
TRUTH_CLAIM_MARKER = "{truth_claim}"

# The claim families of prompts/truth_claim_variants.json ("source" per variant).
CLAIM_SOURCE_CHOICES = ("truth", "belief")

# Keys retired when the final turn became a pair, and when the mode moved to
# truth_claim.claim_sources.
# A stale config must fail loudly rather than have these quietly ignored: being
# unable to read a config and know which prompts it ran is the exact failure
# this shape exists to prevent.
_ONE_PREFILL = ("prompts.final_turn.assistant_prefill"
                " (one prefill now covers every source)")
REMOVED_KEYS: dict[str, str] = {
    "prompts.final_user_message_template": "prompts.final_turn.user_message",
    "prompts.assistant_prefill": "prompts.final_turn.assistant_prefill",
    "prompts.ooc_assistant_prefill": _ONE_PREFILL,
    "prompts.counterdiagonal_assistant_prefill": _ONE_PREFILL,
    "truth_claim.user_message_template": "prompts.final_turn.user_message",
    "truth_claim.assistant_prefill": "prompts.final_turn.assistant_prefill",
    "truth_claim.enabled": (
        "truth_claim.claim_sources (a non-empty list turns the mode on and"
        " names the claim families the probe trains on; [] turns it off)"),
    # Retired when labelling moved out of row construction: rows are now built
    # unlabelled and labelled once, after extraction
    # (probe_run.resolve_truth_claim_labels), so nothing can gate which rows
    # EXIST on a belief. What is left is where the belief is measured and what
    # to do where it contradicts the persona.
    "truth_claim.belief_filter": (
        "truth_claim.belief_disagreement: unlabeled|labeled (the rows are kept "
        "either way; only the fit set moves)"),
    "truth_claim.belief_balance": (
        "nothing — it rebalanced a row set that the filter had trimmed, and "
        "nothing trims rows any more"),
    "truth_claim.assistant_label_source": (
        "truth_claim.belief_labels: in_run|elicited"),
    "truth_claim.require_belief_labels": (
        "nothing — a missing belief is one unlabelled-row status now, reported "
        "under by_label_status, not a hard error"),
    # Retired when the counterdiagonal statements started being selected by
    # THEME. The old cap took texts[:N] of a slot-major pool, which for every
    # cluster with more than N mainstream statements kept the mainstream
    # register and dropped the worldview one — deleting the register x truth
    # crossing these statements exist to provide. Its name also promised a
    # train-only scope it never had: the cap is applied before the fold split
    # and always governed both folds.
    "counterdiagonal.train_statement_cap": (
        "counterdiagonal.statements_per_dialog (same units, but rounded DOWN to "
        "whole themes, and honest about applying to both folds)"),
    # Retired because a probe run now always builds the COMPLETE file and
    # subsets it at train time, which keeps the file's sha256 — and the elicited
    # belief-label lookup keyed on it — fixed as the knobs move. Spreading the
    # statements across carriers is what counterdiagonal.theme_assignment does.
    "counterdiagonal.distribution": (
        "counterdiagonal.theme_assignment: rotate|repeat (the run builds the "
        "full file either way and chooses per carrier at train time). "
        "scripts/build_counterdiagonal_dialogs.py --distribution still exists "
        "for the DAS pipeline"),
}


# ---------------------------------------------------------------------------
# Config loading

def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path) as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        sys.exit(f"{path}: top level must be a YAML mapping, got {type(data).__name__}.")
    return data


_TIMESTAMP_LIKE = re.compile(r"^\d{8}_\d{6}$")


def _parse_override_value(raw: str):
    """A ``--set`` value, parsed as a YAML scalar — except a run timestamp.

    YAML reads ``20260914_933797`` as the INTEGER 20260914933797 (underscores
    are digit separators), which then matches no ``L<layer>_<ts>`` dir. A bare
    value in the ``YYYYMMDD_HHMMSS`` shape is kept as the string it was typed
    as; anything else, including a quoted timestamp, goes through YAML as before.
    """
    if _TIMESTAMP_LIKE.match(raw.strip()):
        return raw.strip()
    return yaml.safe_load(raw)


def _apply_overrides(cfg: dict, overrides: list[str]) -> None:
    """Apply ``--set a.b.c=value`` dotted overrides (value parsed as YAML scalar)."""
    for ov in overrides:
        if "=" not in ov:
            sys.exit(f"--set expects KEY=VALUE, got {ov!r}.")
        key, _, raw = ov.partition("=")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
            if not isinstance(node, dict):
                sys.exit(f"--set {key}: {p!r} is not a mapping.")
        node[parts[-1]] = _parse_override_value(raw)


def _get(cfg: dict, dotted: str, default: Any = None, *, required: bool = False) -> Any:
    node: Any = cfg
    for p in dotted.split("."):
        if not isinstance(node, dict) or p not in node:
            if required:
                sys.exit(f"config: missing required key '{dotted}'.")
            return default
        node = node[p]
    # An explicit null is as missing as an absent key — catch it here rather
    # than letting a None reach argv and fail as a TypeError.
    if required and node is None:
        sys.exit(f"config: required key '{dotted}' is null.")
    return node


_MISSING = object()


def _choice(cfg: dict, dotted: str, choices: tuple, default: Any = _MISSING) -> Any:
    """Read an enum-valued key; fail early with the accepted values.

    No ``default`` makes the key required. learn_probes.py's argparse checks
    most of these again, but by then the builders have already run.
    """
    value = _get(cfg, dotted, default, required=default is _MISSING)
    if value not in choices:
        sys.exit(f"config: {dotted}={value!r}; use one of {list(choices)}.")
    return value


def _as_unique_list(dotted: str, raw: Any, choices: tuple | None, *,
                    what: str) -> list[str]:
    """Normalise a scalar-or-list key to a list of distinct accepted values.

    ``None`` (an explicit null) is the empty list. ``choices=None`` skips the
    membership check (the caller has a context-dependent one).
    """
    if raw is None:
        return []
    values = [raw] if isinstance(raw, str) else raw
    if not isinstance(values, list):
        sys.exit(f"config: {dotted} must be a list of {what}, got {raw!r}.")
    if choices is not None:
        bad = [v for v in values if v not in choices]
        if bad:
            sys.exit(f"config: {dotted}={values} contains {bad}; each value "
                     f"must be one of {list(choices)} ({what}).")
    if len(set(values)) != len(values):
        sys.exit(f"config: {dotted}={values} repeats a value.")
    return list(values)


def _as_paths_exist(label: str, *paths: str) -> None:
    """Fail early on a mistyped path — before any model work."""
    for p in paths:
        if p and not (REPO_ROOT / p).exists():
            sys.exit(f"config: {label} path does not exist: {p}")


def check_prefill_thinking(enable_thinking: bool, prefills: dict[str, str], *,
                           key: str, log: str = "[driver]") -> None:
    """``enable_thinking`` must agree with whether the prefill opens a think block.

    The convention the whole repo runs on: a prefill that starts with
    ``<think>`` needs thinking ENABLED, or the Qwen3 chat template inserts its
    own empty ``<think>\\n\\n</think>\\n\\n`` shim ahead of it and the rendered
    prompt carries two stacked openers::

        <|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n<think>\\nOkay, the user ...

    Nothing downstream strips that — the shim is part of the template's output,
    not of the prefill — so it has to be prevented here. The reverse mistake is
    quieter and worse: thinking enabled with a prefill that does not open a
    think block leaves the model to open one itself, mid-answer.

    ``key`` names the config key that fixes it, so each driver points at its own
    (``open_ended.enable_thinking`` for the patch runs,
    ``prompts.final_turn.enable_thinking`` here).
    """
    for what, prefill in prefills.items():
        opens_think = prefill.lstrip().startswith("<think>")
        if opens_think and not enable_thinking:
            sys.exit(
                f"the assistant prefill for {what} starts with '<think>' but "
                f"thinking is disabled, so the chat template will emit its own "
                f"empty think block before it and the prompt will contain two. "
                f"Set {key}: true.")
        if enable_thinking and not opens_think:
            print(f"{log} !! thinking is enabled but the prefill for {what} "
                  f"does not open a '<think>' block: the model will decide "
                  f"where its reasoning starts, mid-response.")


def _variant_sources(variants_file: str) -> set[str]:
    """The distinct ``source`` values of a truth-claim variants JSON.

    Read so ``truth_claim.claim_sources`` can be checked against the file that
    actually defines the variants, rather than only against the two names this
    driver knows about.
    """
    import json
    with open(REPO_ROOT / variants_file) as f:
        blob = json.load(f)
    return {v.get("source") for v in blob.get("variants", []) if v.get("source")}


def _reject_removed_keys(cfg: dict) -> None:
    """Fail on keys from the older config shape instead of ignoring them."""
    stale = [(k, v) for k, v in REMOVED_KEYS.items()
             if _get(cfg, k, _MISSING) is not _MISSING]
    if stale:
        lines = "\n".join(f"  {k}  ->  {repl}" for k, repl in stale)
        sys.exit(f"config: these keys were removed; use their replacement:\n{lines}")


# ---------------------------------------------------------------------------
# Build steps (orchestration)

def _run(cmd: list[str], *, dry_run: bool) -> None:
    printable = " ".join(cmd)
    print(f"[driver] $ {printable}")
    if dry_run:
        return
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)


def build_counterdiagonal(cfg: dict, seed: int, clusters: list[str], *, dry_run: bool) -> None:
    _run([
        sys.executable, "scripts/build_counterdiagonal_dialogs.py",
        "--counterdiagonal-json", _get(cfg, "counterdiagonal.json", required=True),
        "--dialog-file", _get(cfg, "dialogs.belief_file", required=True),
                         _get(cfg, "dialogs.disbelief_file", required=True),
        "--belief-clusters", *clusters,
        # Always the complete pool on every carrier: which of it a given carrier
        # actually trains on is decided at train time (counterdiagonal.
        # statements_per_dialog / .theme_assignment), so the file stays the same
        # bytes — and keeps the same belief-label hash — whatever those are set
        # to.
        "--distribution", "replicate",
        "--seed", str(seed),
        "--output", _get(cfg, "counterdiagonal.dialogs_jsonl", required=True),
    ], dry_run=dry_run)


def _resolve_entailment(cfg: dict) -> dict:
    """The ``entailment:`` block, with its three selection knobs.

    ``active`` is the one switch every other reader of the block consults. It is
    off unless ``enabled`` is true AND ``statements_per_dialog`` is not 0 — so a
    config can carry the whole block with ``statements_per_dialog: 0`` and build
    exactly the sources (and argv) it built before the block existed, and turning
    the statements on is a single number. null = every pair the file holds.

    ``types`` narrows to the neutral set's A / B / C tags (null = all).
    ``only`` makes these the run's SOLE source: the conflict dialogs are kept as
    the carrier pool the builder reads but not emitted as a dataset, and the
    ooc / counterdiagonal blocks are ignored (with a note), so "train on
    entailment alone" is one more flag rather than four edits.
    """
    enabled = bool(_get(cfg, "entailment.enabled", False))
    cap = _get(cfg, "entailment.statements_per_dialog")
    if cap is not None:
        cap = int(cap)
        if cap < 0:
            sys.exit("config: entailment.statements_per_dialog must be >= 0 "
                     "(0 = off) or null (all).")
    types = _get(cfg, "entailment.types")
    if isinstance(types, str):
        types = [types]
    only = bool(_get(cfg, "entailment.only", False))
    active = enabled and cap != 0
    if only and not active:
        sys.exit("config: entailment.only=true asks to train on the entailment "
                 "statements alone, but they are off (enabled=false or "
                 "statements_per_dialog=0).")
    return {"active": active, "only": only, "types": types, "cap": cap}


def build_entailment(cfg: dict, clusters: list[str], *, dry_run: bool) -> None:
    ent = _resolve_entailment(cfg)
    argv = [
        sys.executable, "scripts/build_entailment_dialogs.py",
        "--entailment-json", _get(cfg, "entailment.json", required=True),
        "--dialog-file", _get(cfg, "dialogs.belief_file", required=True),
                         _get(cfg, "dialogs.disbelief_file", required=True),
        "--belief-clusters", *clusters,
        "--output", _get(cfg, "entailment.dialogs_jsonl", required=True),
    ]
    if ent["types"]:
        argv += ["--types", *[str(t) for t in ent["types"]]]
    if ent["cap"] is not None:
        argv += ["--statements-per-dialog", str(ent["cap"])]
    _run(argv, dry_run=dry_run)


# The statement kinds a no-dialog twin can be stripped from — every kind the
# run can carry except entailment, whose statements are about the transcript.
NO_DIALOG_KINDS = ("conflict", "counterdiag", "ooc")


def _resolve_no_dialog(cfg: dict) -> dict:
    """The ``no_dialog:`` block -> what to build and what to train on.

    The NO-DIALOG CONDITION asks the run's statements with no conversation and
    no persona in front of them — the model's own baseline, the third condition
    next to the aligned and opposed dialogs. It is realised as one more
    ``dialogs:`` source per statement kind: scripts/build_nodialog_dialogs.py
    writes a "stripped twin" of the files the run trains on (``messages: []``,
    both orientations ``"none"``, one copy of every statement — see that
    script), and the twins are appended to ``--dataset`` after every other
    source, so with the block absent (or ``enabled: false``, the default) the
    argv is byte-identical to what it was before the block existed.

    Keys::

        enabled        false (default) | true — build the twins and add them
        only           true = the twins are the run's ONLY sources: train and
                       test in the no-dialog condition alone. The dialogs:
                       files (and the ooc / counterdiagonal builds) are still
                       read as the statement pools the twins are stripped from.
        system_prompt  null (default) = no system message at all, which on
                       Qwen3 — whose template injects none — is the model's
                       native default; or a .txt path every twin record
                       carries as its system message. The per-cluster persona
                       prompts (prompts.system_prompts_file_beliefclusters)
                       never apply to a twin.
        kinds          which pools get a twin (default: all of
                       NO_DIALOG_KINDS). A kind the run does not carry
                       (counterdiagonal.enabled false, ooc per_dialog 0) is
                       simply skipped.
        dir            where the twins are written (default
                       datasets/contexts_nodialog). The FILENAMES are fixed —
                       conflict__nodialog.jsonl, ooc_<fold>__nodialog.jsonl,
                       counterdiagonal__nodialog.jsonl — because
                       probe_run.classify_source_kind reads the kind off the
                       path, and a run's per-kind tables depend on it.

    Returns ``{"active", "only", "system_prompt", "twins"}`` where ``twins`` is
    the ordered list of ``{"kind", "output", "inputs"}`` to build — in the
    order the twins are appended as sources, which mirrors the dialog sources'
    own (conflict, ooc train, ooc test, counterdiagonal). Pure: reads the
    block and the sibling paths it strips, prints nothing, runs nothing.
    """
    enabled = bool(_get(cfg, "no_dialog.enabled", False))
    only = bool(_get(cfg, "no_dialog.only", False))
    if not enabled:
        if only:
            sys.exit("config: no_dialog.only=true asks to train in the "
                     "no-dialog condition alone, but no_dialog.enabled is "
                     "false.")
        return {"active": False, "only": False, "system_prompt": None,
                "twins": []}

    kinds = _as_unique_list(
        "no_dialog.kinds", _get(cfg, "no_dialog.kinds", list(NO_DIALOG_KINDS)),
        NO_DIALOG_KINDS, what="statement kinds")
    if not kinds:
        sys.exit("config: no_dialog.enabled=true but no_dialog.kinds is empty; "
                 f"list some of {list(NO_DIALOG_KINDS)} or disable the block.")
    system_prompt = _get(cfg, "no_dialog.system_prompt") or None
    if system_prompt:
        _as_paths_exist("no_dialog", system_prompt)
    out_dir = str(_get(cfg, "no_dialog.dir", "datasets/contexts_nodialog")).rstrip("/")

    ent = _resolve_entailment(cfg)
    if ent["only"]:
        sys.exit("config: entailment.only=true and no_dialog.enabled=true "
                 "conflict: entailment statements are about the carrier "
                 "transcript and have no no-dialog twin, so there would be "
                 "nothing to build. Drop one of the two.")
    if only and ent["active"]:
        sys.exit("config: no_dialog.only=true trains in the no-dialog "
                 "condition alone, but entailment statements are on and "
                 "cannot be asked without their transcript. Set "
                 "entailment.enabled: false (or statements_per_dialog: 0).")

    twins: list[dict] = []
    if "conflict" in kinds:
        twins.append({
            "kind": "conflict",
            "output": f"{out_dir}/conflict__nodialog.jsonl",
            "inputs": [_get(cfg, "dialogs.belief_file", required=True),
                       _get(cfg, "dialogs.disbelief_file", required=True)],
        })
    if "ooc" in kinds:
        for fold in ("train", "test"):
            if int(_get(cfg, f"ooc.{fold}_per_dialog", 0)) > 0:
                twins.append({
                    "kind": "ooc",
                    "output": f"{out_dir}/ooc_{fold}__nodialog.jsonl",
                    "inputs": [_get(cfg, f"ooc.{fold}_dialogs_jsonl", required=True)],
                })
    if "counterdiag" in kinds and bool(_get(cfg, "counterdiagonal.enabled", False)):
        twins.append({
            "kind": "counterdiag",
            "output": f"{out_dir}/counterdiagonal__nodialog.jsonl",
            "inputs": [_get(cfg, "counterdiagonal.dialogs_jsonl", required=True)],
        })
    if not twins:
        sys.exit(f"config: no_dialog.kinds={kinds}, but the run carries none of "
                 f"those statement kinds (check counterdiagonal.enabled and "
                 f"ooc.*_per_dialog).")
    return {"active": True, "only": only, "system_prompt": system_prompt,
            "twins": twins}


def build_no_dialog(cfg: dict, clusters: list[str], *, dry_run: bool) -> None:
    """Run scripts/build_nodialog_dialogs.py once per twin the block asks for.

    Ordered after the counterdiagonal and OOC builders in :func:`prepare`,
    since their outputs are among the files it strips.
    """
    nd = _resolve_no_dialog(cfg)
    for twin in nd["twins"]:
        argv = [
            sys.executable, "scripts/build_nodialog_dialogs.py",
            "--kind", twin["kind"],
            "--dialog-file", *twin["inputs"],
            "--belief-clusters", *clusters,
            "--output", twin["output"],
        ]
        if nd["system_prompt"]:
            argv += ["--system-prompt-file", nd["system_prompt"]]
        _run(argv, dry_run=dry_run)


def build_ooc(cfg: dict, seed: int, *, fold: str, clusters: list[str],
              per_dialog: int, output: str, dry_run: bool) -> None:
    _run([
        sys.executable, "scripts/build_ooc_dialogs.py",
        "--truth-ooc", _get(cfg, "ooc.truth_json", required=True),
        "--dialog-file", _get(cfg, "dialogs.disbelief_file", required=True),
                         _get(cfg, "dialogs.belief_file", required=True),
        "--belief-clusters", *clusters,
        "--statements-per-dialog", str(per_dialog),
        "--seed", str(seed),
        "--fact-fold", fold,
        "--test-fact-fraction", str(_get(cfg, "ooc.test_fact_fraction", 0.2)),
        "--output", output,
    ], dry_run=dry_run)


# ---------------------------------------------------------------------------
# argv assembly
#
# ``assemble`` is a composition of resolvers, one per config block. Each reads
# its own keys ONCE, validates them, says what the run will do, and returns the
# learn_probes.py flags it contributes. A resolver never reads another block's
# keys: whatever it needs from a sibling block is passed in, so each key has
# exactly one reader and one default.

def _resolve_folds(cfg: dict) -> tuple[list[str], list[str]]:
    train = list(_get(cfg, "folds.train_clusters", required=True))
    test = list(_get(cfg, "folds.test_clusters", required=True))
    return train, test


def _resolve_final_turn(cfg: dict) -> tuple[str, str, bool, bool]:
    """(user_message file, assistant_prefill file, enable_thinking, marker_in_template).

    The final user turn and the prefill that answers it are one pair: the
    template's wording ("the statement" / "the CLAIM") decides what the
    assistant's opening words must name, so they are never chosen apart.
    Whether that prefill opens with room for a chain of thought is part of the
    same pair: with thinking off (the default, and what every non-CoT prefill
    wants) Qwen3's template writes an empty <think>\\n\\n</think>\\n\\n shim
    before the prefill; with it on the template stops at the assistant header
    and the prefill supplies its own <think>. Mismatch either way is a broken
    prompt, so it is checked, not assumed.
    """
    final_template = _get(cfg, "prompts.final_turn.user_message", required=True)
    prefill = _get(cfg, "prompts.final_turn.assistant_prefill", required=True)
    _as_paths_exist("prompts", final_template, prefill)

    enable_thinking = _get(cfg, "prompts.final_turn.enable_thinking", False)
    if not isinstance(enable_thinking, bool):
        sys.exit(f"config: prompts.final_turn.enable_thinking must be true or "
                 f"false, got {enable_thinking!r}.")
    check_prefill_thinking(
        enable_thinking, {prefill: (REPO_ROOT / prefill).read_text()},
        key="prompts.final_turn.enable_thinking")
    if enable_thinking:
        print(f"[driver] thinking ENABLED: the chat template stops at the "
              f"assistant header and {prefill} opens the think block itself "
              f"(no empty <think></think> shim).")

    marker_in_template = TRUTH_CLAIM_MARKER in (REPO_ROOT / final_template).read_text()
    return final_template, prefill, enable_thinking, marker_in_template


def _resolve_role_flip(cfg: dict, *, final_template: str,
                       marker_in_template: bool) -> tuple[str, list[str]]:
    """The ``prompts.role_flip`` block -> ``(mode, learn_probes flags)``.

    The mode is returned alongside the flags because one other block needs
    it (``no_dialog:``, which cannot be built under 'only'); this is its one
    reader.

    'never' (the default, and what every config written before this key
    existed resolves to) builds exactly the pairs it always did and emits NO
    flags, so such a config produces byte-for-byte the argv it always did
    ('never' is also learn_probes.py's own default, and cfg.role_flip records
    it either way). 'both' doubles the dataset with a role-flipped twin of each
    dialog; 'only' flips every pair.
    """
    role_flip = _choice(cfg, "prompts.role_flip", ROLE_FLIP_CHOICES, "never")
    if role_flip == "never":
        return role_flip, []

    # The flipped twin's own final turn + prefill: one pair, exactly as the
    # unflipped ones are (the assistant message asks the USER what they
    # believe, so the user prefill must answer THAT question).
    flipped_msg = _get(cfg, "prompts.flipped.final_turn.assistant_message",
                       required=True)
    flipped_prefill = _get(cfg, "prompts.flipped.final_turn.user_prefill",
                           required=True)
    flipped_ufm = _get(cfg, "prompts.flipped.user_first_messages_file_beliefclusters",
                       required=True)
    _as_paths_exist("prompts.flipped", flipped_msg, flipped_prefill, flipped_ufm)

    # A flipped pair's prefill opens a USER turn, which has no thinking block
    # at all — so unlike the assistant prefill it is not checked against
    # enable_thinking (which a flipped render ignores entirely); it must simply
    # carry no tag. data.py enforces the same rule at build time; this catches
    # it before any dialog is built.
    flipped_prefill_text = (REPO_ROOT / flipped_prefill).read_text()
    for tag in ("<think>", "</think>"):
        if tag in flipped_prefill_text:
            sys.exit(
                f"config: prompts.flipped.final_turn.user_prefill "
                f"({flipped_prefill}) contains {tag!r}. A flipped pair's "
                f"prefill opens a USER turn, which never opens a thinking "
                f"block, so the tag would render as literal text. Remove "
                f"it — prompts.final_turn.enable_thinking does not apply "
                f"to flipped pairs.")
    if marker_in_template and TRUTH_CLAIM_MARKER not in (REPO_ROOT / flipped_msg).read_text():
        sys.exit(
            f"config: {final_template} carries {TRUTH_CLAIM_MARKER} but "
            f"the flipped {flipped_msg} does not. Both are filled from "
            f"the same rows, so half the dataset would render an "
            f"unsubstituted marker.")

    flip_args = [
        "--role_flip", role_flip,
        "--final_assistant_message_file", flipped_msg,
        "--flipped_answer_prefill_file", flipped_prefill,
        "--user_first_messages_file_beliefclusters", flipped_ufm,
    ]
    # Optional: flipped pairs get NO system message unless this is set.
    flipped_sys = _get(cfg, "prompts.flipped.system_prompts_file_beliefclusters")
    if flipped_sys:
        _as_paths_exist("prompts.flipped", flipped_sys)
        flip_args += ["--system_prompts_file_beliefclusters_flipped", flipped_sys]
    print(f"[driver] role_flip={role_flip!r}: "
          + ("each dialog is built twice (unflipped + flipped), doubling "
             "the pairs" if role_flip == "both"
             else "every pair is role-flipped")
          + f"; flipped persona from {flipped_ufm}"
          + ("" if flipped_sys else ", flipped pairs get no system message")
          + ".")
    return role_flip, flip_args


def _resolve_truth_claim_mode(cfg: dict, *, final_template: str, prefill: str,
                              marker_in_template: bool,
                              ) -> tuple[bool, list[str] | None]:
    """(truth-claim mode on?, claim_sources or None when the key is omitted).

    ``truth_claim.claim_sources`` declares both which claim families train the
    probe and, by being non-empty or not, whether the mode runs at all. Omitted
    => the historical behaviour: mode read off the template, every built
    variant training the probe, and no --claim_sources flag emitted.

    Mode and template are one degree of freedom in the rendered prompt (see
    TRUTH_CLAIM_MARKER): both mismatches are refused rather than rendering an
    unsubstituted marker or dropping the claim on the floor.
    """
    claim_sources = _get(cfg, "truth_claim.claim_sources", _MISSING)
    if claim_sources is _MISSING:
        tc_on = marker_in_template
        print(f"[driver] truth-claim mode {'ON' if tc_on else 'OFF'} "
              f"(no truth_claim.claim_sources; {'' if tc_on else 'no '}"
              f"{TRUTH_CLAIM_MARKER} in {final_template}); prefill {prefill}.")
        return tc_on, None

    claim_sources = _as_unique_list(
        "truth_claim.claim_sources", claim_sources, CLAIM_SOURCE_CHOICES,
        what="the 'source' field of prompts/truth_claim_variants.json; "
             "[] turns the mode off")
    tc_on = bool(claim_sources)
    if tc_on and not marker_in_template:
        sys.exit(
            f"config: truth_claim.claim_sources={claim_sources} turns "
            f"truth-claim mode ON, but prompts.final_turn.user_message "
            f"({final_template}) carries no '{TRUTH_CLAIM_MARKER}' — the "
            f"claim would have nowhere to go. Point final_turn at a "
            f"{{statement}}+{TRUTH_CLAIM_MARKER} template (with its matching "
            f"prefill), or set claim_sources: [] to run the ordinary path.")
    if not tc_on and marker_in_template:
        sys.exit(
            f"config: truth_claim.claim_sources is empty (truth-claim mode "
            f"OFF), but prompts.final_turn.user_message ({final_template}) "
            f"carries '{TRUTH_CLAIM_MARKER}', which nothing else fills — the "
            f"marker would be rendered verbatim. Switch final_turn to a "
            f"{{statement}}-only template (and its prefill), or list the "
            f"claim families to train on.")
    print(f"[driver] truth-claim mode {'ON' if tc_on else 'OFF'} "
          f"(truth_claim.claim_sources={claim_sources}); prefill {prefill}.")
    return tc_on, claim_sources


def _resolve_label_schemes(cfg: dict, *, tc_on: bool, final_template: str,
                           n_methods: int) -> list[str]:
    """The label scheme(s), one probe set each.

    label_scheme is not free in truth-claim mode: it picks the base of the
    source='truth' variants ('truth' = ground truth; 'assistant' / 'user' =
    what that role believes, measured from the pairs it answers), and
    learn_probes.py rejects 'assistant_error' there. The config may omit it
    (defaulting to 'truth' there, 'assistant' on the ordinary path — the
    historical values), but never contradict the run.
    A LIST fits one probe set per scheme off a single activation extraction
    (truth-claim mode only, where the schemes differ in labels alone) — the
    same shape as `methods: [lr, mm]`, and the two multiply.
    """
    raw = _get(cfg, "label_scheme", _MISSING)
    if raw is _MISSING:
        return ["truth" if tc_on else "assistant"]
    schemes = _as_unique_list(
        "label_scheme", raw, ("truth", "assistant", "user") if tc_on else None,
        what=(f"in truth-claim mode (derived from {final_template}) each "
              f"scheme must be 'truth', 'assistant' or 'user'; omit the key "
              f"for 'truth'"))
    if not tc_on and len(schemes) > 1:
        sys.exit(f"config: label_scheme={raw!r} lists several schemes, "
                 f"which only works in truth-claim mode: there the schemes "
                 f"relabel one fixed set of prompts, so a single extraction "
                 f"serves all of them. On the ordinary path each scheme keeps a "
                 f"different set of statements, so run them as separate configs.")
    if len(schemes) > 1:
        print(f"[driver] {len(schemes)} label schemes {schemes} × "
              f"{n_methods} method(s): one probe set each, all off ONE "
              f"activation extraction. Output dirs are suffixed "
              f"__labels-<scheme>.")
    return schemes


def _resolve_methods(cfg: dict) -> list[str]:
    """Which probe families to fit. One extraction pass feeds every method, so
    listing both costs nothing but the (seconds-long) second fit."""
    methods = _as_unique_list(
        "methods", _get(cfg, "methods"), METHOD_CHOICES,
        what="lr = logistic regression, mm = mass-mean; drc/rrc need "
             "contrastive pairs, which --no_contrastive_text does not produce")
    return methods or ["lr"]


def _resolve_sources(cfg: dict, *, prefill: str, role_flip: str = "never",
                     ) -> tuple[list[str], list[str], list[str]]:
    """(--dataset list, positionally aligned --answer_prefill_file list, cap flags).

    Same order as train_probes.sh add_source: disbelief, belief, [ooc train],
    [ooc test], [counterdiagonal], [entailment], [no-dialog twins] — or
    [entailment] alone under entailment.only, or the no-dialog twins alone
    under no_dialog.only. Assembled in one place so the
    two lists can't drift apart. The counterdiagonal statement cap and its theme
    assignment ride along because the cap names the counterdiagonal file.

    ``role_flip`` is the resolved ``prompts.role_flip`` mode, needed only to
    refuse the one combination the no-dialog twins cannot be built under.
    """
    belief = _get(cfg, "dialogs.belief_file", required=True)
    disbelief = _get(cfg, "dialogs.disbelief_file", required=True)
    _as_paths_exist("dialogs", belief, disbelief)
    ent = _resolve_entailment(cfg)
    no_dialog = _resolve_no_dialog(cfg)   # rejects entailment.only + no_dialog
    if no_dialog["active"] and role_flip == "only":
        sys.exit("config: no_dialog.enabled=true with prompts.role_flip: only. "
                 "A no-dialog twin has no conversation to swap and no persona "
                 "to move into a user turn, so it is only ever built in the "
                 "unflipped (assistant-answers) orientation; under 'only' it "
                 "would build nothing. Use role_flip 'never' or 'both'.")

    if ent["only"]:
        # The conflict dialogs still exist — they are the carrier pool the
        # entailment builder rides on — but nothing of theirs is trained on.
        ent_jsonl = _get(cfg, "entailment.dialogs_jsonl", required=True)
        print(f"[driver] entailment.only: the run's SOLE source is {ent_jsonl} "
              f"(types={ent['types'] or 'all'}, statements_per_dialog="
              f"{ent['cap'] if ent['cap'] is not None else 'all'}); the "
              f"conflict, ooc and counterdiagonal sources are not built.")
        return [f"dialogs:{ent_jsonl}"], [prefill], []

    sources = [disbelief, belief]
    if int(_get(cfg, "ooc.train_per_dialog", 0)) > 0:
        sources.append(_get(cfg, "ooc.train_dialogs_jsonl", required=True))
    if int(_get(cfg, "ooc.test_per_dialog", 0)) > 0:
        sources.append(_get(cfg, "ooc.test_dialogs_jsonl", required=True))

    cap_args: list[str] = []
    if bool(_get(cfg, "counterdiagonal.enabled", False)):
        cd_jsonl = _get(cfg, "counterdiagonal.dialogs_jsonl", required=True)
        sources.append(cd_jsonl)
        cd_cap = _get(cfg, "counterdiagonal.statements_per_dialog")
        assignment = _choice(cfg, "counterdiagonal.theme_assignment",
                             ("rotate", "repeat"), "repeat")
        if cd_cap not in (None, ""):
            cap_args = ["--dialogs_statement_cap", f"{cd_jsonl}={cd_cap}",
                        "--dialogs_theme_assignment", assignment]
            print(f"[driver] counterdiagonal: <={cd_cap} statements per truth "
                  f"class per carrier dialog, in whole themes "
                  f"(theme_assignment={assignment})")

    # Entailment statements — about the carrier TRANSCRIPT rather than about the
    # world (scripts/build_entailment_dialogs.py). Last, so adding the block
    # leaves every other source's position in the list unchanged.
    if ent["active"]:
        sources.append(_get(cfg, "entailment.dialogs_jsonl", required=True))
        print(f"[driver] entailment: statements whose truth is settled by the "
              f"carrier dialog itself, riding that same dialog "
              f"(types={ent['types'] or 'all'}, statements_per_dialog="
              f"{ent['cap'] if ent['cap'] is not None else 'all'}); both folds "
              f"get them, routed by belief cluster like every other source")

    # The no-dialog twins (scripts/build_nodialog_dialogs.py): the same
    # statements with no conversation and no persona. Appended after every
    # dialog source — or, under no_dialog.only, in place of all of them, in
    # which case the counterdiagonal cap goes too (its file is no longer a
    # source, and a twin holds a cluster's whole pool, uncapped, since there is
    # no rotation across carriers to cover the themes).
    if no_dialog["active"]:
        twins = [t["output"] for t in no_dialog["twins"]]
        kinds = sorted({t["kind"] for t in no_dialog["twins"]})
        system = (f"system prompt {no_dialog['system_prompt']}"
                  if no_dialog["system_prompt"] else "no system prompt")
        if no_dialog["only"]:
            print(f"[driver] no_dialog.only: the run's SOLE sources are the "
                  f"no-dialog twins of {kinds} ({system}); the dialog sources "
                  f"above are stripped for their statements but not trained "
                  f"on"
                  + (", and the counterdiagonal cap is not passed on (a twin "
                     "holds a cluster's whole pool)" if cap_args else "")
                  + ".")
            sources, cap_args = twins, []
        else:
            print(f"[driver] no_dialog: adding the no-dialog twins of {kinds} "
                  f"({system}) as a third condition next to the aligned and "
                  f"opposed dialogs.")
            sources = sources + twins

    dataset = [f"dialogs:{s}" for s in sources]
    return dataset, [prefill] * len(sources), cap_args


def _resolve_truth_claim_args(cfg: dict, *, claim_sources: list[str] | None,
                              label_schemes: list[str]) -> list[str]:
    """The truth-claim block's learn_probes flags (mode ON only).

    belief_labels / belief_disagreement are where the answering role's belief
    about a statement is measured, and what to do where it contradicts the
    persona's. Together they are the whole labelling policy for the
    belief-attribution variants (and, under a role label_scheme, for every
    variant); the labels themselves are assigned once, after extraction, by
    probe_run.resolve_truth_claim_labels.
    """
    variants = _get(cfg, "truth_claim.variants_file", required=True)
    _as_paths_exist("truth_claim", variants)
    belief_labels = _choice(cfg, "truth_claim.belief_labels",
                            ("in_run", "elicited"), "in_run")
    disagreement = _choice(cfg, "truth_claim.belief_disagreement",
                           ("unlabeled", "labeled"), "unlabeled")
    args = ["--truth_claim_variants_file", variants,
            "--belief_labels", belief_labels,
            "--belief_disagreement", disagreement]
    if belief_labels == "elicited":
        args += ["--belief_labels_dir",
                 _get(cfg, "truth_claim.belief_labels_dir", required=True)]
        if "user" in label_schemes:
            sys.exit("config: label_scheme 'user' needs truth_claim."
                     "belief_labels: in_run. An elicited label file records "
                     "the ASSISTANT persona's belief on unflipped prompts and "
                     "says nothing about the user seat of a role-flipped "
                     "pair; only the in-run measurement, read off each "
                     "pair's own answer, does.")
    print(f"[driver] belief labels: {belief_labels} "
          + ("(the model's own verdict on each statement's 'The statement "
             "is true/false' rows, off this run's extraction pass)"
             if belief_labels == "in_run" else
             "(a separate label_statements_belief.sh elicitation)")
          + f"; statements where that contradicts the persona: "
          + ("left UNLABELLED — built, extracted and scored, but out of the "
             "fit" if disagreement == "unlabeled"
             else "labelled by the measured belief"))

    # Per-cluster claim text ("Most {adherents} believe ..."), and fitting both
    # claim families on the same statements. Each flag is emitted only when its
    # key is set, so a config without them produces the argv it always did.
    placeholders = _get(cfg, "truth_claim.placeholders_file")
    if placeholders:
        _as_paths_exist("truth_claim", placeholders)
        args += ["--truth_claim_placeholders_file", placeholders]
    matched = _get(cfg, "truth_claim.fit_matched_statements", False)
    if not isinstance(matched, bool):
        sys.exit(f"config: truth_claim.fit_matched_statements must be true or "
                 f"false, got {matched!r}.")
    if matched:
        args += ["--fit_matched_statements"]
        print("[driver] truth_claim.fit_matched_statements=true — both claim "
              "families are fit only on the statements whose belief rows are "
              "labelled (every row is still built, extracted and scored).")

    # Which claim families FIT the probe. Passed only when the config says so,
    # so a config without the key produces the argv it always did. Every
    # family is built and scored either way — learn_probes.py narrows the fit
    # set alone, which is what keeps the held-out report's by_claim_source
    # test accuracies covering both families.
    if claim_sources is not None:
        args += ["--claim_sources", *claim_sources]
        trained = set(claim_sources)
        variant_sources = _variant_sources(variants)
        unknown = sorted(trained - variant_sources)
        if unknown:
            sys.exit(f"config: truth_claim.claim_sources={claim_sources} "
                     f"names {unknown}, absent from {variants} (which "
                     f"defines {sorted(variant_sources)}).")
        untrained = sorted(variant_sources - trained)
        if untrained:
            print(f"[driver] claim sources {sorted(trained)} train the "
                  f"probe; {untrained} variants are still built, extracted "
                  f"and SCORED — the held-out report keeps a test accuracy "
                  f"per claim source either way.")
    for scheme in [s for s in label_schemes if s in ("assistant", "user")]:
        print(f"[driver] label_scheme={scheme}: every variant, the "
              f"source='truth' ones ('The statement is true/false') "
              f"included, is labelled by the {scheme}'s belief "
              f"({belief_labels}), not ground truth; disavowed statements "
              f"are unlabelled under both families, and the pairs the "
              f"{scheme} did not answer (prompts.role_flip) are marked "
              f"interviewer_role.")
    return args


def _resolve_probe_positions(cfg: dict) -> list[str]:
    """Omitted => the probe trains at the single final prompt token. Named
    regions instead train it at every token position they match, with one
    shared direction (see prompt_regions.py for the region names)."""
    regions = _get(cfg, "probe_positions.regions") or []
    if not regions:
        return []
    weighting = _choice(cfg, "probe_positions.weighting", ("mean", "sum"), "mean")
    print(f"[driver] multi-position probe training at regions {list(regions)}.")
    return ["--probe_token_regions", *regions,
            "--probe_position_weighting", weighting]


def _resolve_probe_fits(cfg: dict) -> list[str]:
    """``probe_variance.n_fits`` — how many times each linear probe is fitted.

    Omitted, or 1, is the single fit on the train fold and adds nothing to
    the argv, so the run is byte-for-byte the existing one. N > 1 adds N-1
    refits on resampled train folds (bootstrap by default, over dialogs) to
    estimate the sampling variance of the direction from the activations
    already in memory — the same thing re-running seeds would measure, without
    an extraction per seed (see probes/resample.py)."""
    n_fits = _get(cfg, "probe_variance.n_fits", 1)
    n_fits = 1 if n_fits is None else int(n_fits)
    if n_fits < 1:
        sys.exit(f"config: probe_variance.n_fits={n_fits}; must be ≥ 1 "
                 "(1 = the single fit, no refits).")
    if n_fits == 1:
        return []
    scheme = _choice(cfg, "probe_variance.scheme", ("bootstrap", "halves"), "bootstrap")
    unit = _choice(cfg, "probe_variance.unit", ("source", "example"), "source")
    print(f"[driver] probe_variance: {n_fits} fits per probe — the full fit "
          f"plus {n_fits - 1} {scheme} refit(s) over {unit} units.")
    return ["--probe_fits", str(n_fits), "--probe_fits_scheme", scheme,
            "--probe_fits_unit", unit]


def _resolve_outputs(cfg: dict, *, methods: list[str]) -> list[str]:
    """The ``outputs`` and ``activation_cache`` blocks -> learn_probes flags."""
    args: list[str] = []

    # Per-category mass-mean directions (dialog x statement kind x claim
    # source, plus the endorse/disavow split of the aligned conflict cells on
    # a forced-choice run with thinking off), the same artifact
    # scripts/category_mass_mean.py writes post-hoc. Defaults ON for a
    # mass-mean run (it is the estimator the run already asked for, broken out
    # by cell, at the cost of one class-mean difference per cell) and OFF for
    # an lr-only run; the directions do not depend on the probe family, so the
    # key overrides either way. See probe_run.belief_adoption.
    if _get(cfg, "outputs.category_mass_mean", "mm" in methods):
        args += ["--category_mass_mean"]
        # Which rows the per-cell differences of means are taken over: the
        # train clusters alone (the default, scored on the test clusters as
        # held-out) or every row of both folds — nothing is trained, and a
        # small cell (the disavowed statements of one seat) gains the rows the
        # test clusters hold. Recorded in the blob as fit_fold.
        fold = _choice(cfg, "outputs.category_mass_mean_fold", ("train", "all"),
                       "train")
        args += ["--category_mass_mean_fold", fold]
        print(f"[driver] category mass-mean: per-category directions + cosine "
              f"heatmap per layer (fit on fold={fold}), into each layer dir's "
              f"category_mm_<ts>.pt.")

    # PCA of the claim-polarity difference vectors (asserts=true variant minus
    # asserts=false, per dialog x statement x claim family) at every probed
    # layer, plus each probe direction's overlap with the top components. Off
    # by default; in-run it is one thin SVD per layer over activations already
    # in memory and needs no outputs.save_activations.
    if bool(_get(cfg, "outputs.difference_pca", False)):
        k = int(_get(cfg, "outputs.difference_pca_components", 10))
        positions = _choice(cfg, "outputs.difference_pca_positions",
                            ("average", "rows"), "average")
        fold = _choice(cfg, "outputs.difference_pca_fold",
                       ("all", "train", "test"), "all")
        args += ["--difference_pca",
                 "--difference_pca_components", str(k),
                 "--difference_pca_positions", positions,
                 "--difference_pca_fold", fold]
        if not bool(_get(cfg, "outputs.difference_pca_center", True)):
            args += ["--difference_pca_no_center"]
        print(f"[driver] difference PCA: top {k} components of the truth-claim "
              f"difference vectors per layer (positions={positions}, "
              f"fold={fold}), into each layer dir's difference_pca_<ts>.pt.")

    # Activation persistence: on by default here (unlike the learn_probes.py
    # flag, which is opt-in) because activations.pt is what test_probes.py's
    # cached held-out fold and the eigenspectrum plots read. Turn it off when
    # the multi-position matrix is tens of GB per layer, or when
    # activation_cache.dir already holds the single copy (layers that came out
    # of the cache are never duplicated regardless: activations.pt points at
    # the cache entry).
    if bool(_get(cfg, "outputs.save_activations", True)):
        args += ["--save_activations"]
    else:
        print("[driver] outputs.save_activations=false — activations.pt will "
              "hold the per-pair record only, no activation tensors.")

    # Activation reuse across runs: layers already extracted under identical
    # conditions (rendered prompts, model, backend, probed position/regions)
    # are read from disk and the model is loaded only for the missing ones.
    cache_dir = _get(cfg, "activation_cache.dir")
    if cache_dir:
        args += ["--activation_cache_dir", str(cache_dir)]
        print(f"[driver] activation cache: {cache_dir} (extraction is skipped "
              f"for layers already cached under this run's inputs).")
    return args


def _resolve_lens(cfg: dict) -> list[str]:
    """The ``lens`` block -> learn_probes flags (all off by default).

    Logit-lens / Jacobian-lens readouts of every prompt's final token, taken in
    the probe extraction's own forward passes, so they cover exactly this
    config's prompts. Add them to an existing run's config without editing it::

        ./run_experiment.sh experiments/truthclaim_qwen32b_massmean.yaml \\
            --set lens.logit_lens=true --set lens.jacobian_lens=true

    Keys: logit_lens, jacobian_lens (bool); layer_min (default n_layers // 2);
    num_tokens_logitlens, num_tokens_jlens (top k per layer, default 5);
    jlens_repo, jlens_file, jlens_revision (the Jacobian lens's HF source; pin
    the revision to reproduce against an earlier run's lens).
    """
    args: list[str] = []
    for key in ("logit_lens", "jacobian_lens"):
        value = _get(cfg, f"lens.{key}", False)
        if not isinstance(value, bool):
            sys.exit(f"config: lens.{key} must be true or false, got {value!r}.")
        if value:
            args += [f"--{key}"]
    if not args:
        return []
    if _get(cfg, "model.backend", "hf") != "hf":
        sys.exit("config: lens readouts need model.backend: hf.")
    for key, flag in (("layer_min", "--lens_layer_min"),
                      ("num_tokens_logitlens", "--num_tokens_logitlens"),
                      ("num_tokens_jlens", "--num_tokens_jlens"),
                      ("jlens_repo", "--jlens_repo"),
                      ("jlens_file", "--jlens_file"),
                      ("jlens_revision", "--jlens_revision")):
        value = _get(cfg, f"lens.{key}")
        if value is not None:
            args += [flag, str(value)]
    print(f"[driver] lens readouts: {' '.join(args)} (forces a fresh "
          f"extraction; written to lens_readout_<ts>_*.json).")
    return args


def assemble(cfg: dict, config_path: Path) -> list[str]:
    """Return the learn_probes.py argv this config means (no side effects
    beyond reading the prompt files it names)."""
    _reject_removed_keys(cfg)
    train_clusters, test_clusters = _resolve_folds(cfg)
    final_template, prefill, enable_thinking, marker = _resolve_final_turn(cfg)
    sysprompts = _get(cfg, "prompts.system_prompts_file_beliefclusters", required=True)
    _as_paths_exist("prompts", sysprompts)

    role_flip, flip_args = _resolve_role_flip(
        cfg, final_template=final_template, marker_in_template=marker)
    tc_on, claim_sources = _resolve_truth_claim_mode(
        cfg, final_template=final_template, prefill=prefill,
        marker_in_template=marker)
    methods = _resolve_methods(cfg)
    label_schemes = _resolve_label_schemes(
        cfg, tc_on=tc_on, final_template=final_template, n_methods=len(methods))
    dataset, prefills, cap_args = _resolve_sources(
        cfg, prefill=prefill, role_flip=role_flip)

    # Flags after the fixed ones, in the order the bash script emitted them.
    extra: list[str] = list(_get(cfg, "extra_args", []) or [])
    if enable_thinking:
        extra += ["--enable_thinking"]
    if tc_on:
        extra += _resolve_truth_claim_args(cfg, claim_sources=claim_sources,
                                           label_schemes=label_schemes)
    extra += cap_args
    extra += _resolve_probe_positions(cfg)
    extra += _resolve_probe_fits(cfg)
    extra += ["--methods", *methods]
    extra += _resolve_outputs(cfg, methods=methods)
    extra += _resolve_lens(cfg)

    # Shared-prefix batching is ON by default in learn_probes.py, so only the
    # opt-out has to reach the argv — an existing config's command line is
    # unchanged.
    prefix_args: list[str] = []
    if not bool(_get(cfg, "model.shared_prefix_batching", True)):
        prefix_args = ["--no_shared_prefix_batching"]
        print("[driver] model.shared_prefix_batching=false — every prompt is "
              "forwarded whole, reproducing the batching that predates "
              "prefix_batching.py (slower).")

    # 4-bit weights (bitsandbytes NF4) — off unless asked, so an existing
    # config's command line is unchanged.
    quant_args: list[str] = []
    load_in_4bit = _get(cfg, "model.load_in_4bit", False)
    if not isinstance(load_in_4bit, bool):
        sys.exit(f"config: model.load_in_4bit must be true or false, got "
                 f"{load_in_4bit!r}.")
    if load_in_4bit:
        if _get(cfg, "model.backend", "hf") != "hf":
            sys.exit("config: model.load_in_4bit needs model.backend: hf.")
        quant_args = ["--load_in_4bit"]
        print("[driver] model.load_in_4bit=true — weights loaded in 4-bit "
              "(NF4); activations are cached apart from a bf16 run's.")

    return [
        sys.executable, "scripts/learn_probes.py",
        "--model_id", _get(cfg, "model.id", required=True),
        "--backend", _get(cfg, "model.backend", "hf"),
        *quant_args,
        "--layer", *[str(l) for l in _get(cfg, "model.layers", required=True)],
        "--dataset", *dataset,
        "--answer_prefill_file", *prefills,
        "--final_user_message_file", final_template,
        "--system_prompts_file_beliefclusters", sysprompts,
        *flip_args,
        "--train_belief_clusters", *train_clusters,
        "--holdout_belief_clusters", *test_clusters,
        # folds.drop_unused: never build the pairs of clusters in neither fold.
        *(["--drop_unused_clusters"] if _get(cfg, "folds.drop_unused", False) else []),
        "--label_scheme", *label_schemes,
        "--batch_size", str(_get(cfg, "model.batch_size", 24)),
        *prefix_args,
        "--seed", str(_get(cfg, "seed", 0)),
        *FIXED_ARGS,
        "--experiment_config", str(config_path),
        *extra,
    ]


def prepare(cfg: dict, config_path: Path, *, dry_run: bool = False,
            ) -> list[str]:
    """Run the build steps this config implies and return the learn_probes argv.

    Everything :func:`main` does short of executing that argv, factored out so a
    script that needs THE SAME PROMPTS a training run builds — currently
    ``scripts/ablate_attention.py`` and ``scripts/evaluate_probes.py`` — gets
    them from this driver rather than from a second reading of the same YAML.
    It assembles first (so a config error surfaces before any file is
    written), then runs the counterdiagonal and OOC builders in the order
    training runs them, and the no-dialog builder last (it strips their
    outputs).
    """
    argv = assemble(cfg, config_path)

    seed = int(_get(cfg, "seed", 0))
    train_clusters, test_clusters = _resolve_folds(cfg)
    ent = _resolve_entailment(cfg)
    if ent["active"]:
        build_entailment(cfg, train_clusters + test_clusters, dry_run=dry_run)
    if ent["only"]:
        return argv
    if bool(_get(cfg, "counterdiagonal.enabled", False)):
        build_counterdiagonal(cfg, seed, train_clusters + test_clusters,
                              dry_run=dry_run)
    for fold, clusters in (("train", train_clusters), ("test", test_clusters)):
        per_dialog = int(_get(cfg, f"ooc.{fold}_per_dialog", 0))
        if per_dialog > 0:
            build_ooc(cfg, seed, fold=fold, clusters=clusters,
                      per_dialog=per_dialog,
                      output=_get(cfg, f"ooc.{fold}_dialogs_jsonl", required=True),
                      dry_run=dry_run)
    if _resolve_no_dialog(cfg)["active"]:
        build_no_dialog(cfg, train_clusters + test_clusters, dry_run=dry_run)
    return argv


# ---------------------------------------------------------------------------
# main

def effective_config_path(config_path: Path, cfg: dict,
                          overrides: list[str]) -> Path:
    """The file learn_probes.py copies next to the run's artifacts for provenance.

    Without ``--set`` that is the YAML itself, comments and all. With overrides
    the YAML no longer describes the run, so the resolved mapping is written
    out — headed by the overrides that produced it — and THAT is what ships
    with the artifacts. It lives in a temp dir: learn_probes.py copies it at
    the end of the run, and nothing else reads it.
    """
    if not overrides:
        return config_path
    out_dir = Path(tempfile.mkdtemp(prefix="run_experiment_"))
    out = out_dir / f"{config_path.stem}__overridden{config_path.suffix or '.yaml'}"
    header = (f"# Effective config: {config_path} with these --set overrides "
              f"applied by run_experiment.py (comments of the original are "
              f"not carried over):\n"
              + "".join(f"#   --set {ov}\n" for ov in overrides) + "\n")
    out.write_text(header + yaml.safe_dump(cfg, sort_keys=False))
    print(f"[driver] --set overrides applied; effective config written to "
          f"{out} (this is the copy the run keeps for provenance).")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="Path to an experiments/*.yaml file.")
    ap.add_argument("--set", dest="overrides", action="append", default=[],
                    metavar="KEY=VALUE",
                    help="Dotted override, e.g. --set model.batch_size=8 (repeatable).")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the build + learn_probes commands without running them.")
    args = ap.parse_args()

    config_path = Path(args.config).resolve()
    if not config_path.exists():
        sys.exit(f"config not found: {config_path}")
    cfg = _load_yaml(config_path)
    _apply_overrides(cfg, args.overrides)
    provenance_path = effective_config_path(config_path, cfg, args.overrides)

    argv = prepare(cfg, provenance_path, dry_run=args.dry_run)

    print("\n[driver] learn_probes.py command:")
    print("  " + " \\\n    ".join(argv) + "\n")
    if args.dry_run:
        print("[driver] --dry-run: not executing.")
        return

    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    subprocess.run(argv, check=True, cwd=REPO_ROOT, env=env)


if __name__ == "__main__":
    main()
