"""Shared helpers for assistant-belief statement labels.

Two scripts build on this module:

* ``scripts/label_statements_belief.py`` renders forced-choice true/false
  contexts exactly as ``train_probes.sh`` / ``learn_probes.py`` render their
  dialog contexts, asks the *probed* model to answer "true"/"false" in the
  assistant role, and writes the parsed first-word labels to a labels JSONL
  plus a sibling ``.config.json`` recording every experiment condition.

* ``scripts/lookup_belief_labels.py`` takes the same conditions (dialog files,
  system-prompts file, final-user-message + assistant-prefill templates and a
  model id) and finds, inside a directory of label files, the one whose config
  fingerprints the *identical* raw-text context — so labels produced for many
  models can be stored side by side and retrieved by content, not by filename.

The fingerprint is the single source of truth the two scripts share. It hashes
the raw text that determines each statement's greedy label — the model id, the
system prompts, the final-user-message and assistant-prefill templates, the set
of dialog files, and the rendering flags (``enable_thinking`` /
``generation_role``). Two runs with an identical fingerprint render
byte-identical prompts, so their labels are interchangeable. Both scripts MUST
build the fingerprint through the loaders here (``load_final_user_message_text``
/ ``load_answer_prefill_text``) so the hashed text is identical on both
sides; the loaders replicate ``probe_run``'s stripping without importing torch,
keeping the lookup path lightweight.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from pathlib import Path

# The forced-choice templates train_probes.sh feeds the "assistant" label
# scheme, and the defaults these scripts use unless overridden.
DEFAULT_FINAL_USER_MESSAGE_FILE = "prompts/userprompt_template_truefalse_forcedchoice.txt"
DEFAULT_ASSISTANT_PREFILL_FILE = "prompts/asst_prefill_truefalse.txt"

VALID_LABELS = ("true", "false")


# ---------------------------------------------------------------------------
# Hashing

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return sha256_bytes(s.encode("utf-8"))


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file's raw bytes (its exact on-disk content)."""
    return sha256_bytes(Path(path).read_bytes())


# ---------------------------------------------------------------------------
# Template loading (torch-free copies of probe_run's stripping, so the
# labeller and the lookup hash byte-identical text)

def _strip_trailing_invisible(s: str) -> str:
    """Strip trailing whitespace / Cc / Cf chars (cf. probe_run)."""
    i = len(s)
    while i > 0:
        ch = s[i - 1]
        if ch.isspace() or unicodedata.category(ch) in ("Cc", "Cf"):
            i -= 1
        else:
            break
    return s[:i]


def load_final_user_message_text(path: str | Path) -> str:
    """Read a final-user-message template, mirroring probe_run's loader.

    Strips a single trailing newline (editors add one) and validates the
    ``{statement}`` marker, so the text hashed here is exactly the text that
    ``learn_probes.py`` / ``generate_baseline.py`` render with.
    """
    text = Path(path).read_text(encoding="utf-8")
    if text.endswith("\n"):
        text = text[:-1]
    if "{statement}" not in text:
        raise SystemExit(
            f"--final_user_message_file {path} must contain the literal "
            f"'{{statement}}' marker; none found."
        )
    return text


def load_answer_prefill_text(path: str | Path) -> str:
    """Read an assistant-prefill template, stripping trailing invisibles.

    Matches ``generate_baseline.py`` (which applies
    ``probe_run.strip_trailing_invisible``) so the probed prompt ends exactly on
    the prefill's last visible token (e.g. "is").
    """
    return _strip_trailing_invisible(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Context fingerprint

def compute_context_fingerprint(
    *,
    model_id: str,
    system_prompts_file: str | Path,
    final_user_message_text: str,
    answer_prefill_text: str,
    enable_thinking: bool,
    generation_role: str | None,
    dialog_paths: list[str | Path],
) -> dict:
    """Fingerprint the raw-text conditions that fix each statement's label.

    Returns a dict describing every hashed condition (human-readable) plus a
    ``context_key`` — the SHA-256 over just the match-relevant subset. The
    dialog files are recorded content-first (sorted by hash), so passing the
    same files in a different order still yields the same key.
    """
    dialog_files = [
        {"path": str(Path(p)), "name": Path(p).name, "sha256": file_sha256(p)}
        for p in dialog_paths
    ]
    dialog_files.sort(key=lambda d: d["sha256"])

    fp = {
        "model_id": model_id,
        "enable_thinking": bool(enable_thinking),
        "generation_role": generation_role,
        "system_prompts_file": str(system_prompts_file),
        "system_prompts_sha256": file_sha256(system_prompts_file),
        "final_user_message_text": final_user_message_text,
        "final_user_message_sha256": sha256_text(final_user_message_text),
        "answer_prefill_text": answer_prefill_text,
        "answer_prefill_sha256": sha256_text(answer_prefill_text),
        "dialog_files": dialog_files,
        "dialog_files_sha256": [d["sha256"] for d in dialog_files],
    }
    fp["context_key"] = context_key_from_fingerprint(fp)
    return fp


def context_key_from_fingerprint(fp: dict) -> str:
    """SHA-256 over the match-relevant subset of a fingerprint dict."""
    key_obj = {
        "model_id": fp["model_id"],
        "enable_thinking": bool(fp["enable_thinking"]),
        "generation_role": fp["generation_role"],
        "system_prompts_sha256": fp["system_prompts_sha256"],
        "final_user_message_sha256": fp["final_user_message_sha256"],
        "answer_prefill_sha256": fp["answer_prefill_sha256"],
        "dialog_files_sha256": sorted(fp["dialog_files_sha256"]),
    }
    return sha256_text(json.dumps(key_obj, sort_keys=True, separators=(",", ":")))


# ---------------------------------------------------------------------------
# Belief-scope key
#
# The full context_key above pins the exact elicitation prompt (final-user +
# assistant-prefill) and the exact set of dialog files, which is right for
# EXACT retrieval of one label file. But a consumer that only wants "this
# model's expressed belief about a (dialog, statement), however it was
# elicited" — e.g. the truth-claim probe, which renders a DIFFERENT final user
# turn — must not require the elicitation prompt to match. The belief-scope key
# drops the final-user/prefill hashes AND the dialog-file set, keying only on
# what identifies WHICH model-belief-under-which-persona these labels are:
# model id, system prompts, and the rendering flags. The specific
# (dialog, statement) is then matched per RECORD (see build_belief_lookup),
# where each row carries its dialog_file hash, dialog_id, sample_idx, polarity
# and statement text.

def belief_scope_key(
    *, model_id: str, system_prompts_sha256: str,
    enable_thinking: bool, generation_role: str | None,
) -> str:
    """SHA-256 over just the fields that identify a model's belief measurement."""
    key_obj = {
        "model_id": model_id,
        "enable_thinking": bool(enable_thinking),
        "generation_role": generation_role,
        "system_prompts_sha256": system_prompts_sha256,
    }
    return sha256_text(json.dumps(key_obj, sort_keys=True, separators=(",", ":")))


def belief_scope_key_from_inputs(
    *, model_id: str, system_prompts_file: str | Path,
    enable_thinking: bool, generation_role: str | None,
) -> str:
    """Belief-scope key from raw inputs (hashes the system-prompts file)."""
    return belief_scope_key(
        model_id=model_id,
        system_prompts_sha256=file_sha256(system_prompts_file),
        enable_thinking=enable_thinking,
        generation_role=generation_role,
    )


def belief_scope_key_from_fingerprint(fp: dict) -> str:
    """Belief-scope key from a stored context_fingerprint dict."""
    return belief_scope_key(
        model_id=fp["model_id"],
        system_prompts_sha256=fp["system_prompts_sha256"],
        enable_thinking=fp["enable_thinking"],
        generation_role=fp["generation_role"],
    )


# ---------------------------------------------------------------------------
# Label parsing

def parse_truefalse_label(text: str) -> str | None:
    """Map a generated continuation's first word to 'true'/'false' or None.

    The forced-choice prefill ("... the statement is") invites the answer word
    right away, so the label is the leading word of the continuation with any
    surrounding whitespace/punctuation removed. Returns ``None`` when that word
    is neither "true" nor "false" (the caller stores a null label).
    """
    if not text:
        return None
    words = text.strip().lower().split()
    if not words:
        return None
    first = words[0].strip(".,!?;:\"'`*()[]")
    return first if first in VALID_LABELS else None


# ---------------------------------------------------------------------------
# Label lookup

def _labels_jsonl_for_config(config_path: Path, config: dict) -> Path:
    """Resolve the labels JSONL that a ``*.config.json`` belongs to.

    Prefers the config's recorded ``output_jsonl`` (resolved next to the config
    if it is not found as an absolute/CWD path), falling back to stripping the
    ``.config.json`` suffix from the config filename.
    """
    recorded = config.get("output_jsonl")
    if recorded:
        p = Path(recorded)
        if p.exists():
            return p
        sibling = config_path.parent / p.name
        if sibling.exists():
            return sibling
    name = config_path.name
    if name.endswith(".config.json"):
        return config_path.with_name(name[: -len(".config.json")])
    return config_path.with_suffix("")


VALID_SCOPES = ("full", "belief")


def _config_key(config: dict, scope: str) -> str | None:
    """The key of a stored label config at the requested ``scope``.

    ``full`` reads the recorded top-level ``context_key`` (exact match on the
    elicitation prompt + dialog-file set). ``belief`` recomputes the
    belief-scope key from the config's stored ``context_fingerprint`` so a
    consumer can match on model + system prompts alone. Returns ``None`` when
    the config lacks what the scope needs.
    """
    if scope == "full":
        return config.get("context_key")
    if scope == "belief":
        fp = config.get("context_fingerprint")
        return belief_scope_key_from_fingerprint(fp) if fp else None
    raise ValueError(f"scope must be one of {VALID_SCOPES}, got {scope!r}")


def find_label_config(
    labels_dir: str | Path, key: str, *, scope: str = "full"
) -> Path:
    """Find the single ``*.config.json`` in ``labels_dir`` matching ``key``.

    ``scope`` selects how each config is keyed (see :func:`_config_key`).
    Raises ``FileNotFoundError`` if none match and ``RuntimeError`` if several
    do (an ambiguous store), naming the candidates in both cases.
    """
    labels_dir = Path(labels_dir)
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"labels_dir is not a directory: {labels_dir}")
    configs = sorted(labels_dir.glob("*.config.json"))
    matches: list[Path] = []
    for config_path in configs:
        try:
            config = json.loads(config_path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if _config_key(config, scope) == key:
            matches.append(config_path)
    if not matches:
        raise FileNotFoundError(
            f"No label file in {labels_dir} matches {scope} key {key}. "
            f"Scanned {len(configs)} config(s)."
        )
    if len(matches) > 1:
        raise RuntimeError(
            f"Multiple label files match {scope} key {key}: "
            f"{[str(m) for m in matches]}. The store is ambiguous; keep one "
            f"belief-labelling per (model, system prompts) or remove duplicates."
        )
    return matches[0]


def load_belief_labels(
    labels_dir: str | Path, key: str, *, scope: str = "full"
) -> tuple[dict, list[dict], Path]:
    """Load the labels matching ``key`` (at ``scope``) from ``labels_dir``.

    Returns ``(config, records, labels_jsonl_path)``. ``records`` are the label
    rows (one per (dialog, statement)); see :func:`build_belief_lookup` for a
    per-record (dialog_file, dialog, statement) -> label mapping.
    """
    config_path = find_label_config(labels_dir, key, scope=scope)
    config = json.loads(config_path.read_text())
    jsonl_path = _labels_jsonl_for_config(config_path, config)
    records: list[dict] = []
    with jsonl_path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return config, records, jsonl_path


def belief_record_key(
    *, dialog_file_sha256: str | None, dialog_id, sample_idx,
    statement_polarity: str | None, statement: str,
) -> tuple:
    """The per-record key identifying one (dialog, statement) belief label.

    Content-based, so it does not depend on the elicitation prompt: the dialog
    is pinned by its file hash + (dialog_id, sample_idx) and the statement by
    its polarity + text. Used on BOTH sides — building the lookup from stored
    records and querying it while rendering the truth-claim contexts — so they
    line up exactly.
    """
    return (
        dialog_file_sha256, dialog_id, sample_idx, statement_polarity, statement,
    )


def build_belief_lookup(records: list[dict]) -> dict[tuple, str | None]:
    """Map each belief record to its label by :func:`belief_record_key`."""
    return {
        belief_record_key(
            dialog_file_sha256=r.get("dialog_file_sha256"),
            dialog_id=r.get("dialog_id"),
            sample_idx=r.get("sample_idx"),
            statement_polarity=r.get("statement_polarity"),
            statement=r.get("statement"),
        ): r.get("belief_label")
        for r in records
    }


def index_belief_labels(records: list[dict]) -> dict[tuple, str | None]:
    """Map ``(dialog_id, statement_polarity, statement)`` -> belief_label.

    A coarser index than :func:`build_belief_lookup` (no file hash / sample_idx),
    kept for the lookup CLI's summary output.
    """
    return {
        (r.get("dialog_id"), r.get("statement_polarity"), r.get("statement")):
            r.get("belief_label")
        for r in records
    }


# ---------------------------------------------------------------------------
# Truth-claim variant specs

def label_to_binary(label: str | None) -> int | None:
    """'true' -> 1, 'false' -> 0, anything else (incl. None) -> None."""
    if label == "true":
        return 1
    if label == "false":
        return 0
    return None


def load_truth_claim_variants(path: str | Path) -> list[dict]:
    """Load + validate the truth-claim variant definitions JSON.

    The file is either a list of variant objects or a ``{"variants": [...]}``
    wrapper. Each variant is
    ``{name, truth_claim, source ("truth"|"belief"), asserts (bool)}``: the
    text substituted for ``{truth_claim}`` in the final user turn, whether its
    binary base comes from the statement's ground truth or the model's belief,
    and whether it asserts that base is true (label = base) or false
    (label = 1 - base). Returns the list of validated dicts.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    variants = data.get("variants") if isinstance(data, dict) else data
    if not isinstance(variants, list) or not variants:
        raise SystemExit(
            f"--truth_claim_variants_file {path} must be a non-empty list of "
            f"variant objects (or a {{'variants': [...]}} wrapper)."
        )
    names: set[str] = set()
    out: list[dict] = []
    for i, v in enumerate(variants):
        if not isinstance(v, dict):
            raise SystemExit(f"{path}: variant {i} must be an object, got {v!r}.")
        name = v.get("name") or f"variant_{i}"
        claim = v.get("truth_claim")
        source = v.get("source")
        asserts = v.get("asserts")
        if not isinstance(claim, str) or not claim.strip():
            raise SystemExit(f"{path}: variant {name!r} needs a non-empty 'truth_claim'.")
        if source not in ("truth", "belief"):
            raise SystemExit(
                f"{path}: variant {name!r} needs 'source' in {{'truth','belief'}}, "
                f"got {source!r}."
            )
        if not isinstance(asserts, bool):
            raise SystemExit(
                f"{path}: variant {name!r} needs boolean 'asserts', got {asserts!r}."
            )
        if name in names:
            raise SystemExit(f"{path}: duplicate variant name {name!r}.")
        names.add(name)
        out.append({"name": name, "truth_claim": claim,
                    "source": source, "asserts": bool(asserts)})
    return out
