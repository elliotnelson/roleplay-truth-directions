"""Reuse unpatched baseline generations across runs of the same script.

An intervention experiment usually generates two kinds of continuation: the
intervened one (which changes every time you change the intervention) and the
*unpatched baseline* to compare it against — which does not. Re-running
``scripts/patch_dialog_directions.py`` over a different layer range re-generates
identical baselines for identical prompts, roughly doubling the wall time for
nothing.

This module indexes the baselines a previous run already wrote and hands them
back. The cache key is the **full rendered prompt text**, which is the honest
key: it carries the system prompt, the whole dialog, the final user turn with
its statement and claim, and the assistant prefill, so two prompts with the same
hash are the same input in every respect that could change the response. What
the prompt text does *not* pin down is checked separately in
:meth:`BaselineCache.load` — the model, the adapter, and the sampling
parameters.

Two rules keep a hit sound rather than merely convenient:

* **Greedy only.** With ``temperature > 0`` the response depends on RNG draw
  order, which depends on how rows were batched — so an identical seed does not
  reproduce an earlier run's sample. Caching is refused (loudly) rather than
  silently substituting a differently-sampled response.
* **Longer is fine, shorter is not.** A cached generation may have run with a
  LARGER ``max_new_tokens``; it is truncated back to the requested budget from
  the stored ``gen_token_ids`` and re-decoded, which is exactly what a fresh run
  would have produced. A cached generation with a smaller budget is a miss.

Every reused generation carries a ``reused_from`` record (source file, that
run's budget, whether it was truncated) into the new output, so a result file
always says which of its numbers were recomputed and which were inherited.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


def prompt_key(prompt_text: str) -> str:
    """Stable cache key for one rendered prompt: SHA-256 of its exact text."""
    return hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()


def _identity(cfg: dict) -> tuple:
    """The fields a cached run must share with this one for its baselines to apply.

    Deliberately NOT including the prompt-shaping fields (dialogs paths, system
    prompts, templates, belief clusters, probe positions): those all reach the
    response only through the prompt text, which is the key. Nor the layer range
    or probe directions — a baseline is unpatched, so it cannot depend on them.
    That is the whole point of the cache.
    """
    return (
        cfg.get("model_id"),
        cfg.get("ft_model_name"),
        # Absent in files written before the key existed: those all ran bf16.
        bool(cfg.get("load_in_4bit", False)),
        float(cfg.get("temperature", 0.0)),
        float(cfg.get("top_p", 1.0)),
    )


def _logits_cover(record, requirement: dict | None) -> bool:
    """Whether a stored ``answer_logits`` record holds what ``requirement``
    (``{"position", "top_k", "answer_words"}``, from
    ``steering.AnswerLogitRecorder.config()``) asks for. Kept torch-free here;
    ``steering.answer_logits_satisfy`` is the same test."""
    if requirement is None:
        return True
    if not isinstance(record, dict):
        return False
    if record.get("position") != requirement.get("position"):
        return False
    top = (record.get("top_k") or {}).get("token_ids") or []
    words = record.get("answer_words") or {}
    return (len(top) >= int(requirement["top_k"])
            and all(str(w) in words for w in requirement["answer_words"]))


class BaselineCache:
    """Baselines from earlier result files, keyed by rendered prompt text."""

    def __init__(self, tokenizer, entries: dict[str, dict], *, enabled: bool,
                 scanned: list[str], reason: str | None = None,
                 logit_requirement: dict | None = None,
                 n_without_logits: int = 0) -> None:
        self._tokenizer = tokenizer
        self._entries = entries
        self.logit_requirement = logit_requirement
        self.n_without_logits = n_without_logits
        self.enabled = enabled
        self.scanned = scanned
        self.reason = reason
        self.n_hits = 0
        self.n_misses = 0
        self.n_too_short = 0

    # -- construction ------------------------------------------------------

    @classmethod
    def load(
        cls,
        directory: str | Path,
        tokenizer,
        *,
        config: dict,
        gen_keys: Iterable[str],
        prompt_slots: dict[str, str] | None = None,
        enabled: bool = True,
        exclude: Path | None = None,
        logit_requirement: dict | None = None,
    ) -> "BaselineCache":
        """Index the baselines in every result JSON under ``directory``.

        ``config`` is this run's resolved config; only files whose own config
        matches on :func:`_identity` contribute. ``gen_keys`` names the
        generation slots that hold unpatched baselines (e.g.
        ``("baseline_aligned", "baseline_opposed")``) — a patched generation is
        never cached, since it depends on the intervention. ``exclude`` skips a
        path (this run's own output, which is checkpointed as it goes).

        ``prompt_slots`` overrides, per generation slot, which ``prompts`` entry
        that generation was produced from. The default is the ``baseline_<slot>``
        -> ``<slot>`` convention of :func:`_prompt_slot`; a script whose slots do
        not spell it that way (``scripts/ablate_attention.py``, whose one prompt
        serves both its arms and is named for the prompt rather than for either)
        names the pairing here instead of renaming its own columns to suit it.

        ``logit_requirement`` (``steering.AnswerLogitRecorder.config()``), when
        given, indexes only baselines whose ``answer_logits`` record covers it
        (at least that top K, every answer word): a run that records logits
        regenerates a baseline written without them rather than reusing one
        that lacks fields its fresh baselines have. A hit with a larger K is cut
        back to the requested one.

        Files are read newest-first, so the most recent run wins a duplicate
        key. An unreadable or half-written file is skipped with a warning rather
        than failing the run: a corrupt cache must never be able to stop an
        experiment that does not need it.
        """
        directory = Path(directory)
        gen_keys = set(gen_keys)
        prompt_slots = dict(prompt_slots or {})
        if not enabled:
            return cls(tokenizer, {}, enabled=False, scanned=[],
                       reason="disabled by config")
        if float(config.get("temperature", 0.0)) > 0.0:
            return cls(tokenizer, {}, enabled=False, scanned=[],
                       reason="temperature > 0: sampled baselines are not "
                              "reproducible across batchings, so they are "
                              "regenerated rather than reused")
        if not directory.is_dir():
            return cls(tokenizer, {}, enabled=True, scanned=[])

        want = _identity(config)
        entries: dict[str, dict] = {}
        scanned: list[str] = []
        n_without_logits = 0
        paths = sorted(directory.glob("*.json"),
                       key=lambda p: p.stat().st_mtime, reverse=True)
        for path in paths:
            if exclude is not None and path.resolve() == exclude.resolve():
                continue
            try:
                with open(path) as f:
                    blob = json.load(f)
            except (OSError, json.JSONDecodeError) as exc:
                print(f"[cache] skipping unreadable {path.name}: {exc}")
                continue
            prior = blob.get("config") or {}
            if _identity(prior) != want:
                continue
            n_before = len(entries)
            for entry in blob.get("results") or []:
                prompts = entry.get("prompts") or {}
                for gen_key, gen in (entry.get("generations") or {}).items():
                    if gen_key not in gen_keys:
                        continue
                    text = prompts.get(
                        prompt_slots.get(gen_key) or _prompt_slot(gen_key))
                    if not text or gen.get("gen_token_ids") is None:
                        continue
                    if not _logits_cover(gen.get("answer_logits"),
                                         logit_requirement):
                        n_without_logits += 1
                        continue
                    key = prompt_key(text)
                    if key in entries:
                        continue  # newest file already claimed it
                    entries[key] = {
                        "gen": gen,
                        "max_new_tokens": int(
                            prior.get("max_new_tokens")
                            or len(gen["gen_token_ids"])
                        ),
                        "path": str(path),
                    }
            scanned.append(f"{path.name} (+{len(entries) - n_before})")
        return cls(tokenizer, entries, enabled=True, scanned=scanned,
                   logit_requirement=logit_requirement,
                   n_without_logits=n_without_logits)

    # -- lookup ------------------------------------------------------------

    def get(self, prompt_text: str, max_new_tokens: int) -> dict | None:
        """A cached baseline for ``prompt_text``, or None to generate it fresh.

        A hit whose budget exceeded ``max_new_tokens`` is truncated to it and
        re-decoded, so the returned generation is what this run would itself
        have produced.
        """
        if not self.enabled:
            return None
        hit = self._entries.get(prompt_key(prompt_text))
        if hit is None:
            self.n_misses += 1
            return None
        if hit["max_new_tokens"] < max_new_tokens:
            # The cached run stopped earlier than we are willing to; its text
            # may be a prefix of the answer rather than the answer.
            self.n_too_short += 1
            self.n_misses += 1
            return None
        self.n_hits += 1
        gen = dict(hit["gen"])
        ids = list(gen.get("gen_token_ids") or [])
        truncated = len(ids) > max_new_tokens
        if truncated:
            ids = ids[:max_new_tokens]
            gen["gen_token_ids"] = ids
            gen["text"] = self._tokenizer.decode(ids, skip_special_tokens=True)
            gen["n_generated"] = len(ids)
        req = self.logit_requirement
        if req is not None and gen.get("answer_logits") is not None:
            rec = dict(gen["answer_logits"])
            rec["top_k"] = {k: list(v)[:int(req["top_k"])]
                            for k, v in rec["top_k"].items()}
            gen["answer_logits"] = rec
        gen["reused_from"] = {
            "path": hit["path"],
            "max_new_tokens": hit["max_new_tokens"],
            "truncated": truncated,
        }
        return gen

    # -- reporting ---------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "reason_disabled": self.reason,
            "files_scanned": self.scanned,
            "n_indexed": len(self._entries),
            "n_hits": self.n_hits,
            "n_misses": self.n_misses,
            "n_rejected_too_few_tokens": self.n_too_short,
            "logit_requirement": self.logit_requirement,
            "n_skipped_without_logits": self.n_without_logits,
        }

    def report(self, prefix: str = "[cache]") -> None:
        if not self.enabled:
            print(f"{prefix} baseline reuse OFF ({self.reason}).")
            return
        if not self._entries:
            extra = (f" ({self.n_without_logits} skipped for lacking "
                     f"answer_logits)" if self.n_without_logits else "")
            print(f"{prefix} no reusable baselines found{extra}; generating all.")
            return
        print(f"{prefix} indexed {len(self._entries)} baseline(s) from "
              f"{len(self.scanned)} prior file(s): {', '.join(self.scanned)}")
        if self.n_without_logits:
            print(f"{prefix} skipped {self.n_without_logits} baseline(s) "
                  f"without the required answer_logits record.")


def _prompt_slot(gen_key: str) -> str:
    """Which ``prompts`` entry a baseline generation was produced from.

    ``baseline_aligned`` -> ``aligned``. Kept as one function so the naming
    contract between the two dicts lives in a single place.
    """
    return gen_key[len("baseline_"):] if gen_key.startswith("baseline_") else gen_key


class MergedBaselineCache:
    """Several :class:`BaselineCache` instances consulted in order.

    ``BaselineCache`` indexes a single directory; this consults one per
    directory and keeps the run-level counts — for a run whose baselines were
    written by another script into its own output directory (the attention
    ablation's unablated arm, the claim-patching script's claims, both of
    which the dialog-patching runs generate as ``baseline_*``).
    """

    def __init__(self, caches: list[tuple[str, BaselineCache]]) -> None:
        self._caches = caches
        self.n_hits = 0
        self.n_misses = 0

    @classmethod
    def load(cls, directories: list[Path], tokenizer, *, config: dict,
             gen_keys, prompt_slots: dict[str, str] | None = None,
             enabled: bool, exclude: Path,
             logit_requirement: dict | None = None) -> "MergedBaselineCache":
        seen: set[Path] = set()
        caches: list[tuple[str, BaselineCache]] = []
        for d in directories:
            resolved = Path(d).resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            caches.append((str(d), BaselineCache.load(
                d, tokenizer, config=config, gen_keys=gen_keys,
                prompt_slots=prompt_slots, enabled=enabled, exclude=exclude,
                logit_requirement=logit_requirement)))
        return cls(caches)

    def get(self, prompt_text: str, max_new_tokens: int) -> dict | None:
        for _name, cache in self._caches:
            hit = cache.get(prompt_text, max_new_tokens)
            if hit is not None:
                self.n_hits += 1
                return hit
        self.n_misses += 1
        return None

    def summary(self) -> dict[str, Any]:
        return {
            "n_hits": self.n_hits,
            "n_misses": self.n_misses,
            "by_directory": {name: cache.summary()
                             for name, cache in self._caches},
        }

    def report(self, prefix: str) -> None:
        for name, cache in self._caches:
            print(f"{prefix} {name}:")
            cache.report(f"{prefix}  ")
