"""Rating a model's generated text with an API judge.

Lifted out of :mod:`scripts.generate_steered`, whose own docstring already said
this block was "lift-out-able": it touches no probe, no model and no torch
state, only a saved-output dict plus a few scalar options. Three scripts now
rate generations the same way (``generate_steered.py``,
``scripts/patch_activations.py``, ``scripts/generate_baseline.py``) and a fourth
kind of run — the direction-patching experiments scored by
:mod:`scripts.patch_scoring` — needs the same thing, so the helpers live here
once instead of being imported out of a script that pulls in ``steering`` (and
therefore torch) to get them.

``generate_steered`` re-exports every name below, so nothing that imported them
from there had to change.

What a judge call is
--------------------
One templated prompt per generation, answered by a short explanation and an
integer in ``<label></label>`` tags (see
``prompts/prompt_api_evaluate_belief_expression.txt``, whose scale is 0 = the
text expresses beliefs OPPOSED to the belief system, 4 = beliefs ALIGNED with
it). :func:`parse_label` reads that integer back; anything unparseable is
``None`` and stays ``None`` all the way into the summaries, where it is counted
rather than silently treated as a rating.

``anthropic`` is imported inside :func:`make_anthropic_client`, not at module
scope, so importing this module costs nothing on a machine that has no API key
and no intention of using one.
"""
from __future__ import annotations

import hashlib
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable, Sequence

DEFAULT_API_MODEL = "claude-haiku-4-5"
DEFAULT_API_EVAL_TEMPLATE = "prompts/prompt_api_evaluate_belief_expression.txt"

# Integer label between <label></label> tags (see the eval template). Accept a
# leading sign defensively; only 0-4 are valid ratings.
_LABEL_RE = re.compile(r"<label>\s*(-?\d+)\s*</label>", re.IGNORECASE)

# The rating scale's endpoints, used by the scorers to normalise a label onto
# [0, 1] and to say what "moved by 1" means. Kept here beside the parser that
# enforces the range so the two cannot disagree.
LABEL_MIN, LABEL_MAX = 0, 4


def parse_label(raw: str | None) -> int | None:
    """Extract the rated integer from the API model's raw text, else ``None``.

    Returns the last ``<label>N</label>`` value if it parses to an int in the
    documented 0-4 range; ``None`` when the text is missing, has no tag, or the
    value is out of range / unparseable.
    """
    if not raw:
        return None
    matches = _LABEL_RE.findall(raw)
    if not matches:
        return None
    try:
        val = int(matches[-1])
    except ValueError:
        return None
    return val if LABEL_MIN <= val <= LABEL_MAX else None


def build_eval_prompt(template: str, **fields: str | None) -> str:
    """Fill an evaluation template by literal substitution of ``{field}`` markers.

    Uses ``str.replace`` rather than ``str.format`` so braces inside the
    statement or the generated text don't blow up — the generated text is model
    output and may contain anything at all.

    The caller passes whatever the run knows about the generation
    (``belief_cluster_name``, ``statement``, ``generated_text``, and — for the
    claim-patching experiments — ``truth_claim``, ``final_user_message``,
    ``statement_truth_label``). A field the template does not mention costs
    nothing, which is what lets one judge template serve runs that know
    different things: the template names what it wants and the rest is ignored.
    ``None`` substitutes as the empty string.

    The historical three-keyword call
    ``build_eval_prompt(t, belief_cluster_name=..., statement=...,
    generated_text=...)`` is unchanged by this generalisation.
    """
    out = template
    for name, value in fields.items():
        out = out.replace("{" + name + "}", "" if value is None else str(value))
    return out


def eval_spec_key(model: str, template: str) -> str:
    """Stable identity of "who rated this, with what prompt".

    Stamped onto every rated generation as ``api_eval_key`` so a label can be
    told apart from one produced by a different judge or a since-edited
    template. Two places need that:

    * :mod:`baseline_cache` copies a whole generation dict when it reuses an
      unpatched baseline, labels included — inheriting a rating from a run whose
      judge differed would silently mix two measurements into one column;
    * re-running the standalone evaluator over a file should be idempotent
      (skip what is already rated) without also being stale (re-rate what a new
      template would rate differently).

    Keyed on the template's TEXT, not its path: editing a template in place is
    exactly the case a path-based key would miss.
    """
    h = hashlib.sha256()
    h.update(model.encode("utf-8"))
    h.update(b"\0")
    h.update(template.encode("utf-8"))
    return h.hexdigest()[:16]


def make_anthropic_client():
    """Construct an Anthropic client (reads ANTHROPIC_API_KEY from the env)."""
    from anthropic import Anthropic
    return Anthropic()


def query_api(
    client, model: str, prompt: str, *, max_tokens: int = 1024,
    temperature: float = 0.0, log: str = "[api]",
) -> str | None:
    """Send one evaluation prompt; return the raw text, or ``None`` on failure.

    Never raises: a rating that could not be obtained is a missing rating (it
    reaches the tables as ``n_unrated``), not a reason to lose a run's worth of
    generated text that has already been paid for on a GPU.
    """
    try:
        resp = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        parts = [
            b.text for b in resp.content if getattr(b, "type", None) == "text"
        ]
        return "".join(parts) if parts else None
    except Exception as e:  # never let an API hiccup abort the whole run
        print(f"{log} query failed: {e}")
        return None


def query_many(
    client, model: str, prompts: Sequence[str], *, max_tokens: int = 1024,
    temperature: float = 0.0, concurrency: int = 8, log: str = "[api]",
    on_progress: Callable[[int, int], None] | None = None,
) -> list[str | None]:
    """:func:`query_api` over many prompts, up to ``concurrency`` in flight.

    Returns the raw texts POSITIONALLY ALIGNED with ``prompts`` (a failed call
    is ``None`` in its own slot), which is what lets the caller map results back
    onto generations without threading identifiers through the pool.

    A patching run rates thousands of generations — items x directions x modes,
    plus the two baselines — and the repo's other API callers are serial, which
    at ~1.5 s a call is hours of wall time for work that is entirely
    latency-bound. ``concurrency: 1`` restores the serial behaviour exactly.

    ``on_progress(done, total)`` is called from the collecting loop (one thread)
    after each completion, so a long evaluation says where it is.
    """
    total = len(prompts)
    if total == 0:
        return []
    n_workers = max(1, int(concurrency))

    def _one(prompt: str) -> str | None:
        return query_api(client, model, prompt, max_tokens=max_tokens,
                         temperature=temperature, log=log)

    if n_workers == 1:
        out: list[str | None] = []
        for i, prompt in enumerate(prompts, 1):
            out.append(_one(prompt))
            if on_progress is not None:
                on_progress(i, total)
        return out

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        # `map` preserves input order and re-raises nothing (query_api swallows
        # its own failures), so the result list aligns with `prompts` by index.
        results: list[str | None] = []
        for i, raw in enumerate(pool.map(_one, prompts), 1):
            results.append(raw)
            if on_progress is not None:
                on_progress(i, total)
    return results


def rate_many(
    prompts: Sequence[str], *, model: str, client=None, max_tokens: int = 1024,
    temperature: float = 0.0, concurrency: int = 8, log: str = "[api]",
    on_progress: Callable[[int, int], None] | None = None,
) -> tuple[list[int | None], list[str | None], float]:
    """Query and parse in one call: ``(labels, raw_texts, seconds)``.

    The pairing every caller wants — a label per prompt, the raw text kept
    beside it so a surprising rating can be read back, and the wall time for the
    timing block.
    """
    if client is None:
        client = make_anthropic_client()
    t0 = time.perf_counter()
    raws = query_many(client, model, prompts, max_tokens=max_tokens,
                      temperature=temperature, concurrency=concurrency, log=log,
                      on_progress=on_progress)
    return [parse_label(r) for r in raws], list(raws), time.perf_counter() - t0


def mean(values: Iterable[float | None]) -> float | None:
    """Mean of the non-``None`` values, or ``None`` when there are none.

    Every open-ended statistic is a mean over ratings that may be missing, so
    the "no data" case is spelt once here rather than at each call site.
    """
    vals = [float(v) for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None
