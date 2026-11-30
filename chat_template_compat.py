"""Per-model chat-template quirks, handled in one place.

Every prompt this repo probes is rendered by
``tokenizer.apply_chat_template``. For most templates (Qwen3, Gemma, ChatML)
that render is a pure function of the messages: same messages in, same string
out, today and next month. Llama 3.x is the exception — its template stamps a
DATE into the system block, ahead of whatever system prompt we pass::

    <|start_header_id|>system<|end_header_id|>

    Cutting Knowledge Date: December 2023
    Today Date: 26 Jul 2024

    <our system prompt><|eot_id|>

The date comes from the template's own ``date_string`` variable. Llama 3.1
defaults it to the literal ``"26 Jul 2024"``; 3.2/3.3 default it to
``strftime_now("%d %b %Y")`` — i.e. *today*, so the same experiment renders a
different prompt each day. That is not cosmetic here:

* ``probe_activation_cache`` keys its entries on the full rendered prompt text,
  so a moving date silently re-extracts every layer on a new day; and
* two runs of one config would no longer be comparing byte-identical prompts.

So we pin ``date_string``. The value is the template's own fallback, which
keeps the rendered system block exactly what Llama's format calls for (and
makes 3.1, whose default this already is, render byte-identically to before
this module existed).

**Nothing changes for a template that does not read ``date_string``.**
:func:`template_kwargs` adds the pin only when the tokenizer's own template
text mentions the variable, so Qwen3 (and every other model this repo has run)
gets the identical ``apply_chat_template`` call it always got. The two
injected lines themselves are left alone: they are constant across every
example of a run, so they cannot confound a within-model contrast, and
stripping them would put the prompt off-distribution for the model.

Route renders through :func:`render_chat` rather than calling
``apply_chat_template`` directly, so a future model's quirk has one home.
"""

from __future__ import annotations

from typing import Any


# The date Llama 3.x's template falls back to when ``strftime_now`` is
# unavailable. Pass ``date_string=...`` explicitly to any renderer below to
# override it for a one-off.
PINNED_TEMPLATE_DATE = "26 Jul 2024"

_DATE_KWARG = "date_string"

# Tokenizers we have already logged the pin for (by name), so a run that
# renders 100k prompts says it once.
_announced: set[str] = set()


def _template_text(tokenizer) -> str:
    """The tokenizer's chat template as one string ("" when it has none).

    Newer tokenizers may carry a DICT of named templates (``{"default": ...,
    "tool_use": ...}``); join them so a variable used by any of them counts.
    """
    template = getattr(tokenizer, "chat_template", None)
    if isinstance(template, dict):
        return "\n".join(str(v) for v in template.values())
    return template if isinstance(template, str) else ""


def template_reads_date(tokenizer) -> bool:
    """Does this tokenizer's chat template read a ``date_string``?

    True for Llama 3.x, false for Qwen3 / Gemma / ChatML — which is exactly the
    gate on whether anything in this module applies to a render.
    """
    return _DATE_KWARG in _template_text(tokenizer)


def template_kwargs(tokenizer, **overrides: Any) -> dict[str, Any]:
    """``overrides``, plus the pinned date when (and only when) it applies.

    Returned unchanged for a template that does not read ``date_string``, and
    for a caller that passed its own — so the pin can never overwrite an
    explicit choice.
    """
    if _DATE_KWARG in overrides or not template_reads_date(tokenizer):
        return dict(overrides)
    name = str(getattr(tokenizer, "name_or_path", "") or "<tokenizer>")
    if name not in _announced:
        _announced.add(name)
        print(f"[chat_template] {name}: template stamps a date into the system "
              f"block; pinning {_DATE_KWARG}={PINNED_TEMPLATE_DATE!r} so renders "
              f"(and the activation cache keyed on them) are reproducible.",
              flush=True)
    return {**overrides, _DATE_KWARG: PINNED_TEMPLATE_DATE}


def render_chat(tokenizer, messages: list[dict], **kwargs: Any):
    """``tokenizer.apply_chat_template(messages, ...)`` with the pin applied.

    A drop-in for the direct call: same arguments, same return value.
    """
    return tokenizer.apply_chat_template(messages, **template_kwargs(tokenizer, **kwargs))


def marker_tokens(tokenizer) -> list[str]:
    """Every token string a chat template might use as a turn marker.

    ``tokenizer.all_special_tokens`` is not enough on its own: Llama 3.x's turn
    markers (``<|start_header_id|>`` / ``<|end_header_id|>``) are ADDED tokens
    that the tokenizer does not list as special — only ``<|begin_of_text|>`` and
    ``<|eot_id|>`` are — so code that isolates a turn opener by scanning the
    specials silently misses the marker it is looking for. (Silently: the caller
    then falls back to the whole rendered preamble, or reports the template as
    unsupported.) Qwen3 lists ``<|im_start|>`` in both, so the added entries
    change nothing there.

    Callers select a marker by POSITION in the rendered text, so the order here
    is irrelevant; duplicates are dropped to keep the scan short.
    """
    candidates = list(getattr(tokenizer, "all_special_tokens", None) or [])
    try:
        candidates += list(tokenizer.get_added_vocab())
    except Exception:  # pragma: no cover — tokenizer without an added vocab
        pass
    seen: set[str] = set()
    out: list[str] = []
    for tok in candidates:
        if tok and tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out
