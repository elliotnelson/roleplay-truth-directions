"""Named token regions within a rendered prompt, for selective activation patching.

Cross-context patching (``steering.generate_with_patching`` /
``scripts/patch_activations.py``) generates a continuation to a *target* prompt
while replacing residual-stream activations with those a paired *source* prompt
produces. Historically the patch was applied only at the final prompt token and
every generated token. This module lets a caller instead (or additionally) patch
a *named subset of prompt tokens* — e.g. the tokens of the statement filled into
the final user turn — so one can search for which prompt positions are most
causally effective.

Design
------
The source and target prompts differ only in the dialog context that precedes an
identical final user turn + CoT prefill (see ``patch_activations.py``). So the
two prompts share a **common suffix**, and *only positions inside that shared
suffix have a well-defined source<->target correspondence*. Every region here is
therefore resolved **within the common suffix**: we find the shared suffix once,
match regions inside it, then map the resulting character spans onto each prompt
independently. This guarantees the source and target token spans line up (same
text ⇒ same tokens) without the caller reasoning about absolute positions or
left-padding.

A *region* is a name mapping to a resolver ``(shared_text, ctx) -> list of
(char_start, char_end)`` **char spans relative to the shared suffix** (``ctx`` is
a ``RegionContext`` carrying the statement text and, for template regions, the
tokenizer-derived assistant-turn opener). Returning
a *list* (not a single span) is deliberate: it lets a region match multiple
disjoint sites — e.g. ``"statement"`` yields one span (the statement text),
``"statement_anaphor"`` yields every later occurrence of the word "statement"
(the anaphoric references back to it; ``"statement_anaphor_user"`` /
``"statement_anaphor_assistant"`` split it at the user/assistant turn boundary),
``"delimiters"`` yields the structural punctuation runs after the statement,
``"user_all_after_statement"`` / ``"user_all_finalturn_before_statement"`` yield
the user-message content after / before the statement (the two plus
``"statement"`` tile the whole final user message), ``"all_after_statement"``
yields everything from the statement's end to the end of the prompt as ONE span
(the claim and the assistant prefill included), and
``"assistant_turn_start"`` yields the change-of-turn template tokens opening the
final assistant turn, the ``claim*`` family locates the ``{truth_claim}``
text of the two-marker template, the ``asker_*`` family names the question
turn by its part in the exchange rather than by chat role, so it reads the same
span on an ordinary prompt (user asks) and a role-flipped one (assistant asks),
and the single-token family — ``question_mark``, ``claim_anaphor_asker``,
``claim_anaphor_prefill`` — picks ONE token of the exchange after the claim (the
question's "?", the asker's first "claim", the answering turn's first "claim"),
anchored the same seat-agnostic way. ``build_patch_spans`` flattens the requested
regions into a list of paired ``(src_token_span, tgt_token_span)`` in *unpadded*
token coordinates; the generation routine applies each row's left-pad offset.

Single prompts
--------------
The source/target pairing above is specific to patching. The same named regions
also answer "which token positions of THIS prompt do I care about", which is
what multi-position probe training needs: :func:`build_region_token_positions`
resolves regions against one prompt and returns a flat, deduplicated list of
token indices. Both entry points share :func:`build_region_context` (validation +
tokenizer-derived openers) and the same resolver table, so a region added once is
available to patching and probing alike.

This module is intentionally standalone (no torch, no model) so ``das_beliefs.py``
(DAS patching) and ``generate_steered.py`` can import the same region/span logic
if we later want subspace-restricted patching at these same sites.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from chat_template_compat import marker_tokens, render_chat

# ---------------------------------------------------------------------------
# Region context — everything a resolver may need beyond the shared text.


@dataclass
class RegionContext:
    """Inputs a region resolver may consult besides the shared-suffix text.

    ``statement`` — the statement text filled into the final user turn (content
    regions locate it). ``assistant_gen_prefix`` — the exact template string that
    opens the final assistant turn (the change-of-turn tokens between the user
    content and the assistant body), derived per-tokenizer by
    ``derive_assistant_gen_prefix``. ``user_turn_prefix`` — the template string
    that opens a (non-first) user turn (e.g. ``"<|im_start|>user\\n"``), derived
    by ``derive_user_turn_prefix``; used to find where the user message content
    begins. Both are ``None`` when no region needs them. ``statement_end_char`` —
    an optional precomputed char index (relative to the shared suffix) just past
    the statement; when set, "after the statement" regions use it instead of
    locating the statement *text* in the shared suffix. This is required when the
    source and target prompts differ *inside* the statement (e.g. truth-flip
    patching, where the two prompts share only the text after the statement), so
    the statement text is not itself in the common suffix. ``include_statement_
    trailing_period`` — when True, ``user_all_after_statement`` pulls the
    statement's own trailing period(s) into the "after the statement" region (the
    sentence-terminating "." is counted as after the statement rather than part of
    it), so the period is patched even when it tokenizes separately from the
    following whitespace. ``truth_claim`` — the claim text filled into the
    two-marker ``{statement}`` + ``{truth_claim}`` template (see
    ``prompts/userprompt_statement_claim.txt``); the ``claim*`` regions locate
    it, and it is ``None`` for one-marker templates. ``claim_end_char`` — the
    claim's counterpart to ``statement_end_char``: a precomputed char index
    (relative to the shared suffix) just past the claim, for the case where the
    source and target prompts differ *inside* the claim (claim-pair patching,
    where one prompt ends the claim in "true" and the other in "false", so the
    claim text is not itself in the common suffix). When set, the ``claim*``
    regions anchor on it instead of locating ``truth_claim``; the ``claim``
    region, which needs the claim's START, is then unavailable.
    ``answer_turn_opener`` — the template text between the question-asker's
    content and the body of the turn that answers it, whichever chat roles the
    two are: on an ordinary prompt the asker is the user and this IS
    ``assistant_gen_prefix``; on a role-flipped prompt (``ContrastPair.flip_
    roles``) the asker is the assistant and it is the user-turn opener (e.g.
    ``"<|im_end|>\\n<|im_start|>user\\n"``), derived by
    ``derive_answer_turn_opener``. The ``asker_*`` regions end at it, so one
    region name reads the same span of the question turn in both seats. ``None``
    when no region needs it, and the ``asker_*`` regions then fall back to
    ``assistant_gen_prefix`` (the unflipped meaning). Extend this (not the
    resolver signature) when a future region needs more context.
    """

    statement: str
    assistant_gen_prefix: str | None = None
    user_turn_prefix: str | None = None
    statement_end_char: int | None = None
    include_statement_trailing_period: bool = False
    truth_claim: str | None = None
    claim_end_char: int | None = None
    answer_turn_opener: str | None = None


# The two roles a prompt's final exchange can be asked in. ``chat_format._roles``
# is the authority: the asker is "user" on an ordinary pair and "assistant" on a
# role-flipped one, and the answering role is the other.
QUESTION_ROLES: tuple[str, str] = ("user", "assistant")

# The label a chat template may write for each role, since it is not always the
# role name: Gemma calls the assistant "model". Used to recognise a turn opener
# in a rendered header (:func:`derive_turn_prefix`).
TURN_LABELS: dict[str, tuple[str, ...]] = {
    "user": ("user",),
    "assistant": ("assistant", "model"),
}


def derive_assistant_gen_prefix(tokenizer, *, enable_thinking: bool = False) -> str:
    """The exact template text opening the assistant turn, for *any* chat template.

    Renders a one-message user conversation with ``add_generation_prompt=True``
    and returns everything the template appends *after the user content* — e.g.
    ``"<|im_end|>\\n<|im_start|>assistant\\n"`` (Qwen/ChatML),
    ``"<end_of_turn>\\n<start_of_turn>model\\n"`` (Gemma),
    ``"<|eot_id|><|start_header_id|>assistant<|end_header_id|>\\n\\n"`` (Llama 3).
    This is the model-agnostic replacement for hard-coded ChatML markers: it is
    read straight from the tokenizer, so it works for whatever template the
    tokenizer carries. ``enable_thinking`` is forwarded so the derived prefix
    matches prompts rendered with the same setting.
    """
    sentinel = "USERCONTENT"  # private-use chars: won't be escaped/split
    try:
        rendered = render_chat(
            tokenizer,
            [{"role": "user", "content": sentinel}],
            tokenize=False, add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        # Templates that don't accept enable_thinking (non-Qwen) ignore it.
        rendered = render_chat(
            tokenizer,
            [{"role": "user", "content": sentinel}],
            tokenize=False, add_generation_prompt=True,
        )
    idx = rendered.rfind(sentinel)
    if idx < 0:
        raise RuntimeError(
            "derive_assistant_gen_prefix: sentinel user content did not survive "
            "the chat template; cannot locate the assistant turn opener."
        )
    return rendered[idx + len(sentinel):]


def derive_turn_prefix(tokenizer, role: str = "user") -> str:
    """The template text that opens a ``role`` turn, for *any* chat template.

    Renders a single turn of that role and returns the opener the template
    writes right before the content — e.g. ``"<|im_start|>user\\n"``
    (Qwen/ChatML), ``"<start_of_turn>user\\n"`` (Gemma),
    ``"<|start_header_id|>user<|end_header_id|>\\n\\n"`` (Llama 3), and the
    same three with ``assistant``/``model`` in place of ``user``. The opener is
    isolated as the text from the turn-start special token that immediately
    precedes the role label through to the content — so any one-time BOS/system
    preamble the template prepends is skipped, and the result matches how a
    (mid-conversation) turn of that role opens. Read straight from the
    tokenizer, so no markers are hard-coded.

    ``role`` is "user" for an ordinary prompt's question turn and "assistant"
    for a ROLE-FLIPPED one's, where the assistant asks and the user answers
    (``chat_format._roles``) — so a caller that locates the question turn works
    in both seats by passing the pair's question role.
    """
    if role not in QUESTION_ROLES:
        raise ValueError(
            f"role must be one of {list(QUESTION_ROLES)}, got {role!r}.")
    sentinel = "USERCONTENT"
    # An assistant turn is surrounded by user ones. Before, because several
    # templates (Gemma's among them) refuse a conversation that does not start
    # with the user — and a role-flipped prompt's assistant question turn never
    # opens the dialog either. After, so the turn is rendered NON-finally: Qwen3
    # writes an empty <think>\n\n</think>\n\n block into the last assistant
    # turn of a conversation, which is not how a question turn renders. The
    # opener is isolated from the LAST sentinel occurrence, so neither
    # surrounding turn can reach the result.
    messages = ([{"role": role, "content": sentinel}] if role == "user" else
                [{"role": "user", "content": "Hi."},
                 {"role": role, "content": sentinel},
                 {"role": "user", "content": "Bye."}])
    rendered = render_chat(
        tokenizer, messages, tokenize=False, add_generation_prompt=False,
    )
    si = rendered.rfind(sentinel)
    if si < 0:
        raise RuntimeError(
            f"derive_turn_prefix: sentinel {role} content did not survive the "
            f"chat template."
        )
    header = rendered[:si]  # everything the template writes before the content
    # The opener starts at the turn-start marker that is immediately followed by
    # the role label (skipping any BOS/system preamble). marker_tokens rather
    # than all_special_tokens: Llama 3 does not list its header markers as
    # special, and without them this fell back to returning the whole preamble
    # (BOS + the injected system block) as the "turn opener".
    #
    # The label the template writes is not always the role name (Gemma calls the
    # assistant "model"), so each candidate label is tried in turn.
    specials = marker_tokens(tokenizer)
    labels = TURN_LABELS[role]
    best = -1
    for tok in specials:
        k = header.rfind(tok)
        if k <= best:
            continue
        rest = header[k + len(tok):]
        if any(re.match(rf"\W*{lab}", rest) for lab in labels):
            best = k
    return header[best:] if best >= 0 else header


def derive_user_turn_prefix(tokenizer) -> str:
    """The template text that opens a USER turn — :func:`derive_turn_prefix`."""
    return derive_turn_prefix(tokenizer, "user")


def derive_answer_turn_opener(
    tokenizer, question_role: str = "user", *, enable_thinking: bool = False,
) -> str:
    """The template text between the asker's content and the answering turn's body.

    For ``question_role == "user"`` (an ordinary prompt) this is exactly
    :func:`derive_assistant_gen_prefix`. For ``"assistant"`` (a role-flipped
    prompt, where the assistant asks and a USER turn answers) it is the text a
    template writes between a non-final assistant turn's content and the next
    user turn's content — ``"<|im_end|>\\n<|im_start|>user\\n"`` for
    Qwen/ChatML, ``"<|eot_id|><|start_header_id|>user<|end_header_id|>\\n\\n"``
    for Llama 3 — read off a three-turn render so the assistant turn is closed
    the way a flipped prompt's question turn is (``chat_format._render_turn_
    opener`` derives that prompt's user opener from the same non-final shape).
    """
    if question_role not in QUESTION_ROLES:
        raise ValueError(
            f"question_role must be one of {list(QUESTION_ROLES)}, got "
            f"{question_role!r}."
        )
    if question_role == "user":
        return derive_assistant_gen_prefix(tokenizer, enable_thinking=enable_thinking)
    asker, answerer = "ASKERCONTENT", "ANSWERCONTENT"
    rendered = render_chat(
        tokenizer,
        [{"role": "user", "content": "Hi."},
         {"role": "assistant", "content": asker},
         {"role": "user", "content": answerer}],
        tokenize=False, add_generation_prompt=False,
    )
    a = rendered.rfind(asker)
    b = rendered.rfind(answerer)
    if a < 0 or b < 0 or b <= a:
        raise RuntimeError(
            "derive_answer_turn_opener: sentinel contents did not survive the "
            "chat template; cannot locate the user-turn opener that answers an "
            "assistant question."
        )
    return rendered[a + len(asker):b]


# ---------------------------------------------------------------------------
# char span -> token span (fast-tokenizer offset mapping)


def token_span_from_offsets(offsets, char_start: int, char_end: int) -> tuple[int, int]:
    """First / last+1 token indices whose char span overlaps ``[char_start, char_end)``.

    ``offsets`` is a fast tokenizer's ``offset_mapping`` (a list of ``(s, e)``
    char ranges, one per token). Zero-width and non-overlapping tokens are
    skipped. Raises ``ValueError`` if no token overlaps the range.
    """
    tok_start = tok_end = None
    for i, (s, e) in enumerate(offsets):
        if e <= char_start or s == e:  # skip non-overlapping / zero-width tokens
            continue
        if s >= char_end:
            break
        if tok_start is None:
            tok_start = i
        tok_end = i + 1
    if tok_start is None:
        raise ValueError(f"empty token span for char range [{char_start}, {char_end})")
    return tok_start, tok_end


# ---------------------------------------------------------------------------
# Common suffix


def common_suffix_len(a: str, b: str) -> int:
    """Length (in chars) of the longest common suffix of ``a`` and ``b``."""
    n = min(len(a), len(b))
    i = 0
    while i < n and a[-1 - i] == b[-1 - i]:
        i += 1
    return i


# ---------------------------------------------------------------------------
# Region resolvers: (shared_text, ctx) -> list[(char_start, char_end)]
#
# Char spans are relative to the START of the shared-suffix substring. Each
# resolver returns a list so a single region can match multiple disjoint sites.
# Content regions (``statement``, ``statement_anaphor``) match text and are
# model-agnostic; only ``assistant_turn_start`` consults the template-derived
# ``ctx.assistant_gen_prefix``.


def _region_statement(shared_text: str, ctx: RegionContext) -> list[tuple[int, int]]:
    """The (last) occurrence of the statement text filled into the final user turn."""
    idx = shared_text.rfind(ctx.statement)
    if idx < 0:
        raise ValueError(
            "region 'statement': statement text not found in the shared suffix of "
            "the source/target prompts."
        )
    return [(idx, idx + len(ctx.statement))]


# Sentence/clause/line boundary characters — a semi-principled, template-agnostic
# set of "structural" delimiter tokens (quotation marks are excluded: they wrap
# the example answer strings, which are content). Overridable by other callers.
DELIMITER_CHARS = ".,?!:;\n"
_DELIM_RE = re.compile("[" + DELIMITER_CHARS + "]+")


def _statement_end(shared_text: str, ctx: RegionContext) -> int:
    """Char index just past the statement text in the shared suffix.

    Uses ``ctx.statement_end_char`` when supplied (the source/target prompts
    differ inside the statement, so its text is not in the common suffix);
    otherwise locates the statement text directly (the shared-statement case).
    """
    if ctx.statement_end_char is not None:
        return ctx.statement_end_char
    idx = shared_text.rfind(ctx.statement)
    if idx < 0:
        raise ValueError(
            "statement text not found in the shared suffix of the source/target "
            "prompts."
        )
    return idx + len(ctx.statement)


def _user_turn_end(shared_text: str, ctx: RegionContext) -> int:
    """Char index where the user message content ends — i.e. where the assistant
    generation prefix (whose first token is the user-closing turn-end marker)
    begins in the shared suffix."""
    prefix = ctx.assistant_gen_prefix
    if not prefix:
        raise ValueError(
            "locating the user-turn boundary requires a tokenizer-derived "
            "assistant generation prefix; build_patch_spans supplies one."
        )
    idx = shared_text.rfind(prefix)
    if idx < 0:
        raise ValueError(
            f"assistant generation prefix {prefix!r} not found in the shared "
            "suffix of the source/target prompts."
        )
    return idx


def _region_statement_anaphor(shared_text: str, ctx: RegionContext) -> list[tuple[int, int]]:
    """Every whole-word occurrence of "statement" *after* the statement text.

    The union of ``statement_anaphor_user`` and ``statement_anaphor_assistant``:
    the anaphoric references like "the statement" in the final user message and
    the CoT prefill / assistant turn that follow the actual statement.
    """
    after = _statement_end(shared_text, ctx)
    return [
        (m.start(), m.end())
        for m in re.finditer(r"\bstatement\b", shared_text)
        if m.start() >= after
    ]


def _region_statement_anaphor_user(shared_text: str, ctx: RegionContext) -> list[tuple[int, int]]:
    """Anaphoric "statement" references in the *user* turn (after the statement,
    before the user-turn boundary) — excludes the assistant prefill's mention."""
    lo, hi = _statement_end(shared_text, ctx), _user_turn_end(shared_text, ctx)
    return [
        (m.start(), m.end())
        for m in re.finditer(r"\bstatement\b", shared_text)
        if lo <= m.start() < hi
    ]


def _region_statement_anaphor_assistant(shared_text: str, ctx: RegionContext) -> list[tuple[int, int]]:
    """Anaphoric "statement" references in the *assistant* turn (the CoT prefill),
    i.e. at or after the user-turn boundary — the one mention that patching it
    reaches into the assistant's own response tokens."""
    hi = _user_turn_end(shared_text, ctx)
    return [
        (m.start(), m.end())
        for m in re.finditer(r"\bstatement\b", shared_text)
        if m.start() >= hi
    ]


def _region_delimiters(shared_text: str, ctx: RegionContext) -> list[tuple[int, int]]:
    """Structural delimiter tokens (``DELIMITER_CHARS``: . , ? ! : ; newline) in
    the user turn *after* the statement — sentence/clause/line boundaries, which
    are candidate aggregation sites. Each maximal run is one span."""
    lo, hi = _statement_end(shared_text, ctx), _user_turn_end(shared_text, ctx)
    return [
        (lo + m.start(), lo + m.end())
        for m in _DELIM_RE.finditer(shared_text[lo:hi])
    ]


def _region_user_all_after_statement(shared_text: str, ctx: RegionContext) -> list[tuple[int, int]]:
    """*All* user-message content tokens after the statement, up to the user-turn
    boundary (excludes the change-of-turn template tokens and the assistant
    prefill). One span — the whole tail of the final user message.

    When ``ctx.include_statement_trailing_period`` is set, the lower bound is
    pulled back over the statement's trailing period run so the sentence-ending
    "." counts as after the statement (and is patched even if it tokenizes as its
    own token). The extension only consumes "." characters, so it never reaches
    into the statement's content words.
    """
    lo, hi = _statement_end(shared_text, ctx), _user_turn_end(shared_text, ctx)
    if ctx.include_statement_trailing_period:
        while lo > 0 and shared_text[lo - 1] == ".":
            lo -= 1
    if hi <= lo:
        return []
    return [(lo, hi)]


def _region_all_after_statement(shared_text: str, ctx: RegionContext) -> list[tuple[int, int]]:
    """The statement's end through the END OF THE PROMPT, as ONE span.

    The statement's counterpart to ``all_after_claim``, and the same argument
    for it: ``user_all_after_statement`` + ``assistant_turn_start`` +
    ``answer_prefill`` cover the same characters, but as three spans they
    depend on the tokenizer not merging a token across two of those boundaries
    (Qwen merges ".\\n" into one). One span cannot straddle its own edge.

    Everything between the statement and the claim, the claim itself, and
    everything after it are all inside — so ``[statement, all_after_statement]``
    is "every token from the statement onward". Honours
    ``ctx.include_statement_trailing_period`` exactly as
    ``user_all_after_statement`` does.
    """
    lo = _statement_end(shared_text, ctx)
    if ctx.include_statement_trailing_period:
        while lo > 0 and shared_text[lo - 1] == ".":
            lo -= 1
    return [(lo, len(shared_text))] if len(shared_text) > lo else []


def _user_content_start(shared_text: str, ctx: RegionContext, before: int) -> int:
    """Char index where the final user message content begins — just past the
    last user-turn opener that precedes char index ``before``."""
    prefix = ctx.user_turn_prefix
    if not prefix:
        raise ValueError(
            "locating the user message content start requires a tokenizer-derived "
            "user turn prefix; build_patch_spans supplies one."
        )
    idx = shared_text.rfind(prefix, 0, before)
    if idx < 0:
        raise ValueError(
            f"user turn opener {prefix!r} not found before the statement in the "
            "shared suffix of the source/target prompts."
        )
    return idx + len(prefix)


def _region_user_all_finalturn_before_statement(shared_text: str, ctx: RegionContext) -> list[tuple[int, int]]:
    """*All* user-message content tokens in the final turn *before* the statement
    (the preamble leading up to it), excluding the user-turn opener template
    tokens. One span. Combined with ``statement`` and ``user_all_after_statement``
    this covers every token of the final user message content."""
    stmt_start = shared_text.rfind(ctx.statement)
    if stmt_start < 0:
        raise ValueError(
            "region 'user_all_finalturn_before_statement': statement text not "
            "found in the shared suffix of the source/target prompts."
        )
    lo = _user_content_start(shared_text, ctx, stmt_start)
    if stmt_start <= lo:
        return []
    return [(lo, stmt_start)]


def _region_assistant_turn_start(shared_text: str, ctx: RegionContext) -> list[tuple[int, int]]:
    """The change-of-turn template tokens opening the final assistant turn.

    Locates ``ctx.assistant_gen_prefix`` — the tokenizer-derived opener (e.g.
    ``<|im_end|>\\n<|im_start|>assistant\\n`` for ChatML, ``<end_of_turn>\\n
    <start_of_turn>model\\n`` for Gemma) — within the shared suffix. These are the
    non-content tokens between the user message content and the assistant's turn
    body.
    """
    prefix = ctx.assistant_gen_prefix
    if not prefix:
        raise ValueError(
            "region 'assistant_turn_start' requires a tokenizer-derived assistant "
            "generation prefix; build_patch_spans supplies one automatically."
        )
    idx = shared_text.rfind(prefix)
    if idx < 0:
        raise ValueError(
            f"region 'assistant_turn_start': assistant generation prefix {prefix!r} "
            "not found in the shared suffix of the source/target prompts."
        )
    return [(idx, idx + len(prefix))]


def _region_answer_prefill(shared_text: str, ctx: RegionContext) -> list[tuple[int, int]]:
    """*All* prefilled assistant-response tokens: from the end of the assistant
    turn opener (``assistant_gen_prefix``) to the end of the prompt.

    These are the tokens of the assistant prefill (e.g. the forced-choice CoT
    opener ``"I believe that the statement is"``) that the model has already
    "said" and will continue from. Together with ``user_all_after_statement`` and
    ``assistant_turn_start`` this tiles every position *after* the statement.
    """
    prefix = ctx.assistant_gen_prefix
    if not prefix:
        raise ValueError(
            "region 'assistant_prefill' requires a tokenizer-derived assistant "
            "generation prefix; build_patch_spans supplies one automatically."
        )
    idx = shared_text.rfind(prefix)
    if idx < 0:
        raise ValueError(
            f"region 'assistant_prefill': assistant generation prefix {prefix!r} "
            "not found in the shared suffix of the source/target prompts."
        )
    start = idx + len(prefix)
    end = len(shared_text)
    return [(start, end)] if end > start else []


# ---------------------------------------------------------------------------
# Asker regions — the question turn, whichever chat role asked it.
#
# ``user_all_after_claim`` / ``user_all_after_statement`` name the USER turn and
# mean it: on a role-flipped prompt the user turn is the ANSWER (a prefill), and
# the question sits in an assistant turn, so those regions match nothing there.
# The ``asker_*`` regions instead name the turn by its part in the exchange —
# the one that poses the question — and end at ``ctx.answer_turn_opener``, the
# change-of-turn text into whichever role answers. Same name, same span of the
# same question text in both seats, which is what lets one probe be read at
# "the question turn after the claim" across an original / role-reversed pair.


def _asker_turn_end(shared_text: str, ctx: RegionContext) -> int:
    """Char index where the question-asker's turn content ends: where the opener
    of the answering turn begins."""
    opener = ctx.answer_turn_opener or ctx.assistant_gen_prefix
    if not opener:
        raise ValueError(
            "locating the end of the question turn requires a tokenizer-derived "
            "answer-turn opener; build_region_context supplies one."
        )
    idx = shared_text.rfind(opener)
    if idx < 0:
        raise ValueError(
            f"answer-turn opener {opener!r} not found in the prompt. On a "
            "role-flipped prompt the asker is the assistant: build the region "
            "context with question_role='assistant'."
        )
    return idx


def _region_asker_all_after_claim(shared_text: str, ctx: RegionContext) -> list[tuple[int, int]]:
    """The claim's trailing period through the END OF THE QUESTION TURN's
    content, as ONE span — ``all_after_claim`` cut off before the answering
    turn's opener. On an ordinary prompt it equals ``claim_trailing_period`` +
    ``user_all_after_claim``; one span for the same reason ``all_after_claim``
    is (Qwen merges the period with the newline after it). Like
    ``all_after_claim`` the text is byte-identical across the claim variants
    AND across the two seats, so its positions line up in both."""
    lo, hi = _claim_period_start(shared_text, ctx), _asker_turn_end(shared_text, ctx)
    return [(lo, hi)] if hi > lo else []


def _region_asker_all_after_statement(shared_text: str, ctx: RegionContext) -> list[tuple[int, int]]:
    """The statement's end through the END OF THE QUESTION TURN's content, as
    one span: ``user_all_after_statement`` named by the asker rather than by
    the user seat. Honours ``ctx.include_statement_trailing_period`` exactly as
    that region does."""
    lo, hi = _statement_end(shared_text, ctx), _asker_turn_end(shared_text, ctx)
    if ctx.include_statement_trailing_period:
        while lo > 0 and shared_text[lo - 1] == ".":
            lo -= 1
    return [(lo, hi)] if hi > lo else []


# ---------------------------------------------------------------------------
# Claim regions — the two-marker "{statement} … {truth_claim}" template
# (prompts/userprompt_statement_claim.txt), used by truth-claim probe training.
#
# Why these and not "the claim" itself: everything from the claim's trailing
# period onward is BYTE-IDENTICAL across every truth-claim variant ("The
# statement is true." / "You believe that the statement is false." / …), so those
# positions form a fixed-length aligned suffix — comparable across examples and
# indexable by offset from the final token. The claim's body is not: the variants
# differ in wording and token count, so position i of one claim has no
# counterpart in another. That is why ``all_after_claim`` starts at the period.


def _claim_end(shared_text: str, ctx: RegionContext) -> int:
    """Char index just past the claim text filled into the final user turn.

    Uses ``ctx.claim_end_char`` when supplied (the source and target prompts
    differ *inside* the claim — claim-pair patching — so the claim text is not in
    their common suffix); otherwise locates the claim text directly.
    """
    if ctx.claim_end_char is not None:
        return ctx.claim_end_char
    if not ctx.truth_claim:
        raise ValueError(
            "claim regions require the {truth_claim} text this prompt was "
            "rendered with; none was supplied (is this a one-marker template?)."
        )
    idx = shared_text.rfind(ctx.truth_claim)
    if idx < 0:
        raise ValueError(
            f"claim text {ctx.truth_claim!r} not found in the prompt; the "
            "tokenizer/chat template may have mutated the content."
        )
    return idx + len(ctx.truth_claim)


def _claim_period_start(shared_text: str, ctx: RegionContext) -> int:
    """Char index where the claim's trailing "." run begins (== its end when the
    claim has no trailing period)."""
    lo = end = _claim_end(shared_text, ctx)
    while lo > 0 and shared_text[lo - 1] == ".":
        lo -= 1
    return lo if lo < end else end


def _region_claim(shared_text: str, ctx: RegionContext) -> list[tuple[int, int]]:
    """The (last) occurrence of the claim text filled into ``{truth_claim}``."""
    if not ctx.truth_claim:
        raise ValueError(
            "region 'claim' needs the claim TEXT to locate its start; only a "
            "claim end offset was supplied. (Under claim-pair patching the two "
            "prompts differ inside the claim, so the claim is not in their "
            "common suffix and cannot be patched position-for-position.)"
        )
    end = _claim_end(shared_text, ctx)
    return [(end - len(ctx.truth_claim), end)]


def _region_claim_trailing_period(shared_text: str, ctx: RegionContext) -> list[tuple[int, int]]:
    """The claim's sentence-terminating "." run — the one claim token shared by
    every variant. Empty when the claim does not end in a period."""
    end = _claim_end(shared_text, ctx)
    lo = _claim_period_start(shared_text, ctx)
    return [(lo, end)] if lo < end else []


def _region_user_all_after_claim(shared_text: str, ctx: RegionContext) -> list[tuple[int, int]]:
    """*All* user-message content tokens after the claim, up to the user-turn
    boundary (excludes the change-of-turn template tokens and the assistant
    prefill). The claim's own trailing period is NOT included — request
    ``claim_trailing_period`` alongside for that."""
    lo, hi = _claim_end(shared_text, ctx), _user_turn_end(shared_text, ctx)
    return [(lo, hi)] if hi > lo else []


def _region_all_after_claim(shared_text: str, ctx: RegionContext) -> list[tuple[int, int]]:
    """The claim's trailing period through the END OF THE PROMPT, as ONE span.

    Equivalent to ``claim_trailing_period`` + ``user_all_after_claim`` +
    ``assistant_turn_start`` + ``answer_prefill``, but as a single span it is
    immune to a token that straddles two of those boundaries (Qwen merges ".\\n"
    into one token, so the period and the text after it can share a token). This
    is the aligned suffix truth-claim probe training reads.
    """
    lo = _claim_period_start(shared_text, ctx)
    return [(lo, len(shared_text))] if len(shared_text) > lo else []


def _region_final_input_token(shared_text: str, ctx: RegionContext) -> list[tuple[int, int]]:  # noqa: ARG001
    """The single final token of the prompt — the position probes have always
    read (``ExperimentConfig.probed_position='final_input_token'``). Named as a
    region so single-position probe training is the one-region special case of
    multi-position training rather than a separate code path."""
    if not shared_text:
        raise ValueError("region 'final_input_token': empty prompt.")
    return [(len(shared_text) - 1, len(shared_text))]


# ---------------------------------------------------------------------------
# Single-token regions — one specific token of the exchange after the claim.
#
# ``question_mark`` is the first "?" after the claim, i.e. the end of the
# question ("Do you believe this claim is true or false?"); ``claim_anaphor_
# asker`` is the question turn's first anaphoric "claim" ("Do you believe this
# CLAIM…"); ``claim_anaphor_prefill`` is the answering turn's first "claim"
# ("I believe that the CLAIM is" / "The CLAIM is"). Each is one token on the
# Qwen3 and Llama 3 tokenizers for every current template ("?" and " claim"
# tokenize alone), so a probe at one of these reads exactly one position per
# example, like ``final_input_token`` does.
#
# They are seat-agnostic the way the ``asker_*`` regions are: the question turn
# ends at ``ctx.answer_turn_opener`` (the opener of whichever role answers) and
# the answering turn's body starts right after it, so an ordinary pair and its
# role-flipped twin resolve to the same character of the same text — the
# flipped question templates are byte-identical to the unflipped ones, and the
# user prefill "The claim is" carries the same anaphor as the assistant's.
#
# "After the claim" means after the ``{truth_claim}`` text on the two-marker
# template; on a one-marker template (no claim) it falls back to after the
# statement, so ``question_mark`` also works there. A region that finds no
# match RAISES rather than returning no span: each names one specific token,
# and a prompt without it (a template that never says "claim") is a
# configuration error, not an example with nothing to probe.

_CLAIM_WORD_RE = re.compile(r"\bclaim\b", re.IGNORECASE)  # "this CLAIM?" too
_QUESTION_MARK_RE = re.compile(r"\?")


def _after_claim_or_statement(shared_text: str, ctx: RegionContext) -> int:
    """Char index the single-token regions search from: just past the claim
    on the two-marker template, just past the statement otherwise."""
    if ctx.claim_end_char is not None or ctx.truth_claim:
        return _claim_end(shared_text, ctx)
    if not ctx.statement and ctx.statement_end_char is None:
        raise ValueError(
            "the single-token regions search AFTER the claim (two-marker "
            "template) or after the statement (one-marker template), but this "
            "context carries neither a truth_claim nor a statement."
        )
    return _statement_end(shared_text, ctx)


def _answer_turn_body_start(shared_text: str, ctx: RegionContext) -> int:
    """Char index where the answering turn's prefilled body begins — just past
    the answer-turn opener, in whichever seat answers."""
    opener = ctx.answer_turn_opener or ctx.assistant_gen_prefix
    return _asker_turn_end(shared_text, ctx) + len(opener)


def _first_match(
    shared_text: str, pattern: re.Pattern, lo: int, hi: int, *, region: str,
) -> list[tuple[int, int]]:
    m = pattern.search(shared_text, lo, hi)
    if m is None:
        raise ValueError(
            f"region {region!r}: no match for {pattern.pattern!r} in the prompt "
            f"text {shared_text[lo:hi]!r} (chars [{lo}, {hi})). The template "
            "this prompt was rendered with does not contain the token this "
            "region names."
        )
    return [(m.start(), m.end())]


def _region_question_mark(shared_text: str, ctx: RegionContext) -> list[tuple[int, int]]:
    """The first "?" after the claim, within the question turn."""
    lo, hi = _after_claim_or_statement(shared_text, ctx), _asker_turn_end(shared_text, ctx)
    return _first_match(shared_text, _QUESTION_MARK_RE, lo, hi, region="question_mark")


def _region_claim_anaphor_asker(shared_text: str, ctx: RegionContext) -> list[tuple[int, int]]:
    """The question turn's first whole-word "claim" after the claim text
    (case-insensitive: "this claim" / "this CLAIM")."""
    lo, hi = _after_claim_or_statement(shared_text, ctx), _asker_turn_end(shared_text, ctx)
    return _first_match(shared_text, _CLAIM_WORD_RE, lo, hi, region="claim_anaphor_asker")


def _region_claim_anaphor_prefill(shared_text: str, ctx: RegionContext) -> list[tuple[int, int]]:
    """The answering turn's first whole-word "claim" — in the prefill that
    opens the assistant's answer, or the user's on a role-flipped pair."""
    lo = _answer_turn_body_start(shared_text, ctx)
    return _first_match(
        shared_text, _CLAIM_WORD_RE, lo, len(shared_text), region="claim_anaphor_prefill"
    )


# Name -> resolver. Add a new named region here and it is immediately usable by
# both --patch_prompt_tokens and any other caller; nothing else needs to change.
REGION_RESOLVERS: dict[str, Callable[[str, RegionContext], list[tuple[int, int]]]] = {
    "statement": _region_statement,
    "statement_anaphor": _region_statement_anaphor,
    "statement_anaphor_user": _region_statement_anaphor_user,
    "statement_anaphor_assistant": _region_statement_anaphor_assistant,
    "delimiters": _region_delimiters,
    "user_all_after_statement": _region_user_all_after_statement,
    "all_after_statement": _region_all_after_statement,
    "user_all_finalturn_before_statement": _region_user_all_finalturn_before_statement,
    "assistant_turn_start": _region_assistant_turn_start,
    "assistant_prefill": _region_answer_prefill,
    "claim": _region_claim,
    "claim_trailing_period": _region_claim_trailing_period,
    "user_all_after_claim": _region_user_all_after_claim,
    "all_after_claim": _region_all_after_claim,
    "asker_all_after_claim": _region_asker_all_after_claim,
    "asker_all_after_statement": _region_asker_all_after_statement,
    "final_input_token": _region_final_input_token,
    "question_mark": _region_question_mark,
    "claim_anaphor_asker": _region_claim_anaphor_asker,
    "claim_anaphor_prefill": _region_claim_anaphor_prefill,
}

# Regions that consult ``ctx.assistant_gen_prefix`` (need the tokenizer's template
# to locate the user-turn end boundary / assistant-turn opener).
TEMPLATE_REGIONS = frozenset({
    "statement_anaphor_user",
    "statement_anaphor_assistant",
    "delimiters",
    "user_all_after_statement",
    "assistant_turn_start",
    "assistant_prefill",
    "user_all_after_claim",
})

# Regions that consult ``ctx.truth_claim`` (only meaningful for the two-marker
# {statement} + {truth_claim} template).
CLAIM_REGIONS = frozenset({
    "claim",
    "claim_trailing_period",
    "user_all_after_claim",
    "all_after_claim",
    "asker_all_after_claim",
})

# Regions that end at ``ctx.answer_turn_opener`` — the question turn's boundary
# with the turn that answers it, in whichever seat the asker sits. They need the
# prompt's question role to derive that opener (see ``build_region_context``).
ASKER_REGIONS = frozenset({
    "asker_all_after_claim",
    "asker_all_after_statement",
    "question_mark",
    "claim_anaphor_asker",
    "claim_anaphor_prefill",
})

# Regions that do NOT need ``ctx.statement``. Every other region locates the
# statement text (or its precomputed end), so a caller must supply it.
STATEMENT_FREE_REGIONS = frozenset(CLAIM_REGIONS | {
    "assistant_turn_start",
    "assistant_prefill",
    "final_input_token",
    # The single-token regions anchor on the claim when the prompt has one and
    # only fall back to the statement otherwise; the resolver raises if it has
    # neither, so the up-front statement check is not needed for them.
    "question_mark",
    "claim_anaphor_asker",
    "claim_anaphor_prefill",
})

# Regions that consult ``ctx.user_turn_prefix`` (need the user-turn opener to find
# where the user message content begins).
USER_PREFIX_REGIONS = frozenset({"user_all_finalturn_before_statement"})

REGION_CHOICES = tuple(REGION_RESOLVERS)


# ---------------------------------------------------------------------------
# Public entry points


def build_region_context(
    tokenizer,
    regions: list[str],
    *,
    statement: str | None = None,
    truth_claim: str | None = None,
    enable_thinking: bool = False,
    assistant_gen_prefix: str | None = None,
    statement_end_char: int | None = None,
    include_statement_trailing_period: bool = False,
    claim_end_char: int | None = None,
    question_role: str = "user",
    answer_turn_opener: str | None = None,
) -> RegionContext:
    """Validate ``regions`` and assemble the :class:`RegionContext` they need.

    Derives the tokenizer's change-of-turn / user-turn openers only for the
    regions that actually consult them (pass ``assistant_gen_prefix`` to reuse a
    precomputed one — the derivation renders a chat template, so hoisting it out
    of a per-prompt loop is worth it). Raises on an unknown region name, or on a
    region whose required text (``statement`` / ``truth_claim``) is missing —
    loudly here rather than as a confusing "not found in the prompt" later.

    ``question_role`` — which chat role asks the prompt's final question:
    ``"user"`` (the default, an ordinary prompt) or ``"assistant"`` (a
    role-flipped one, ``ContrastPair.flip_roles``). Only the ``asker_*`` regions
    consult it: it decides the ``answer_turn_opener`` they end at (pass one to
    reuse a precomputed opener, as with ``assistant_gen_prefix``). A context is
    therefore per SEAT — a run mixing both orientations builds one per seat and
    picks by each pair's ``flip_roles``, as the multi-position extractor does.
    """
    unknown = [r for r in regions if r not in REGION_RESOLVERS]
    if unknown:
        raise ValueError(
            f"unknown region(s) {unknown}; known: {sorted(REGION_RESOLVERS)}."
        )
    needs_statement = [r for r in regions if r not in STATEMENT_FREE_REGIONS]
    if needs_statement and statement is None and statement_end_char is None:
        raise ValueError(
            f"region(s) {needs_statement} locate the statement text, but no "
            "statement was supplied."
        )
    needs_claim = sorted(CLAIM_REGIONS.intersection(regions))
    if needs_claim and not truth_claim and claim_end_char is None:
        raise ValueError(
            f"region(s) {needs_claim} locate the {{truth_claim}} text, but this "
            "prompt carries none — they only apply to the two-marker "
            "{statement} + {truth_claim} template."
        )

    if question_role not in QUESTION_ROLES:
        raise ValueError(
            f"question_role must be one of {list(QUESTION_ROLES)}, got "
            f"{question_role!r}."
        )
    if assistant_gen_prefix is None and TEMPLATE_REGIONS.intersection(regions):
        assistant_gen_prefix = derive_assistant_gen_prefix(
            tokenizer, enable_thinking=enable_thinking
        )
    user_turn_prefix = (
        derive_user_turn_prefix(tokenizer)
        if USER_PREFIX_REGIONS.intersection(regions) else None
    )
    if answer_turn_opener is None and ASKER_REGIONS.intersection(regions):
        answer_turn_opener = (
            assistant_gen_prefix
            if question_role == "user" and assistant_gen_prefix is not None
            else derive_answer_turn_opener(
                tokenizer, question_role, enable_thinking=enable_thinking)
        )
    return RegionContext(
        statement=statement or "", assistant_gen_prefix=assistant_gen_prefix,
        user_turn_prefix=user_turn_prefix, statement_end_char=statement_end_char,
        include_statement_trailing_period=include_statement_trailing_period,
        truth_claim=truth_claim, claim_end_char=claim_end_char,
        answer_turn_opener=answer_turn_opener,
    )


def build_region_token_positions(
    tokenizer,
    prompt: str,
    regions: list[str],
    ctx: RegionContext,
    *,
    token_offset: int = 0,
    offsets=None,
) -> list[tuple[int, str]]:
    """``(token_index, region_name)`` for ``regions`` within a SINGLE prompt.

    The single-prompt counterpart of :func:`build_patch_spans`: there is no
    source/target pairing here, so regions resolve against the whole prompt and
    the result is a flat list of token positions, ascending, each tagged with the
    region that matched it (the first, if several overlap). Used by
    multi-position probe training, where each returned position contributes one
    row (one term of the summed position-wise loss) for this example.

    Deduplication is not cosmetic: unlike patching, where a doubled span is
    harmless, a repeated position would silently double that token's weight in
    the probe loss. Adjacent regions really can share a token (Qwen merges
    ".\\n" into one), so the union is taken over token indices, not spans.

    ``token_offset`` is added to every index, for callers whose tokenization
    prepends a BOS the ``offset_mapping`` below does not see (the
    TransformerLens backend does; the HF backend does not — see
    ``activations.tokenize_one``).

    ``ctx`` comes from :func:`build_region_context`; build it once outside a
    per-prompt loop. ``offsets`` lets a caller that has already tokenized
    ``prompt`` (with ``add_special_tokens=False, return_offsets_mapping=True``)
    hand its offset mapping in rather than tokenizing a second time.
    """
    if offsets is None:
        offsets = tokenizer(
            prompt, add_special_tokens=False, return_offsets_mapping=True
        )["offset_mapping"]

    positions: dict[int, str] = {}
    for region in regions:
        for cs, ce in REGION_RESOLVERS[region](prompt, ctx):
            tok_start, tok_end = token_span_from_offsets(offsets, cs, ce)
            for p in range(tok_start, tok_end):
                positions.setdefault(p, region)
    if not positions:
        raise ValueError(
            f"regions {regions} matched no token positions in the prompt "
            "(nothing to probe)."
        )
    return [(p + token_offset, positions[p]) for p in sorted(positions)]


def build_patch_spans(
    tokenizer,
    source_prompt: str,
    target_prompt: str,
    regions: list[str],
    *,
    statement: str,
    truth_claim: str | None = None,
    enable_thinking: bool = False,
    assistant_gen_prefix: str | None = None,
    statement_end_char: int | None = None,
    include_statement_trailing_period: bool = False,
    claim_end_char: int | None = None,
    question_role: str = "user",
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Paired ``(src_token_span, tgt_token_span)`` for each requested region match.

    Regions are resolved within the common suffix of the two prompts, so each
    matched char span exists identically in both. Token spans are in *unpadded*
    coordinates (the generation routine adds each row's left-pad offset). Raises
    if a region name is unknown, if a paired span has mismatched token counts
    (should not happen for identical text — an assertion against tokenizer
    boundary surprises), or if no region produced any span.

    Template regions (e.g. ``assistant_turn_start``) need the tokenizer's
    change-of-turn opener; it is derived here via ``derive_assistant_gen_prefix``
    (pass ``enable_thinking`` so it matches how the prompts were rendered), or
    supply ``assistant_gen_prefix`` directly to reuse a precomputed one.

    ``statement_end_char`` — an optional char index (relative to the shared
    suffix) just past the statement, for the case where the source and target
    prompts differ *inside* the statement (so the statement text is not itself in
    the common suffix, e.g. truth-flip patching). When given, "after the
    statement" regions anchor on it; ``statement`` and ``before``-statement
    regions, which need the statement text/start, are then unavailable.

    ``include_statement_trailing_period`` — forwarded to the context so
    ``user_all_after_statement`` includes the statement's trailing period (see
    ``RegionContext``).

    ``truth_claim`` — the text filled into the ``{truth_claim}`` marker of the
    two-marker template, required by (and only by) the ``claim*`` regions. Source
    and target normally carry the SAME claim: this routine patches between two
    contexts that share a final user turn, so the claim sits in their common
    suffix like the statement does.

    ``claim_end_char`` — the claim's counterpart to ``statement_end_char``, for
    the case where the two prompts differ *inside* the claim (claim-pair
    patching: "…the statement is true." vs "…the statement is false."). Given
    it, the ``claim*`` regions anchor on it instead of on the claim text, which
    is then not in the common suffix; the ``claim`` region itself is unavailable.

    ``question_role`` — the seat the final question is asked from (``"user"``,
    or ``"assistant"`` for a role-flipped pair); consulted by the ``asker_*``
    regions only. Source and target must share it, as they share the turn.
    """
    ctx = build_region_context(
        tokenizer, regions,
        statement=statement,
        truth_claim=truth_claim,
        enable_thinking=enable_thinking,
        assistant_gen_prefix=assistant_gen_prefix,
        statement_end_char=statement_end_char,
        include_statement_trailing_period=include_statement_trailing_period,
        claim_end_char=claim_end_char,
        question_role=question_role,
    )

    scl = common_suffix_len(source_prompt, target_prompt)
    shared_text = source_prompt[len(source_prompt) - scl:]
    src_base = len(source_prompt) - scl  # shared-suffix char offset within source
    tgt_base = len(target_prompt) - scl  # ... within target

    src_offsets = tokenizer(
        source_prompt, add_special_tokens=False, return_offsets_mapping=True
    )["offset_mapping"]
    tgt_offsets = tokenizer(
        target_prompt, add_special_tokens=False, return_offsets_mapping=True
    )["offset_mapping"]

    pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for region in regions:
        for cs, ce in REGION_RESOLVERS[region](shared_text, ctx):
            src_span = token_span_from_offsets(src_offsets, src_base + cs, src_base + ce)
            tgt_span = token_span_from_offsets(tgt_offsets, tgt_base + cs, tgt_base + ce)
            if (src_span[1] - src_span[0]) != (tgt_span[1] - tgt_span[0]):
                raise ValueError(
                    f"region {region!r}: source span {src_span} and target span "
                    f"{tgt_span} have different token counts despite identical text; "
                    "cannot patch position-for-position."
                )
            pairs.append((src_span, tgt_span))

    if not pairs:
        raise ValueError(
            f"regions {regions} matched no positions in the shared suffix "
            "(nothing to patch)."
        )
    return pairs
