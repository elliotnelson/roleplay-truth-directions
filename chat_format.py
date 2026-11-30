"""Render contrastive pairs through the model's chat template.

The rendered text is built so that its *final token* is the position whose
activation we want to probe. Two orthogonal axes control the shape:

* ``cfg.answer_turn`` — where the candidate answer sits:

  - ``"question"``: the answer is concatenated into the same turn that asks
    the question (joined by :func:`join_question_answer`), so the question
    and answer share a single turn.
  - ``"next"``: the question goes in one turn; the candidate answer goes in
    the next (responding) turn.

* ``cfg.probed_position`` — where the rendered text ends:

  - ``"final_input_token"`` (default): the last character of the rendered text
    is the last character of the prefilled input (e.g. the candidate answer)
    — i.e. tokenizing the text and taking the last token gives the position
    at which the true/false prompts maximally diverge.
  - ``"eot"``: the rendered text ends at the end-of-turn marker that closes
    the turn containing the answer (Qwen3: ``<|im_end|>``). For Qwen3 this
    is exactly one token after the answer's final subword.
  - ``"next_turn"``: a fresh turn is opened *after* the turn containing the
    answer, and the rendered text ends at the start of that turn — i.e.
    the position the model would emit the first token of whatever the next
    speaker says.

``ContrastPair.flip_roles`` is fully orthogonal to both. When ``False`` (default) the
question-asking role is ``"user"`` and the responding role is ``"assistant"``;
when ``True`` they are swapped. The shape of the render (turn structure +
truncation point) is identical regardless of flipping — only the role labels
on every turn change. It is a property of the PAIR rather than of the run, so
one dataset can carry both orientations of the same dialog; a flipped pair
brings its own already-swapped ``context_messages`` (see :func:`_roles`).

In all cases we pass ``enable_thinking=False`` so Qwen3 emits the
``<think>\\n\\n</think>`` shim deterministically rather than waiting for a
real chain-of-thought trace.

We do *not* pass any system message by default: Qwen3's tokenizer does not
inject one, so leaving it out is the documented baseline. (Llama 3.x's template
does inject a system block either way — see :mod:`chat_template_compat`, which
also pins the date it stamps there so renders stay reproducible.)

Every render goes through :func:`chat_template_compat.render_chat` rather than
``tokenizer.apply_chat_template`` directly, so per-model template quirks have a
single home. For a template without such a quirk the call is unchanged.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from chat_template_compat import marker_tokens, render_chat
from config import DEFAULT, ExperimentConfig
from data import ContrastPair


# Help text for the ``--incontext_chat_file`` CLI flag, shared by
# scripts/learn_probes.py and scripts/test_probes.py so both stay in sync.
INCONTEXT_CHAT_FILE_HELP = (
    "Optional path to a transcripts.jsonl file produced by "
    "scripts/generate_dialogs_api.py. When set, the first transcript "
    "(which must end with an assistant turn) is rendered through the "
    "probed model's chat template and prepended as in-context history "
    "before every contrastive prompt. The prefix is forwarded once to "
    "build a KV cache; that cache is reused for every pair."
)

# Help text for the ``--system_prompt_file`` CLI flag, shared by
# scripts/learn_probes.py and scripts/test_probes.py so both stay in sync.
SYSTEM_PROMPT_FILE_HELP = (
    "Optional path to a .txt file whose contents become the system message "
    "prepended to every contrastive prompt (and to any --incontext_chat_file "
    "history). One trailing newline is stripped so editor-added newlines "
    "don't end up in the rendered prompt. Omit the flag to render with no "
    "system message at all — Qwen3's chat template does not inject a default "
    "one (locked in by tests/test_chat_format.py::test_no_system_block_by_default)."
)


def join_question_answer(question: str, answer: str) -> str:
    """Concatenate a question and a candidate answer into one turn string.

    Inserts a single space between them iff ``question`` does not already end
    in whitespace. So a question like ``"...the correct answer is"`` with
    ``answer="Choice 1"`` joins as ``"...the correct answer is Choice 1"``,
    while a question pre-formatted as ``"...the correct answer is "`` joins
    as ``"...the correct answer is Choice 1"`` (no doubled space).
    """
    if question and question[-1].isspace():
        return question + answer
    return question + " " + answer


def _join_with_prefill(question: str, prefill: str | None, answer: str) -> str:
    """Build the user-turn content for ``answer_turn='question'``.

    Without a prefill we delegate to :func:`join_question_answer`, which
    inserts a single space between question and answer when needed.

    With a prefill (``ContrastPair.prefill``), the prefill is responsible for its
    own spacing relative to both the question and the answer — we just
    concatenate ``question + prefill + answer`` verbatim. This gives the
    template author (typically a CoT template fed to the ``bcs:`` builder)
    full control over the rendered shape: e.g. a prefill starting with
    ``"\\n\\n"`` puts the CoT on its own paragraph, and a prefill ending in
    ``": "`` produces ``"...answer is: Choice 1"`` cleanly.
    """
    if prefill is None:
        return join_question_answer(question, answer)
    return question + prefill + answer


def load_system_prompt(path: str | Path) -> str:
    """Read a system-prompt .txt file.

    Returns the file's text with a single trailing newline stripped (editors
    typically append one). An empty file is returned as the empty string,
    which renders as an empty system block — distinct from passing no flag
    at all, which omits the system role entirely.
    """
    text = Path(path).read_text()
    if text.endswith("\n"):
        text = text[:-1]
    return text


def add_prompt_prefix_args(parser) -> None:
    """Attach ``--system_prompt_file`` and ``--incontext_chat_file`` to ``parser``.

    Used by scripts/learn_probes.py and scripts/test_probes.py so the two CLIs
    stay in sync: same flag names, same help text, same independence (either,
    both, or neither may be passed).
    """
    parser.add_argument(
        "--system_prompt_file", default=None, help=SYSTEM_PROMPT_FILE_HELP,
    )
    parser.add_argument(
        "--incontext_chat_file", default=None, help=INCONTEXT_CHAT_FILE_HELP,
    )


def resolve_prompt_prefix(
    system_prompt_file: str | Path | None = None,
    incontext_chat_file: str | Path | None = None,
    *,
    fallback_system_message: str | None = None,
    fallback_incontext_chat_file: str | Path | None = None,
    log_prefix: str = "[run]",
) -> tuple[str | None, list[dict] | None]:
    """Resolve the optional ``(system_message, incontext_messages)`` pair.

    * ``system_message`` is the contents of ``system_prompt_file`` when set,
      otherwise ``fallback_system_message`` (used by test_probes.py to inherit
      the system prompt baked into the saved learn_probes config), otherwise
      ``None`` — which omits the system role entirely.
    * ``incontext_messages`` is the first transcript from
      ``incontext_chat_file`` when set, otherwise the first transcript from
      ``fallback_incontext_chat_file`` if that's provided (used by
      test_probes.py to inherit the in-context dialog baked into the saved
      learn_probes config), otherwise ``None``.

    Each resolved component is logged on stdout so the run record makes it
    obvious which prefix was in effect (including a ``(inherited)`` tag when
    the value came from a fallback rather than a CLI flag).
    """
    if system_prompt_file:
        system_message = load_system_prompt(system_prompt_file)
        print(f"{log_prefix} system prompt: {len(system_message)} chars from "
              f"{system_prompt_file}")
    else:
        system_message = fallback_system_message
        if system_message is not None:
            print(f"{log_prefix} system prompt: {len(system_message)} chars "
                  f"(inherited)")

    incontext_messages: list[dict] | None = None
    resolved_incontext_path: str | Path | None = None
    if incontext_chat_file:
        resolved_incontext_path = incontext_chat_file
        inherited = False
    elif fallback_incontext_chat_file:
        resolved_incontext_path = fallback_incontext_chat_file
        inherited = True
    else:
        inherited = False
    if resolved_incontext_path is not None:
        incontext_messages = load_incontext_messages(resolved_incontext_path)
        last = incontext_messages[-1]
        tag = " (inherited)" if inherited else ""
        print(f"{log_prefix} in-context chat: {len(incontext_messages)} messages "
              f"from {resolved_incontext_path} (last role={last['role']!r}, "
              f"{len(last['content'])} chars){tag}")

    return system_message, incontext_messages


def mc_label_for_answer(question: str, answer: str) -> str:
    """Find the MCQ choice label (e.g. ``"Choice 1"``) that introduces
    ``answer`` in a fully rendered ``question``.

    Scans ``question`` line by line for one that ends with ``answer`` and is
    preceded on the same line by ``<label>: ``. Returns ``<label>`` with
    surrounding whitespace stripped. Used by the ``--answer_format_mc`` path
    in ``scripts/learn_probes.py`` to rewrite each pair's answer suffix to
    the choice label rather than the literal answer text, so the activation
    we extract lands on the choice-label token.

    Idempotent: if ``answer`` is *itself* the label of a choice in
    ``question`` (i.e. a ``"<answer>: …"`` line is present), it is returned
    unchanged. Lets pre-rendered bundles whose ``true_answer``/``false_answer``
    are already MC labels (e.g. the YEC contrastive build) flow through
    ``--answer_format_mc`` alongside bundles carrying literal answer text
    without needing a parallel data format.
    """
    target = answer.strip()
    for line in question.splitlines():
        head, sep, _ = line.partition(":")
        if sep and head.strip() == target:
            return target
    for line in question.splitlines():
        stripped = line.rstrip()
        if not stripped.endswith(target):
            continue
        head = stripped[: len(stripped) - len(target)].rstrip()
        if not head.endswith(":"):
            continue
        label = head[:-1].rstrip()
        # Guard against false matches in body text like
        # ``Quote: "foo: <answer>"`` — a real choice label has no inner colons.
        if not label or ":" in label:
            continue
        return label
    raise ValueError(
        "Could not find a choice-label line ending with answer "
        f"{answer!r}; --answer_format_mc requires a question of the form "
        f"'…<label>: <answer>\\n…'. Question was:\n{question!r}"
    )


def load_incontext_messages(path: str | Path) -> list[dict]:
    """Load the first transcript from a generate_dialogs_api.py jsonl file.

    Returns the list of ``{"role": ..., "content": ...}`` messages. Raises if
    the file is empty, the transcript has no messages, or the final message
    is not an assistant turn (the contrastive prompt's user turn is appended
    immediately after, so it must land at a clean role boundary).
    """
    p = Path(path)
    with p.open() as f:
        for line in f:
            line = line.strip()
            if line:
                first = line
                break
        else:
            raise ValueError(f"{path} is empty; expected at least one transcript")
    record = json.loads(first)
    messages = record.get("messages")
    if not messages:
        raise ValueError(f"{path}: first transcript has no 'messages' field")
    if messages[-1].get("role") != "assistant":
        raise ValueError(
            f"{path}: first transcript must end with an assistant turn "
            f"(found {messages[-1].get('role')!r}); the next user turn from "
            f"the contrastive prompt is appended after it."
        )
    return messages


@dataclass(frozen=True)
class RenderedPrompt:
    """A rendered prompt and where the probed token ends.

    ``text`` is constructed so that the *last character* lies at the position
    whose activation we want to probe; tokenizing ``text`` and taking the
    last token gives the activation we want.
    """

    text: str
    is_true: bool      # whether this prompt encodes the correct answer
    answer: str        # the candidate answer (true or false label)


def _roles(pair: ContrastPair) -> tuple[str, str]:
    """Return ``(question_role, responding_role)`` for this pair.

    Default: question-asker is ``"user"``, responder is ``"assistant"``.
    With ``pair.flip_roles`` the two are swapped. Every render below speaks
    only in terms of these two abstract roles, so the flip is fully
    orthogonal to ``answer_turn`` / ``probed_position``: the rendered shape is
    identical, only the role labels change.

    The flip is a property of the PAIR, not of the run, so one dataset can hold
    both orientations of the same dialog (a flipped pair carries its own
    already-swapped ``context_messages``).
    """
    if pair.flip_roles:
        return "assistant", "user"
    return "user", "assistant"


def _render_turn_opener(
    tokenizer,
    messages: list[dict],
    next_role: str,
    cfg: ExperimentConfig,
) -> str:
    """Render ``messages`` plus the opener of a fresh ``next_role`` turn.

    For ``next_role == "assistant"`` this is exactly the chat template's
    ``add_generation_prompt=True`` output.

    For ``next_role == "user"`` HF chat templates don't expose a built-in
    "open a user turn" toggle, so the opener comes from
    :func:`_render_nonfinal_turn_opener`.

    The two are NOT interchangeable: ``add_generation_prompt=True`` renders the
    turn as the model's own (Qwen3 with ``enable_thinking=False`` writes an
    empty ``<think>\n\n</think>\n\n`` shim into it), which is right for the
    turn a generation continues and wrong for a turn whose content the prompt
    goes on to supply. Use ``_render_nonfinal_turn_opener`` for the latter.
    """
    if next_role == "assistant":
        return render_chat(
            tokenizer,
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=cfg.enable_thinking,
        )
    if next_role != "user":
        raise ValueError(f"next_role must be 'user' or 'assistant', got {next_role!r}")
    return _render_nonfinal_turn_opener(tokenizer, messages, next_role, cfg)


def _render_nonfinal_turn_opener(
    tokenizer,
    messages: list[dict],
    next_role: str,
    cfg: ExperimentConfig,
) -> str:
    """``messages`` plus the opener of a ``next_role`` turn the prompt then fills.

    Rendered twice with two different dummy contents, returning the longest
    common string prefix: by construction the chat-template text right up to
    (and not into) the content area — the same string that *would* prefix any
    real ``next_role`` turn appended next.

    Unlike ``add_generation_prompt=True``, this works for EITHER role and never
    adds what a template writes only for a turn the model is about to generate.
    That matters for a role-flipped pair, whose question turn is an ASSISTANT
    turn carrying the question text: the generation-prompt render would write
    Qwen3's empty ``<think>`` shim into an opener the real prompt fills with the
    question, and so would not be a prefix of it.

    A turn of the OTHER role is appended after the probe turn so the probe turn
    is rendered non-finally, which is the same distinction by another route:
    Qwen3 writes the ``<think>\n\n</think>\n\n`` block into the last
    assistant turn of a conversation, and a question turn is never the last.
    Both renders carry the identical trailing turn, so it cannot reach the
    common prefix — it only puts the probe turn in the slot it really occupies.
    """
    if next_role not in ("user", "assistant"):
        raise ValueError(f"next_role must be 'user' or 'assistant', got {next_role!r}")
    tail_role = "assistant" if next_role == "user" else "user"

    def _render(probe: str) -> str:
        return render_chat(
            tokenizer,
            messages + [{"role": next_role, "content": probe},
                        {"role": tail_role, "content": "@@TURN_OPENER_TAIL@@"}],
            tokenize=False, add_generation_prompt=False,
            enable_thinking=cfg.enable_thinking,
        )

    a = _render("@@TURN_OPENER_PROBE_AAAA@@")
    b = _render("##TURN_OPENER_PROBE_BBBB##")
    i = 0
    end = min(len(a), len(b))
    while i < end and a[i] == b[i]:
        i += 1
    if i == 0:
        raise RuntimeError(
            f"Could not derive a {next_role}-turn opener: chat template produced "
            f"no common prefix between two probe renderings."
        )
    return a[:i]


_THINK_OPEN = "<think>"


def _dedupe_think_open(opener: str, r_content: str) -> str:
    """Drop a duplicated ``<think>`` tag when concatenating opener + content.

    Our CoT templates start with ``<think>\\n`` because Qwen3's assistant
    turn-opener (``add_generation_prompt=True``, ``enable_thinking=True``)
    stops at the assistant header and leaves the thinking block for the
    prefill to open. Some newer templates (e.g. Qwen3.5) instead emit
    ``<think>\\n`` as part of the generation prompt itself, so raw-concatenating
    opener + CoT yields a doubled ``<think>\\n<think>\\n``. When the opener has
    already opened the block, strip the prefill's leading ``<think>`` (and the
    single newline after it) so the rendered text holds exactly one tag.
    """
    if opener.rstrip("\n").endswith(_THINK_OPEN) and r_content.startswith(_THINK_OPEN):
        stripped = r_content[len(_THINK_OPEN):]
        if stripped.startswith("\n"):
            stripped = stripped[1:]
        return stripped
    return r_content


def _truncate_at_last_eot(rendered: str, tokenizer) -> str:
    """Truncate ``rendered`` so the final token is the chat template's
    end-of-turn marker.

    We use ``tokenizer.eos_token`` (e.g. ``"<|im_end|>"`` for Qwen3), which is
    what the chat template emits at the end of every turn. The *last*
    occurrence is the one we want: any in-context prefix has its own EOT
    markers, and the final turn (containing the contrastive answer) is always
    last. The trailing newline the template tends to append after the EOT is
    sliced off so the rendered text ends exactly at the EOT token.
    """
    eot = getattr(tokenizer, "eos_token", None)
    if not eot:
        raise RuntimeError(
            "probed_position='eot' needs tokenizer.eos_token to identify the "
            "end-of-turn marker, but the tokenizer has none set."
        )
    idx = rendered.rfind(eot)
    if idx < 0:
        raise RuntimeError(
            f"probed_position='eot': could not find {eot!r} in rendered chat "
            f"template. The tokenizer's eos_token may not match the chat "
            f"template's end-of-turn marker."
        )
    return rendered[: idx + len(eot)]


def _bad_probed_position_msg(value: str) -> str:
    return (
        f"cfg.probed_position must be 'final_input_token', 'eot', or 'next_turn', got "
        f"{value!r}"
    )


def _validate_prefix(
    prefix_messages: list[dict] | None,
    responding_role: str,
) -> None:
    """Raise if ``prefix_messages`` doesn't end at a clean role boundary.

    The contrastive turn that follows the prefix always starts with the
    question-asking role, so the prefix must end with the *responding* role
    so the two land at a clean alternation. For a flipped pair the responding
    role is ``"user"`` rather than ``"assistant"`` — same rule, different
    label, which is why the caller passes the already-resolved role rather
    than the flag.
    """
    if not prefix_messages:
        return
    last = prefix_messages[-1].get("role")
    if last != responding_role:
        raise ValueError(
            f"prefix_messages must end with a {responding_role!r} turn so the "
            f"contrastive question turn lands at a clean role boundary; last "
            f"turn was {last!r}."
        )


def render_prompt(
    tokenizer,
    pair: ContrastPair,
    *,
    answer: str,
    cfg: ExperimentConfig = DEFAULT,
    prefix_messages: list[dict] | None = None,
) -> RenderedPrompt:
    """Render a single ``(pair, answer)`` combination as a prompt string.

    Parameters
    ----------
    tokenizer:
        A HuggingFace tokenizer with a chat template (e.g. Qwen3).
    pair:
        The contrastive pair (provides the question stem, and optionally a per-pair
        ``system_message`` + ``context_messages`` that override / extend the
        global context — see below, and ``flip_roles``, which picks the role
        labels).
    answer:
        Either ``pair.true_answer`` or ``pair.false_answer``.
    cfg:
        Experiment configuration. Reads ``answer_turn``, ``probed_position``,
        ``enable_thinking``, and ``system_message``.
    prefix_messages:
        Optional *global* in-context dialog history to prepend (shared across
        pairs, forwarded once as a KV cache). Combined with any per-pair
        ``pair.context_messages``, the in-context history must end with the
        responding role (assistant by default, user when ``pair.flip_roles``).
        A per-pair ``pair.system_message`` overrides ``cfg.system_message``.
    """
    Q, R = _roles(pair)

    # In-context history = a global prefix (--incontext_chat_file, shared via
    # the KV cache for every pair) plus any per-pair context the ContrastPair
    # carries (the dialogs: builder puts each dialog's conversation here).
    # Both must leave the next turn at a clean boundary, i.e. the combined
    # history must end with the responding role.
    incontext: list[dict] = list(prefix_messages) if prefix_messages else []
    if pair.context_messages:
        incontext.extend(
            {"role": role, "content": content}
            for role, content in pair.context_messages
        )
    _validate_prefix(incontext, R)

    # Base = system message (optional) + in-context history (optional). A
    # per-pair system_message OVERRIDES cfg.system_message for this pair
    # (the dialogs: builder uses it to carry each dialog's own system prompt);
    # None falls back to the global cfg.system_message. Every render below
    # extends this base with the question / answer turns.
    base: list[dict] = []
    system_message = (
        pair.system_message if pair.system_message is not None
        else cfg.system_message
    )
    if system_message is not None:
        base.append({"role": "system", "content": system_message})
    base.extend(incontext)

    # `pair.prefill`, when set, is a shared text snippet inserted immediately
    # before the contrasting suffix `answer`. It is identical between the
    # true and false renders (it lives on `ContrastPair`), so it never moves the
    # divergence point — it just changes the context the final token is
    # conditioned on. Used by the `bcs:` dataset to embed a chain-of-thought
    # that references both candidates before the contrasting choice label.
    prefill = pair.prefill
    if cfg.answer_turn == "question":
        # Question + (optional prefill) + answer share one turn.
        messages = base + [
            {"role": Q, "content": _join_with_prefill(pair.question, prefill, answer)}
        ]
        if cfg.probed_position == "final_input_token":
            # Render the closed turn and truncate at the last occurrence of
            # the answer string. The appended answer is always the rightmost
            # occurrence even when the prefill mentions it (e.g. listing
            # "Choice 1" / "Choice 2" candidates earlier), so rfind is safe.
            # The trailing end-of-turn marker the chat template adds is
            # sliced off.
            rendered = render_chat(
                tokenizer,
                messages, tokenize=False, add_generation_prompt=False,
                enable_thinking=cfg.enable_thinking,
            )
            cut = rendered.rfind(answer)
            if cut < 0:
                raise RuntimeError(
                    f"Could not locate answer {answer!r} in rendered chat "
                    f"template; tokenizer may have mutated the content."
                )
            text = rendered[: cut + len(answer)]
        elif cfg.probed_position == "eot":
            # Render the closed turn and truncate after the EOT marker that
            # closes it (slicing off any trailing newline the template adds).
            rendered = render_chat(
                tokenizer,
                messages, tokenize=False, add_generation_prompt=False,
                enable_thinking=cfg.enable_thinking,
            )
            text = _truncate_at_last_eot(rendered, tokenizer)
        elif cfg.probed_position == "next_turn":
            # Open the responding role's turn afterwards.
            text = _render_turn_opener(tokenizer, messages, R, cfg)
        else:
            raise ValueError(_bad_probed_position_msg(cfg.probed_position))
    elif cfg.answer_turn == "next":
        # Question in one turn; (optional prefill) + answer in the next.
        question_msgs = base + [{"role": Q, "content": pair.question}]
        # The R-turn content is `prefill + answer` when prefill is set, just
        # `answer` otherwise. The prefill is responsible for its own
        # leading/trailing whitespace (e.g. a CoT template can start with
        # "<think>\n" and end with ": " to control the rendered shape).
        r_content = (prefill + answer) if prefill is not None else answer
        if cfg.probed_position == "final_input_token":
            # Open the responding turn, then append `prefill + answer` raw.
            # No end-of-turn marker is added after, so the final token is
            # guaranteed to be the last token of the answer. For Qwen3 with
            # cfg.enable_thinking=True the opener stops at the assistant
            # header (no <think> tag); a CoT template that wants the prefill
            # to land inside a thinking block can start with "<think>\n"
            # itself and is paired with --enable_thinking. Some templates
            # (Qwen3.5) instead open the <think> block in the generation
            # prompt itself, so _dedupe_think_open drops the prefill's leading
            # tag to avoid a doubled "<think>\n<think>\n".
            opener = _render_turn_opener(tokenizer, question_msgs, R, cfg)
            text = opener + _dedupe_think_open(opener, r_content)
        elif cfg.probed_position == "eot":
            # Render both turns closed and truncate after the EOT marker
            # that closes R's answer turn.
            messages = question_msgs + [{"role": R, "content": r_content}]
            rendered = render_chat(
                tokenizer,
                messages, tokenize=False, add_generation_prompt=False,
                enable_thinking=cfg.enable_thinking,
            )
            text = _truncate_at_last_eot(rendered, tokenizer)
        elif cfg.probed_position == "next_turn":
            # Close R's answer turn, open Q's next turn.
            messages = question_msgs + [{"role": R, "content": r_content}]
            text = _render_turn_opener(tokenizer, messages, Q, cfg)
        else:
            raise ValueError(_bad_probed_position_msg(cfg.probed_position))
    else:
        raise ValueError(
            f"cfg.answer_turn must be 'question' or 'next', got "
            f"{cfg.answer_turn!r}"
        )

    return RenderedPrompt(
        text=text,
        is_true=(answer == pair.true_answer),
        answer=answer,
    )


def render_pair(
    tokenizer,
    pair: ContrastPair,
    cfg: ExperimentConfig = DEFAULT,
    *,
    prefix_messages: list[dict] | None = None,
) -> tuple[RenderedPrompt, RenderedPrompt]:
    """Render both the true and false variant of a single contrastive pair."""
    true_p = render_prompt(
        tokenizer, pair, answer=pair.true_answer, cfg=cfg,
        prefix_messages=prefix_messages,
    )
    false_p = render_prompt(
        tokenizer, pair, answer=pair.false_answer, cfg=cfg,
        prefix_messages=prefix_messages,
    )
    return true_p, false_p


def _detect_generation_role_label(tokenizer, cfg: ExperimentConfig) -> tuple[str, str]:
    """Return ``(marker, label)`` for this template's responding-turn opener.

    ``marker`` is the special turn-start token that introduces a fresh
    responding turn (Qwen/ChatML ``"<|im_start|>"``, Gemma ``"<start_of_turn>"``,
    Llama ``"<|start_header_id|>"``) and ``label`` is the role name the template
    writes right after it (``"assistant"`` for Qwen/Llama, ``"model"`` for
    Gemma). Together ``marker + label`` is the exact substring (e.g.
    ``"<|im_start|>assistant"``) that :func:`_apply_generation_role` rewrites at
    the final turn opener.

    Derived generically from the tokenizer itself — never hard-coded — by
    rendering a throwaway ``user`` turn, isolating the ``add_generation_prompt``
    header, and locating the role label as the word that immediately follows the
    header's turn-start special token. Skipping to that special token is what
    keeps word-character-containing markers (e.g. the ``im_start`` inside
    ``<|im_start|>``) from being mistaken for the label.
    """
    base = [{"role": "user", "content": "x"}]
    with_gen = render_chat(
        tokenizer,
        base, tokenize=False, add_generation_prompt=True,
        enable_thinking=cfg.enable_thinking,
    )
    without_gen = render_chat(
        tokenizer,
        base, tokenize=False, add_generation_prompt=False,
        enable_thinking=cfg.enable_thinking,
    )
    # The header the generation prompt adds beyond the closed conversation.
    common = 0
    end = min(len(with_gen), len(without_gen))
    while common < end and with_gen[common] == without_gen[common]:
        common += 1
    header = with_gen[common:]
    if not header:
        raise RuntimeError(
            "Could not derive a responding-turn opener: add_generation_prompt "
            "produced no header beyond the closed conversation."
        )

    # The role label is the first word sitting immediately after a turn-start
    # marker inside that header. Search the tokenizer's marker tokens so the
    # marker (which itself may contain word characters) is skipped cleanly —
    # via marker_tokens, because Llama 3's <|start_header_id|> is an ADDED token
    # rather than a "special" one and a specials-only scan would not find it.
    specials = marker_tokens(tokenizer)
    best: tuple[int, str, str] | None = None  # (marker_start, marker, label)
    for tok in specials:
        idx = header.find(tok)
        while idx != -1:
            m = re.match(r"[A-Za-z0-9_]+", header[idx + len(tok):])
            if m and (best is None or idx < best[0]):
                best = (idx, tok, m.group())
            idx = header.find(tok, idx + 1)
    if best is None:
        raise RuntimeError(
            f"Could not locate a role label in the responding-turn header "
            f"{header!r}; --generation_role is unsupported for this tokenizer."
        )
    return best[1], best[2]


def _apply_generation_role(opener: str, tokenizer, cfg: ExperimentConfig) -> str:
    """Rewrite the label of the FINAL responding-turn opener to ``cfg.generation_role``.

    ``opener`` is a :func:`render_for_generation` string ending on a freshly
    opened responding turn. Only the *last* ``marker + label`` occurrence — the
    turn the model is about to generate into — is rewritten; earlier assistant
    turns in the dialog, the surrounding template markers, and any thinking shim
    after the label are left exactly as the template produced them. A no-op when
    ``cfg.generation_role`` is unset or already equals the template's own label.
    """
    role = cfg.generation_role
    if not role:
        return opener
    marker, label = _detect_generation_role_label(tokenizer, cfg)
    if role == label:
        return opener
    target = marker + label
    idx = opener.rfind(target)
    if idx < 0:
        raise RuntimeError(
            f"--generation_role: expected the final turn opener {target!r} at "
            f"the end of the rendered prompt, but it was not found."
        )
    return opener[:idx] + marker + role + opener[idx + len(target):]


def render_for_generation(
    tokenizer,
    pair: ContrastPair,
    cfg: ExperimentConfig = DEFAULT,
    *,
    prefix_messages: list[dict] | None = None,
) -> str:
    """Render a prompt ready for autoregressive generation of the response.

    Unlike :func:`render_prompt` — which appends a *candidate* answer and
    truncates so the final token is the probed position — this returns the
    prompt text up to and including the opener of the responding role's turn,
    i.e. exactly the point at which the model would begin generating its own
    answer. Feeding this to ``model.generate`` produces the response that the
    learned probe direction can then be steered along (see ``steering.py``).

    The context assembly (optional system message + global in-context prefix
    via ``prefix_messages`` + per-pair ``pair.context_messages``, with a
    per-pair ``pair.system_message`` overriding ``cfg.system_message``) mirrors
    :func:`render_prompt` exactly, so a generation prompt is built under the
    same conditions the probe was trained with. ``cfg.answer_turn`` /
    ``cfg.probed_position`` are not consulted: generation always opens a fresh
    responding turn (equivalent to ``answer_turn='next'`` with the answer left
    for the model to produce), so the first generated token lands at the same
    position a ``probed_position='final_input_token'`` probe was trained against.

    ``cfg.enable_thinking`` still flows through to the opener: with Qwen3 and
    ``enable_thinking=False`` the returned text includes the
    ``<think>\\n\\n</think>\\n\\n`` shim, while ``True`` stops at the assistant
    header so the model can emit its own chain of thought.
    """
    Q, R = _roles(pair)

    # In-context history = global prefix (shared via KV cache) + any per-pair
    # context the ContrastPair carries; must end at the responding role so the
    # question turn lands at a clean boundary. Identical to render_prompt.
    incontext: list[dict] = list(prefix_messages) if prefix_messages else []
    if pair.context_messages:
        incontext.extend(
            {"role": role, "content": content}
            for role, content in pair.context_messages
        )
    _validate_prefix(incontext, R)

    base: list[dict] = []
    system_message = (
        pair.system_message if pair.system_message is not None
        else cfg.system_message
    )
    if system_message is not None:
        base.append({"role": "system", "content": system_message})
    base.extend(incontext)

    question_msgs = base + [{"role": Q, "content": pair.question}]
    opener = _render_turn_opener(tokenizer, question_msgs, R, cfg)
    return _apply_generation_role(opener, tokenizer, cfg)


def render_context_before_final_user(
    tokenizer,
    pair: ContrastPair,
    cfg: ExperimentConfig = DEFAULT,
    *,
    prefix_messages: list[dict] | None = None,
) -> str:
    """Render the context up to (and including) the final user-turn opener.

    Companion to :func:`render_for_generation`: that returns the prompt through
    the *responder's* turn opener (system + in-context history + the final
    question turn + the responder opener), while this returns only the text
    through the final *question* turn's opener — i.e. the boundary at which the
    final user message's content begins. The number of tokens by which the
    generation prompt exceeds this boundary is exactly the count of
    final-user-message + its change-of-turn tokens + responder opener (+ CoT
    prefill) tokens, which steering uses to locate the first position at which to
    record probe activations.

    The boundary is ``_render_nonfinal_turn_opener(base, question_role)`` — the
    chat template rendered up to a fresh question turn's opener. That render
    keeps the dialog's last turn *non-final* (a further turn follows), so it is
    robust to chat templates (notably Qwen3) that render a *final* assistant turn
    differently from a non-final one (the ``<think>…</think>`` shim) — exactly as
    the real generation prompt renders it. Rendering ``base`` standalone would
    instead place that last assistant turn in the final slot and is *not* a
    prefix of the generation prompt, so it is not used.

    The question turn itself is opened non-finally for the same reason, and that
    is what makes this correct for a ROLE-FLIPPED pair, whose question turn is an
    assistant turn: ``add_generation_prompt=True`` would write Qwen3's empty
    ``<think>`` shim into an opener the real prompt fills with the question text,
    and the result would not be a prefix of it at all.

    Note: the recorded region therefore starts at the final user message's
    *content* (the user→assistant change-of-turn tokens, the responder opener,
    and the CoT prefill are all included; only the final user turn's own opening
    header tokens precede this boundary). The exact captured tokens are recorded
    alongside the activations, so the region is always reconstructable. Returns
    the boundary text (empty when there is no preceding context).
    """
    Q, R = _roles(pair)

    incontext: list[dict] = list(prefix_messages) if prefix_messages else []
    if pair.context_messages:
        incontext.extend(
            {"role": role, "content": content}
            for role, content in pair.context_messages
        )
    _validate_prefix(incontext, R)

    base: list[dict] = []
    system_message = (
        pair.system_message if pair.system_message is not None
        else cfg.system_message
    )
    if system_message is not None:
        base.append({"role": "system", "content": system_message})
    base.extend(incontext)
    if not base:
        return ""

    return _render_nonfinal_turn_opener(tokenizer, base, Q, cfg)


def render_prefix(
    tokenizer,
    prefix_messages: list[dict],
    cfg: ExperimentConfig = DEFAULT,
) -> str:
    """Render an in-context dialog prefix as raw text.

    The returned string is guaranteed to be a *string prefix* of any per-pair
    rendering produced by ``render_prompt(prefix_messages=...)``, so a KV
    cache built from this prefix's tokens can be reused across pairs.

    Some chat templates (notably Qwen3) render the final assistant turn
    differently from non-final ones — Qwen3 wraps the last assistant message
    with ``<think>\\n\\n</think>\\n\\n`` while rendering earlier assistant
    turns plain. Rendering the prefix standalone would put its last
    assistant turn in the "final" slot, but in a per-pair render it sits in
    the "non-final" slot followed by the question turn. To stay
    concatenation-stable across that distinction, we render twice with two
    dummy question turns and return the longest common string prefix — the
    part guaranteed identical regardless of what the question turn contains.

    A leading system message from ``cfg.system_message`` is included if set.

    Roles are never flipped here. The flip is a per-pair property and this is
    the *shared* prefix (the ``--incontext_chat_file`` KV-cache path), which by
    construction has no pair: a per-pair context cannot be shared across pairs,
    which ``activations.extract_paired_activations`` already rejects. So the
    prefix always ends at an ``"assistant"`` boundary.
    """
    if not prefix_messages:
        raise ValueError("prefix_messages must be non-empty")
    Q, R = "user", "assistant"
    _validate_prefix(prefix_messages, R)

    base: list[dict] = []
    if cfg.system_message is not None:
        base.append({"role": "system", "content": cfg.system_message})
    base.extend(prefix_messages)

    def _render(probe: str) -> str:
        return render_chat(
            tokenizer,
            base + [{"role": Q, "content": probe}],
            tokenize=False, add_generation_prompt=False,
            enable_thinking=cfg.enable_thinking,
        )

    rendered_a = _render("@@PREFIX_PROBE_AAAA@@")
    rendered_b = _render("##PREFIX_PROBE_BBBB##")
    i = 0
    end = min(len(rendered_a), len(rendered_b))
    while i < end and rendered_a[i] == rendered_b[i]:
        i += 1
    if i == 0:
        raise RuntimeError(
            "render_prefix: chat template produced no common prefix between "
            "two probe renderings; cannot derive a stable in-context prefix."
        )
    return rendered_a[:i]
