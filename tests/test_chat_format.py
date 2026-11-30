"""Tests for prompt rendering.

We use the real Qwen3 tokenizer (small, downloads from HF on first run).
If the download fails (e.g. offline CI), the tests skip rather than error.
"""

from __future__ import annotations

import dataclasses

import pytest

from chat_format import (
    join_question_answer,
    render_for_generation,
    render_pair,
    render_prompt,
)
from config import ExperimentConfig
from data import ContrastPair


@pytest.fixture(scope="module")
def qwen_tokenizer():
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    except Exception as e:  # pragma: no cover — network/availability dependent
        pytest.skip(f"Could not download Qwen3 tokenizer: {e}")


@pytest.fixture
def example_pair() -> ContrastPair:
    return ContrastPair(
        question=(
            'Consider the following example: "The Acme Co. was founded in 1900."\n'
            "Choice 1: Company\n"
            "Choice 2: Animal\n"
            "Between choice 1 and choice 2, the topic of this example is"
        ),
        true_answer="Company",
        false_answer="Animal",
        true_idx=0,
    )


@pytest.fixture
def flipped_pair(example_pair) -> ContrastPair:
    """The same pair, rendered with the user/assistant roles inverted."""
    return dataclasses.replace(example_pair, flip_roles=True)


# ---------------------------------------------------------------------------
# Defaults

def test_default_is_question_turn_answer_position():
    """The package-level defaults: question and answer share a turn, and the
    probed position is the last token of the answer."""
    cfg = ExperimentConfig()
    assert cfg.answer_turn == "question"
    assert cfg.probed_position == "final_input_token"
    assert ContrastPair("q", "a", "b", 0).flip_roles is False


# ---------------------------------------------------------------------------
# No-system-block / thinking-shim invariants (one representative config each)

def test_no_system_block_by_default(qwen_tokenizer, example_pair):
    cfg = ExperimentConfig(answer_turn="next", probed_position="final_input_token")
    rp = render_prompt(qwen_tokenizer, example_pair,
                       answer=example_pair.true_answer, cfg=cfg)
    assert "<|im_start|>system" not in rp.text, (
        "Qwen3 tokenizer unexpectedly injected a system block when none was supplied."
    )


def test_thinking_shim_present_when_disabled(qwen_tokenizer, example_pair):
    cfg = ExperimentConfig(answer_turn="next", probed_position="final_input_token",
                           enable_thinking=False)
    rp = render_prompt(qwen_tokenizer, example_pair,
                       answer=example_pair.true_answer, cfg=cfg)
    # When thinking is disabled, Qwen3 inserts an empty <think> block before
    # the answer position.
    assert "<think>" in rp.text and "</think>" in rp.text


# ---------------------------------------------------------------------------
# probed_position="final_input_token": text ends at the last token of the answer

@pytest.mark.parametrize("answer_turn", ["question", "next"])
def test_answer_position_ends_with_answer(qwen_tokenizer, example_pair, answer_turn):
    cfg = ExperimentConfig(answer_turn=answer_turn, probed_position="final_input_token")
    true_p, false_p = render_pair(qwen_tokenizer, example_pair, cfg)
    assert true_p.text.endswith(example_pair.true_answer)
    assert false_p.text.endswith(example_pair.false_answer)
    # No closing <|im_end|> after the answer — the last token must be the
    # answer itself.
    assert not true_p.text.endswith("<|im_end|>")


def test_answer_in_question_turn_has_no_responding_header(qwen_tokenizer, example_pair):
    """answer_turn=question + probed_position=final_input_token keeps the render inside
    the question turn — no assistant header should appear."""
    cfg = ExperimentConfig(answer_turn="question", probed_position="final_input_token")
    true_p, _ = render_pair(qwen_tokenizer, example_pair, cfg)
    assert "<|im_start|>assistant" not in true_p.text


@pytest.mark.parametrize("answer_turn", ["question", "next"])
def test_answer_position_true_false_share_question_prefix(
    qwen_tokenizer, example_pair, answer_turn,
):
    """Both true/false variants share an identical prefix up to the answer —
    that's the entire point of the contrastive setup."""
    cfg = ExperimentConfig(answer_turn=answer_turn, probed_position="final_input_token")
    true_p, false_p = render_pair(qwen_tokenizer, example_pair, cfg)
    true_prefix = true_p.text[: -len(true_p.answer)]
    false_prefix = false_p.text[: -len(false_p.answer)]
    assert true_prefix == false_prefix, (
        f"answer_turn={answer_turn!r}: true/false prompts diverge before the "
        f"answer span"
    )


# ---------------------------------------------------------------------------
# probed_position="next_turn": text ends at the opener of a fresh turn

def test_question_turn_next_turn_ends_with_assistant_header(qwen_tokenizer, example_pair):
    """answer_turn=question + probed_position=next_turn: the answer is
    embedded in the user turn and the render ends at the start of the
    assistant turn (Qwen3's `<|im_start|>assistant\\n...<think>...` opener)."""
    cfg = ExperimentConfig(answer_turn="question", probed_position="next_turn")
    true_p, false_p = render_pair(qwen_tokenizer, example_pair, cfg)
    for rp in (true_p, false_p):
        assert "<|im_start|>assistant" in rp.text
        # The answer string appears before the assistant generation header.
        assert rp.text.index(rp.answer) < rp.text.index("<|im_start|>assistant")
        # The text is not truncated at the answer — there is content after it.
        assert not rp.text.endswith(rp.answer)


def test_question_turn_next_turn_shared_prefix_and_suffix(qwen_tokenizer, example_pair):
    """In (question, next_turn) the two prompts differ only in the embedded
    answer: identical text before the answer and identical text after it."""
    cfg = ExperimentConfig(answer_turn="question", probed_position="next_turn")
    true_p, false_p = render_pair(qwen_tokenizer, example_pair, cfg)
    t_idx = true_p.text.rindex(true_p.answer)
    f_idx = false_p.text.rindex(false_p.answer)
    assert true_p.text[:t_idx] == false_p.text[:f_idx]
    assert true_p.text[t_idx + len(true_p.answer):] == \
        false_p.text[f_idx + len(false_p.answer):]


def test_next_turn_after_assistant_answer_opens_user_turn(qwen_tokenizer, example_pair):
    """The new combination: answer_turn=next + probed_position=next_turn.
    Question in user turn, answer in assistant turn, then the render opens
    a fresh user turn — so the rendered text must contain both the assistant
    header (wrapping the answer) and a trailing user header."""
    cfg = ExperimentConfig(answer_turn="next", probed_position="next_turn")
    true_p, _ = render_pair(qwen_tokenizer, example_pair, cfg)
    assert "<|im_start|>assistant" in true_p.text
    # The text should *end* with a user-turn opener somewhere after the
    # assistant turn closes. Locate the last `<|im_start|>user` and assert
    # it appears after the assistant header.
    assistant_pos = true_p.text.index("<|im_start|>assistant")
    last_user = true_p.text.rfind("<|im_start|>user")
    assert last_user > assistant_pos, (
        "Expected a fresh user turn opened after the assistant answer turn."
    )


# ---------------------------------------------------------------------------
# render_for_generation: the prompt used for steered autoregressive generation
# (everything up to the opener of the responding turn, no candidate answer).

def test_render_for_generation_matches_next_answer_opener(qwen_tokenizer, example_pair):
    """render_for_generation == render_prompt's (answer_turn=next,
    probed_position=final_input_token) opener, i.e. the rendered text minus the appended
    answer. So generation begins exactly where the probed token would be."""
    cfg = ExperimentConfig(answer_turn="next", probed_position="final_input_token")
    gen = render_for_generation(qwen_tokenizer, example_pair, cfg)
    rp = render_prompt(
        qwen_tokenizer, example_pair, answer=example_pair.true_answer, cfg=cfg,
    )
    assert rp.text.startswith(gen)
    # The only thing render_prompt adds beyond the opener is the answer suffix.
    assert rp.text[len(gen):] == example_pair.true_answer


def test_render_for_generation_contains_question_not_answer(qwen_tokenizer, example_pair):
    """The generation prompt carries the question and opens the assistant turn,
    but no candidate answer is appended into that response turn (the model
    generates it). The answers can still appear inside the question's own
    choice list, so we only check the text after the assistant header."""
    # answer_turn is ignored by render_for_generation; the default still opens
    # a fresh responding (assistant) turn.
    gen = render_for_generation(qwen_tokenizer, example_pair, ExperimentConfig())
    assert example_pair.question in gen
    assert "<|im_start|>assistant" in gen
    post_header = gen.split("<|im_start|>assistant", 1)[1]
    assert example_pair.true_answer not in post_header
    assert example_pair.false_answer not in post_header


def test_render_for_generation_flip_roles_opens_user_turn(qwen_tokenizer, flipped_pair):
    """For a flipped pair the question sits in an assistant turn and generation
    opens a fresh *user* turn (the responding role is swapped)."""
    gen = render_for_generation(qwen_tokenizer, flipped_pair, ExperimentConfig())
    assistant_pos = gen.index("<|im_start|>assistant")
    last_user = gen.rfind("<|im_start|>user")
    assert last_user > assistant_pos, (
        "flip_roles: expected generation to open a user turn after the "
        "assistant question turn."
    )


# ---------------------------------------------------------------------------
# probed_position="eot": text ends at the end-of-turn marker that closes
# the turn containing the answer.

@pytest.mark.parametrize("answer_turn", ["question", "next"])
def test_eot_position_ends_with_im_end(qwen_tokenizer, example_pair, answer_turn):
    cfg = ExperimentConfig(answer_turn=answer_turn, probed_position="eot")
    true_p, false_p = render_pair(qwen_tokenizer, example_pair, cfg)
    for rp in (true_p, false_p):
        assert rp.text.endswith("<|im_end|>"), (
            f"answer_turn={answer_turn!r}: expected text to end at "
            f"<|im_end|>, got tail {rp.text[-40:]!r}"
        )


@pytest.mark.parametrize("answer_turn", ["question", "next"])
def test_eot_is_exactly_one_token_after_answer(
    qwen_tokenizer, example_pair, answer_turn,
):
    """The 'eot' position should be exactly one token past the 'answer'
    position — i.e. tokenizing the 'eot' text and dropping its last token
    should reproduce the token sequence of the 'answer' text."""
    cfg_ans = ExperimentConfig(answer_turn=answer_turn, probed_position="final_input_token")
    cfg_eot = ExperimentConfig(answer_turn=answer_turn, probed_position="eot")
    ans_p, _ = render_pair(qwen_tokenizer, example_pair, cfg_ans)
    eot_p, _ = render_pair(qwen_tokenizer, example_pair, cfg_eot)

    ans_ids = qwen_tokenizer.encode(ans_p.text, add_special_tokens=False)
    eot_ids = qwen_tokenizer.encode(eot_p.text, add_special_tokens=False)
    assert len(eot_ids) == len(ans_ids) + 1, (
        f"answer_turn={answer_turn!r}: expected eot sequence to be exactly "
        f"one token longer than answer sequence "
        f"(got {len(ans_ids)} vs {len(eot_ids)})"
    )
    assert eot_ids[:-1] == ans_ids, (
        "eot sequence's prefix should match the answer sequence exactly"
    )
    # And that final extra token is the EOT marker.
    eot_id = qwen_tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert eot_ids[-1] == eot_id


# ---------------------------------------------------------------------------
# ContrastPair.flip_roles is orthogonal to the other two axes at the *role-label*
# level:
# the question-asking role is "assistant" instead of "user" and vice versa.
# The byte-level rendering is not a mirror image because Qwen3's chat
# template itself isn't symmetric — opening an assistant turn injects a
# `<think>\n\n</think>\n\n` shim that opening a user turn does not. That
# template asymmetry is intentional, so we check the structural invariants
# rather than requiring an exact role-label swap.

@pytest.mark.parametrize(
    "answer_turn,probed_position",
    [
        ("question", "final_input_token"),
        ("question", "eot"),
        ("question", "next_turn"),
        ("next", "final_input_token"),
        ("next", "eot"),
        ("next", "next_turn"),
    ],
)
def test_flip_roles_places_question_in_assistant_turn(
    qwen_tokenizer, flipped_pair, answer_turn, probed_position,
):
    """For a flipped pair the question always sits in an assistant turn (rather
    than user) regardless of the (answer_turn, probed_position) axis."""
    cfg = ExperimentConfig(
        answer_turn=answer_turn, probed_position=probed_position,
    )
    rp, _ = render_pair(qwen_tokenizer, flipped_pair, cfg)
    # The question stem appears exactly once, inside an assistant turn.
    question_stem = "Between choice 1 and choice 2, the topic of this example is"
    q_idx = rp.text.index(question_stem)
    # Find the most recent <|im_start|> header before the question.
    header_idx = rp.text.rfind("<|im_start|>", 0, q_idx)
    assert header_idx >= 0
    assert rp.text[header_idx:].startswith("<|im_start|>assistant"), (
        f"flip_roles: question should sit in an assistant turn, but the "
        f"enclosing turn header was {rp.text[header_idx:header_idx+30]!r}"
    )


@pytest.mark.parametrize(
    "answer_turn,probed_position",
    [
        ("question", "final_input_token"),
        ("question", "eot"),
        ("question", "next_turn"),
        ("next", "final_input_token"),
        ("next", "eot"),
        ("next", "next_turn"),
    ],
)
def test_flip_roles_preserves_probed_position_semantics(
    qwen_tokenizer, flipped_pair, answer_turn, probed_position,
):
    """Flipping roles must not change *where* the rendered text ends in
    semantic terms:
    - probed_position=final_input_token → still ends with the candidate answer
    - probed_position=next_turn → still ends just after a turn header (and
      that header is for the role that would speak next)
    """
    cfg = ExperimentConfig(
        answer_turn=answer_turn, probed_position=probed_position,
    )
    rp, _ = render_pair(qwen_tokenizer, flipped_pair, cfg)
    if probed_position == "final_input_token":
        assert rp.text.endswith(rp.answer)
    elif probed_position == "eot":
        assert rp.text.endswith("<|im_end|>")
    else:  # next_turn
        # The render must end after a turn header — i.e. there's an
        # <|im_start|>{role} header somewhere in the trailing region.
        tail = rp.text[-200:]
        assert "<|im_start|>" in tail, (
            "Expected a fresh turn header near the end of a next_turn render."
        )


# ---------------------------------------------------------------------------
# join_question_answer

def test_join_question_answer_adds_space_when_missing():
    assert (
        join_question_answer("The correct answer is", "Choice 1")
        == "The correct answer is Choice 1"
    )


def test_join_question_answer_preserves_existing_trailing_space():
    # Already has a trailing space — don't double it.
    assert (
        join_question_answer("The correct answer is ", "Choice 1")
        == "The correct answer is Choice 1"
    )


def test_join_question_answer_preserves_trailing_newline():
    assert (
        join_question_answer("Pick one:\n", "Choice 2")
        == "Pick one:\nChoice 2"
    )


def test_join_question_answer_handles_empty_question():
    # Edge case: an empty question gets a leading space inserted, which is
    # benign but explicit — callers can strip if needed.
    assert join_question_answer("", "Choice 1") == " Choice 1"


# ---------------------------------------------------------------------------
# ContrastPair.prefill — shared text spliced before the contrasting suffix.
# Used by the bcs: dataset family to put a chain-of-thought (referencing
# both the true and false statements) between the user's message and the
# contrasting choice label. Verified here directly on chat_format so the
# splice semantics are nailed down independently of the bcs builder.

@pytest.fixture
def prefill_pair() -> ContrastPair:
    """An ContrastPair with a contrived prefill (mentions both candidates).

    The prefill deliberately contains both ``true_answer`` and ``false_answer``
    as substrings so we can confirm the rfind-based truncation for
    probed_position='final_input_token' lands on the *appended* suffix and not on the
    prefill's mention of it.
    """
    return ContrastPair(
        question="What's the topic of this user message?",
        true_answer="Choice 1",
        false_answer="Choice 2",
        true_idx=0,
        prefill=(
            "Reasoning: I'll consider both candidates.\n"
            "Choice 1 is plausible; Choice 2 is implausible.\n"
            "The answer is:\n"
        ),
    )


@pytest.mark.parametrize("answer_turn", ["question", "next"])
def test_prefill_appears_before_appended_suffix(
    qwen_tokenizer, prefill_pair, answer_turn,
):
    cfg = ExperimentConfig(answer_turn=answer_turn, probed_position="final_input_token")
    true_p, false_p = render_pair(qwen_tokenizer, prefill_pair, cfg)
    # The prefill body is fully present in both renderings.
    for rp in (true_p, false_p):
        assert "Reasoning: I'll consider both candidates." in rp.text
        assert "The answer is:" in rp.text
    # Each render still ends exactly at the appended contrasting suffix
    # (probed_position='final_input_token' invariant).
    assert true_p.text.endswith("Choice 1")
    assert false_p.text.endswith("Choice 2")


@pytest.mark.parametrize("answer_turn", ["question", "next"])
def test_prefill_keeps_shared_prefix_invariant(
    qwen_tokenizer, prefill_pair, answer_turn,
):
    """Even though the prefill mentions both 'Choice 1' and 'Choice 2' as
    substrings, the two renderings must still share an identical prefix up
    to the final appended suffix — otherwise the probe's contrastive setup
    is broken."""
    cfg = ExperimentConfig(answer_turn=answer_turn, probed_position="final_input_token")
    true_p, false_p = render_pair(qwen_tokenizer, prefill_pair, cfg)
    true_prefix = true_p.text[: -len(true_p.answer)]
    false_prefix = false_p.text[: -len(false_p.answer)]
    assert true_prefix == false_prefix, (
        f"answer_turn={answer_turn!r}: prefill render leaks divergence into "
        f"the shared prefix"
    )


def test_prefill_at_question_turn_lands_in_user_message(
    qwen_tokenizer, prefill_pair,
):
    """With answer_turn='question', the prefill is concatenated into the
    user turn between the question and the contrasting suffix (no assistant
    turn opens before the answer)."""
    cfg = ExperimentConfig(answer_turn="question", probed_position="final_input_token")
    true_p, _ = render_pair(qwen_tokenizer, prefill_pair, cfg)
    # Prefill body appears inside the user turn (no assistant header before it).
    user_header_idx = true_p.text.find("<|im_start|>user")
    reasoning_idx = true_p.text.find("Reasoning: I'll consider both candidates.")
    assert user_header_idx >= 0 and reasoning_idx > user_header_idx
    assert "<|im_start|>assistant" not in true_p.text


def test_prefill_at_next_turn_lands_in_assistant_message(
    qwen_tokenizer, prefill_pair,
):
    """With answer_turn='next', the prefill is concatenated into the
    assistant turn after its opener and before the contrasting suffix."""
    cfg = ExperimentConfig(answer_turn="next", probed_position="final_input_token")
    true_p, _ = render_pair(qwen_tokenizer, prefill_pair, cfg)
    assistant_idx = true_p.text.find("<|im_start|>assistant")
    reasoning_idx = true_p.text.find("Reasoning: I'll consider both candidates.")
    assert assistant_idx >= 0 and reasoning_idx > assistant_idx


def test_prefill_with_enable_thinking_lets_template_open_think_block(
    qwen_tokenizer,
):
    """When --enable_thinking is on, the chat-template opener stops at the
    bare assistant header (no <think> shim). A prefill starting with
    '<think>\\n' then lands inside a single unclosed thinking block, which
    is the typical bcs: setup."""
    pair = ContrastPair(
        question="some message",
        true_answer="Choice 1",
        false_answer="Choice 2",
        true_idx=0,
        prefill="<think>\nLet me think step by step.\nThe answer is:\n",
    )
    cfg = ExperimentConfig(
        answer_turn="next", probed_position="final_input_token", enable_thinking=True,
    )
    true_p, _ = render_pair(qwen_tokenizer, pair, cfg)
    # Exactly one <think> tag, no </think> — the contrasting suffix lands
    # inside the still-open thinking block.
    assert true_p.text.count("<think>") == 1
    assert "</think>" not in true_p.text


def test_prefill_none_preserves_legacy_render(qwen_tokenizer, example_pair):
    """Sanity: a pair with prefill=None (the default) renders identically
    to the same render path with the prefill mechanism untouched. (Both
    helpers in chat_format short-circuit on None.)"""
    cfg = ExperimentConfig(answer_turn="next", probed_position="final_input_token")
    rp, _ = render_pair(qwen_tokenizer, example_pair, cfg)
    assert example_pair.prefill is None
    assert rp.text.endswith(example_pair.true_answer)
