"""Unit tests for the shared-prefix batch planner.

:mod:`prefix_batching` decides which prompts are forwarded together and how
much of their front can be served from a KV cache. It is a pure function of
token IDs, batch size and probed positions — no model, no GPU — so everything
that can go wrong with the *plan* is testable here, and the forward path is
left with one number to trust.

Two invariants matter more than any individual case and are asserted
everywhere: every prompt is forwarded exactly once, and a chunk's claimed
prefix is one that every member of that chunk really has.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from activations import _strip_shared_prefix  # noqa: E402
from prefix_batching import (  # noqa: E402
    common_prefix_len,
    plan_chunks,
    plan_summary,
)


def _tokens(*seqs) -> list[torch.Tensor]:
    return [torch.tensor(list(s), dtype=torch.long) for s in seqs]


def _prompt(prefix_id: int, tail_id: int, *, prefix_len: int = 100,
            tail_len: int = 20) -> list[int]:
    """A prompt made of a shared 'dialog' followed by a distinguishing tail."""
    return [1000 + prefix_id * 7 + (i % 5) for i in range(prefix_len)] + \
           [9000 + tail_id + i for i in range(tail_len)]


def _check_invariants(chunks, token_lists, batch_size):
    """Every prompt forwarded once, in a chunk whose prefix it actually has."""
    seen = [i for c in chunks for i in c.indices]
    assert sorted(seen) == list(range(len(token_lists))), "rows lost or duplicated"
    for chunk in chunks:
        assert 1 <= len(chunk.indices) <= batch_size
        if chunk.prefix_len == 0:
            continue
        head = token_lists[chunk.indices[0]][:chunk.prefix_len]
        for i in chunk.indices:
            assert torch.equal(token_lists[i][:chunk.prefix_len], head), (
                f"row {i} does not carry its chunk's {chunk.prefix_len}-token prefix"
            )
            assert len(token_lists[i]) > chunk.prefix_len, "no suffix left to forward"


# ---------------------------------------------------------------------------
# common_prefix_len

def test_common_prefix_len_counts_leading_agreement():
    a, b = _tokens([1, 2, 3, 4], [1, 2, 9, 4])
    assert common_prefix_len(a, b) == 2


def test_common_prefix_len_zero_when_first_token_differs():
    a, b = _tokens([1, 2, 3], [4, 2, 3])
    assert common_prefix_len(a, b) == 0


def test_common_prefix_len_stops_at_the_shorter_sequence():
    a, b = _tokens([1, 2, 3], [1, 2, 3, 4, 5])
    assert common_prefix_len(a, b) == 3


# ---------------------------------------------------------------------------
# plan_chunks — the disabled path is the old behaviour, exactly

def test_disabled_reproduces_contiguous_batching_in_order():
    toks = _tokens(*[_prompt(0, t) for t in range(7)])
    chunks = plan_chunks(toks, batch_size=3, enabled=False)
    assert [c.indices for c in chunks] == [(0, 1, 2), (3, 4, 5), (6,)]
    assert all(c.prefix_len == 0 and c.group_id == -1 for c in chunks)


def test_disabled_ignores_a_prefix_it_would_otherwise_share():
    # Same prompts as test_groups_prompts_that_share_a_prefix below.
    toks = _tokens(*[_prompt(0, t) for t in range(4)])
    assert all(c.prefix_len == 0 for c in plan_chunks(toks, batch_size=2, enabled=False))


def test_empty_input_plans_nothing():
    assert plan_chunks([], batch_size=4) == []


# ---------------------------------------------------------------------------
# plan_chunks — grouping

def test_groups_prompts_that_share_a_prefix():
    toks = _tokens(*[_prompt(0, t) for t in range(4)])
    chunks = plan_chunks(toks, batch_size=4)
    _check_invariants(chunks, toks, 4)
    assert len(chunks) == 1
    assert chunks[0].prefix_len == 100
    assert chunks[0].group_id == 0


def test_prompts_with_no_shared_prefix_are_not_grouped():
    toks = _tokens(*[_prompt(p, 0) for p in range(4)])
    chunks = plan_chunks(toks, batch_size=2)
    _check_invariants(chunks, toks, 2)
    assert all(c.prefix_len == 0 and c.group_id == -1 for c in chunks)


def test_separate_prefixes_become_separate_groups():
    # Two dialogs, three prompts each; batch_size splits neither.
    toks = _tokens(*[_prompt(p, t) for p in (0, 1) for t in range(3)])
    chunks = plan_chunks(toks, batch_size=3)
    _check_invariants(chunks, toks, 3)
    assert len(chunks) == 2
    assert {c.group_id for c in chunks} == {0, 1}
    assert all(c.prefix_len == 100 for c in chunks)


def test_a_group_larger_than_batch_size_splits_into_chunks_of_one_group():
    toks = _tokens(*[_prompt(0, t) for t in range(10)])
    chunks = plan_chunks(toks, batch_size=4)
    _check_invariants(chunks, toks, 4)
    assert [len(c.indices) for c in chunks] == [4, 4, 2]
    # One group: the caller builds its KV cache once and reuses it for all three.
    assert {c.group_id for c in chunks} == {0}


def test_chunks_of_a_group_are_adjacent_in_the_plan():
    # Interleaved input; the plan must still emit each group contiguously, or a
    # caller holding one group's cache at a time would rebuild it repeatedly.
    toks = _tokens(*[_prompt(p, t) for t in range(4) for p in (0, 1, 2)])
    chunks = plan_chunks(toks, batch_size=2)
    _check_invariants(chunks, toks, 2)
    shared = [c.group_id for c in chunks if c.group_id >= 0]
    assert shared == sorted(shared)
    for gid in set(shared):
        runs = [i for i, g in enumerate(shared) if g == gid]
        assert runs == list(range(runs[0], runs[-1] + 1))


def test_a_lone_prompt_shares_nothing():
    toks = _tokens(_prompt(0, 0), _prompt(1, 0), _prompt(1, 1))
    chunks = plan_chunks(toks, batch_size=4)
    _check_invariants(chunks, toks, 4)
    lone = [c for c in chunks if 0 in c.indices][0]
    assert lone.prefix_len == 0


def test_prefix_below_the_threshold_is_not_worth_caching():
    toks = _tokens([1, 2, 3, 4, 5, 6], [1, 2, 3, 9, 9, 9])
    assert all(c.prefix_len == 0 for c in plan_chunks(toks, batch_size=2))
    # ... but is used once the threshold comes down to it.
    chunks = plan_chunks(toks, batch_size=2, min_prefix_tokens=3)
    assert chunks[0].prefix_len == 3


def test_identical_prompts_keep_a_token_to_forward():
    # Nothing distinguishes these, so the LCP is the whole prompt; the plan must
    # still leave a suffix, or there would be no position to read.
    toks = _tokens(_prompt(0, 0), _prompt(0, 0))
    chunks = plan_chunks(toks, batch_size=2)
    _check_invariants(chunks, toks, 2)
    assert chunks[0].prefix_len == len(toks[0]) - 1


def test_min_suffix_tokens_reserves_room_for_the_predict_logits_readout():
    toks = _tokens(_prompt(0, 0), _prompt(0, 0))
    chunks = plan_chunks(toks, batch_size=2, min_suffix_tokens=2)
    assert chunks[0].prefix_len == len(toks[0]) - 2


def test_batch_size_must_be_positive():
    with pytest.raises(ValueError, match="batch_size"):
        plan_chunks(_tokens([1, 2, 3]), batch_size=0)


# ---------------------------------------------------------------------------
# plan_chunks — probed positions bound the prefix

def test_prefix_stops_before_the_earliest_probed_position():
    toks = _tokens(*[_prompt(0, t) for t in range(3)])
    # One prompt is probed at token 80, inside the 100-token shared prefix.
    positions = [[119], [80, 119], [119]]
    chunks = plan_chunks(toks, batch_size=3, positions=positions)
    _check_invariants(chunks, toks, 3)
    assert chunks[0].prefix_len == 80


def test_an_early_probed_position_disables_sharing_entirely():
    toks = _tokens(*[_prompt(0, t) for t in range(3)])
    positions = [[119], [10], [119]]   # 10 < min_prefix_tokens
    chunks = plan_chunks(toks, batch_size=3, positions=positions)
    _check_invariants(chunks, toks, 3)
    assert all(c.prefix_len == 0 for c in chunks)


def test_final_token_probing_never_binds_the_clamp():
    toks = _tokens(*[_prompt(0, t) for t in range(3)])
    positions = [[len(t) - 1] for t in toks]
    chunks = plan_chunks(toks, batch_size=3, positions=positions)
    assert chunks[0].prefix_len == 100


def test_positions_must_match_the_prompts():
    with pytest.raises(ValueError, match="one index list per prompt"):
        plan_chunks(_tokens([1, 2], [1, 3]), batch_size=2, positions=[[1]])


# ---------------------------------------------------------------------------
# plan_summary

def test_plan_summary_reports_the_saving():
    toks = _tokens(*[_prompt(0, t) for t in range(8)])
    line = plan_summary(plan_chunks(toks, batch_size=4), toks)
    assert "shared-prefix group" in line
    assert "x fewer token-forwards" in line


def test_plan_summary_says_so_when_nothing_is_shared():
    toks = _tokens(*[_prompt(p, 0) for p in range(3)])
    line = plan_summary(plan_chunks(toks, batch_size=2), toks)
    assert "no shared prefixes" in line


# ---------------------------------------------------------------------------
# _strip_shared_prefix — the forward path's own re-check of the plan

def test_strip_returns_suffixes_and_rebased_positions():
    toks = _tokens([1, 2, 3, 4, 5], [1, 2, 3, 9, 9])
    suffixes, positions = _strip_shared_prefix(
        toks, [[3, 4], [4]], 3, min_suffix_tokens=1)
    assert [s.tolist() for s in suffixes] == [[4, 5], [9, 9]]
    assert positions == [[0, 1], [1]]


def test_strip_passes_positions_through_as_none():
    toks = _tokens([1, 2, 3, 4], [1, 2, 9, 9])
    suffixes, positions = _strip_shared_prefix(toks, None, 2, min_suffix_tokens=1)
    assert positions is None
    assert [s.tolist() for s in suffixes] == [[3, 4], [9, 9]]


def test_strip_rejects_a_row_that_does_not_share_the_prefix():
    toks = _tokens([1, 2, 3, 4], [1, 7, 3, 4])
    with pytest.raises(ValueError, match="does not share"):
        _strip_shared_prefix(toks, None, 3, min_suffix_tokens=1)


def test_strip_rejects_a_position_inside_the_prefix():
    toks = _tokens([1, 2, 3, 4], [1, 2, 3, 9])
    with pytest.raises(ValueError, match="inside its"):
        _strip_shared_prefix(toks, [[1], [3]], 3, min_suffix_tokens=1)


def test_strip_rejects_a_row_with_no_suffix_left():
    toks = _tokens([1, 2, 3], [1, 2, 3, 4])
    with pytest.raises(ValueError, match="below the"):
        _strip_shared_prefix(toks, None, 3, min_suffix_tokens=1)


# ---------------------------------------------------------------------------
# kv_cache_compat — the two DynamicCache layouts this repo has to read
#
# transformers moved the per-layer tensors from key_cache/value_cache lists (v4,
# which requirements.txt still allows) onto layers[i].keys/.values (current).
# Only whichever layout the installed version uses gets exercised by the
# real-model tests, so both are pinned here with stand-ins.

class _LayersCache:
    """The current layout: cache.layers[i].keys / .values."""

    class _Layer:
        def __init__(self, keys, values):
            self.keys, self.values = keys, values

    def __init__(self, per_layer):
        self.layers = [self._Layer(k, v) for k, v in per_layer]


class _KeyValueListCache:
    """The transformers v4 layout: parallel key_cache / value_cache lists."""

    def __init__(self, per_layer):
        self.key_cache = [k for k, _ in per_layer]
        self.value_cache = [v for _, v in per_layer]


def _fake_cache(cls, n_layers=2, seq=3, heads=2, dim=4):
    return cls([
        (torch.randn(1, heads, seq, dim), torch.randn(1, heads, seq, dim))
        for _ in range(n_layers)
    ])


@pytest.mark.parametrize("cls", [_LayersCache, _KeyValueListCache])
def test_cache_length_and_bytes_read_either_layout(cls):
    from kv_cache_compat import cache_bytes, cache_length
    cache = _fake_cache(cls, n_layers=2, seq=3, heads=2, dim=4)
    assert cache_length(cache) == 3
    # 2 layers x (keys + values) x 1*2*3*4 floats
    assert cache_bytes(cache) == 2 * 2 * 24 * torch.tensor([]).element_size()


@pytest.mark.parametrize("cls", [_LayersCache, _KeyValueListCache])
def test_expand_cache_broadcasts_without_touching_the_source(cls):
    from kv_cache_compat import _get_layer, expand_cache
    cache = _fake_cache(cls)
    original = _get_layer(cache, 0)[0].clone()
    expanded = expand_cache(cache, 4)
    keys, values = _get_layer(expanded, 0)
    assert keys.shape[0] == 4 and values.shape[0] == 4
    assert keys.is_contiguous()
    # Every slot holds the same prefix, and the batch-1 source is unchanged so
    # the group's next chunk can expand it again.
    for slot in range(4):
        assert torch.equal(keys[slot], original[0])
    assert torch.equal(_get_layer(cache, 0)[0], original)


@pytest.mark.parametrize("cls", [_LayersCache, _KeyValueListCache])
def test_expand_cache_rejects_a_source_that_is_not_batch_one(cls):
    from kv_cache_compat import expand_cache
    cache = _fake_cache(cls)
    with pytest.raises(ValueError, match="batch-1 prefix cache"):
        expand_cache(expand_cache(cache, 2), 4)


def test_an_unknown_cache_layout_fails_with_a_way_out():
    from kv_cache_compat import expand_cache
    with pytest.raises(TypeError, match="no_shared_prefix_batching"):
        expand_cache(object(), 2)


# ---------------------------------------------------------------------------
# Nested prefixes: system prompt inside dialog inside prompt
#
# The shape every real run has, and the one a fixed cut-off floor gets wrong.

def _nested(system: int, dialog: int, tail: int, *,
            system_len=200, dialog_len=700, tail_len=100) -> list[int]:
    """A prompt = shared system prompt + shared dialog + a distinguishing tail."""
    return ([100 + system * 3 + (i % 3) for i in range(system_len)]
            + [5000 + dialog * 7 + (i % 5) for i in range(dialog_len)]
            + [90000 + tail * 11 + i for i in range(tail_len)])


def test_dialogs_sharing_a_system_prompt_are_not_merged_into_one_group():
    """The regression: consecutive dialogs of one cluster share their system
    prompt, so a floor-based cut never separates them and the group's prefix
    collapses to the system prompt alone."""
    toks = _tokens(*[_nested(0, d, t) for d in range(3) for t in range(10)])
    chunks = plan_chunks(toks, batch_size=5)
    _check_invariants(chunks, toks, 5)
    groups = {c.group_id for c in chunks if c.prefix_len > 0}
    assert len(groups) == 3, "expected one group per dialog, not one per system prompt"
    # system (200) + dialog (700), not the 200 the system prompt alone would give.
    assert all(c.prefix_len == 900 for c in chunks if c.prefix_len > 0)


def test_the_coarse_group_wins_when_the_fine_ones_would_not_pay():
    """Same nesting, but one prompt per dialog: per-dialog groups would have
    nothing to amortize over, so the shared system prompt is the better cut."""
    toks = _tokens(*[_nested(0, d, 0) for d in range(8)])
    chunks = plan_chunks(toks, batch_size=8)
    _check_invariants(chunks, toks, 8)
    assert len({c.group_id for c in chunks if c.prefix_len > 0}) == 1
    assert all(c.prefix_len == 200 for c in chunks if c.prefix_len > 0)


def test_three_levels_of_nesting_pick_the_level_that_saves_most():
    # A preamble above the system prompt, shared by two clusters.
    def prompt(cluster, dialog, tail):
        return ([7] * 50 + _nested(cluster, dialog, tail))
    toks = _tokens(*[prompt(c, d, t)
                     for c in range(2) for d in range(2) for t in range(6)])
    chunks = plan_chunks(toks, batch_size=6)
    _check_invariants(chunks, toks, 6)
    assert len({c.group_id for c in chunks if c.prefix_len > 0}) == 4
    assert all(c.prefix_len == 950 for c in chunks if c.prefix_len > 0)


def test_grouping_survives_a_long_chain_of_nested_prefixes():
    """Each prompt shares one more token with the next than with the last —
    the pathological shape for a recursive split."""
    toks = _tokens(*[[1] * k + [900 + k] for k in range(1, 400)])
    chunks = plan_chunks(toks, batch_size=8)
    _check_invariants(chunks, toks, 8)
