"""Group prompts that share a token prefix, so one forward can serve many.

Every prompt this pipeline extracts from is ``system prompt + dialog + final
user turn + assistant prefill``, and the first two are shared by every
statement and every truth-claim variant built on the same dialog: a ~1100-token
prefix under a ~300-token suffix, forwarded again for each of the ~136 prompts
that carry it. Those 1100 tokens produce the identical residual stream every
time — attention is causal, so a position's activations depend only on the
tokens at or before it — which makes all but the first of those forwards pure
waste.

This module plans that waste away. It answers one question, with no model and
no GPU: *given these tokenized prompts, which ones should be forwarded together,
and how much of their front can be lifted into a shared KV cache?*

**The grouping key is the tokens, not the structure.** Nothing here knows what
a dialog is, or that a system prompt precedes it, or that the statement comes
last. Two prompts are grouped when their token IDs agree on a long enough
prefix, whatever produced that agreement. So a change to how contexts are built
— a new pre-dialog preamble, a second dialog, a reordered final turn, a
different chat template — needs no change here: whatever prefix survives the
change is the prefix that gets shared, and if none does, every group collapses
to size one and the caller forwards exactly what it forwards today.

Comparing token IDs rather than prompt text is what makes this exact. A shared
text prefix does not imply a shared token prefix (the tokenizer can merge
across the boundary where two prompts diverge), but a shared token prefix is
a shared token prefix: if two rows agree on their first P token IDs, the model
computes bit-identical activations over those P positions, whatever follows.

The output is a list of :class:`PrefixChunk` — one batched forward each, in the
order the caller should run them. ``prefix_len == 0`` means "forward these rows
whole", which is the pre-existing behaviour, so a caller that always sees zero
behaves exactly as it did before this module existed. ``enabled=False``
guarantees that: it returns the original contiguous batches, in the original
order.

The plan is a pure function of the token lists, the batch size and the probed
positions — no torch device work, no model — which is why it is testable
without a GPU (see tests/test_prefix_batching.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch

# A run of prompts must agree on at least this many tokens before it is worth
# lifting their common prefix into a KV cache. Below it, the cache build (one
# forward of the prefix) and the per-chunk cache expansion cost more than the
# handful of duplicated token-forwards they save. Deliberately conservative:
# the prefixes this exists for are ~1000 tokens.
DEFAULT_MIN_PREFIX_TOKENS = 64

# How many leading tokens of each prompt go into the sort key. The sort only
# has to bring prompts that share a long prefix next to each other; the prefix
# LENGTHS below are measured on the full token sequences, so a key that stops
# early can cost a slightly shorter shared prefix but can never produce a wrong
# one. Bounding it bounds the planner's transient memory at n × this × 4 bytes
# (~320 MB for 40k prompts), which matters because prompts here are long and
# numerous.
SORT_KEY_TOKENS = 2048


@dataclass(frozen=True)
class PrefixChunk:
    """One batched forward: which rows, and how much of their front is shared.

    ``indices`` are positions in the caller's prompt list (not necessarily
    contiguous or ascending — the plan reorders rows to put prefix-sharing ones
    together, and the caller scatters results back by index).

    ``prefix_len`` is the number of leading tokens every row in ``indices``
    shares, and which the caller may serve from a KV cache built once. ``0``
    means no sharing: forward these rows whole.

    ``group_id`` labels chunks that share the same prefix *and* the same
    prefix tokens, and is stable across the plan: chunks of one group are
    adjacent, so a caller can build that group's KV cache when ``group_id``
    changes and reuse it for every chunk until it changes again. It is ``-1``
    for unshared chunks.
    """

    indices: tuple[int, ...]
    prefix_len: int
    group_id: int


def common_prefix_len(a: torch.Tensor, b: torch.Tensor) -> int:
    """Number of leading token IDs ``a`` and ``b`` agree on.

    Both are 1-D int tensors. Returns 0 when they differ at the first token and
    ``min(len(a), len(b))`` when one is a prefix of the other.
    """
    m = min(int(a.shape[0]), int(b.shape[0]))
    if m == 0:
        return 0
    eq = a[:m] == b[:m]
    mismatches = (~eq).nonzero()
    if mismatches.numel() == 0:
        return m
    return int(mismatches[0, 0])


def _as_token_tensors(token_lists: Sequence) -> list[torch.Tensor]:
    """Normalize the caller's prompts to 1-D CPU long tensors (no copy if already)."""
    out: list[torch.Tensor] = []
    for t in token_lists:
        tt = torch.as_tensor(t, dtype=torch.long).reshape(-1)
        out.append(tt.cpu() if tt.is_cuda else tt)
    return out


def _sort_key(tokens: torch.Tensor) -> bytes:
    """Lexicographic sort key for a token sequence.

    Big-endian int32 bytes: comparing the byte strings compares the token IDs
    numerically, position by position, which is what puts prefix-sharing
    prompts next to each other. (Token IDs are non-negative, so the sign bit
    never inverts the order.)
    """
    head = tokens[:SORT_KEY_TOKENS].to(torch.int32).contiguous()
    return head.numpy().astype(">i4").tobytes()


def _contiguous_chunks(n: int, batch_size: int) -> list[PrefixChunk]:
    """The pre-existing batching: rows in their original order, nothing shared."""
    return [
        PrefixChunk(tuple(range(lo, min(lo + batch_size, n))), 0, -1)
        for lo in range(0, n, batch_size)
    ]


def plan_chunks(
    token_lists: Sequence,
    *,
    batch_size: int,
    positions: Optional[Sequence[Sequence[int]]] = None,
    enabled: bool = True,
    min_prefix_tokens: int = DEFAULT_MIN_PREFIX_TOKENS,
    min_suffix_tokens: int = 1,
) -> list[PrefixChunk]:
    """Plan the batched forwards for ``token_lists``.

    ``batch_size`` caps how many rows go in one forward, exactly as before.

    ``positions``, when given, is each prompt's probed token positions in
    *absolute* (whole-prompt) coordinates — the multi-position readout's
    per-example index lists. A shared prefix is served from a KV cache, and no
    activation can be read back out of a cache, so a group's prefix is clamped
    to sit strictly before its earliest probed position. Probe every prompt at
    its final token (the default readout) and the clamp never binds; probe a
    region inside the dialog and it shortens the shared prefix — or removes it
    — rather than silently reading the wrong thing.

    ``min_suffix_tokens`` is how many tokens must remain after the prefix. 1 is
    enough to read a final-token activation; the predict-final-token logits
    need 2 (they are read one position before the last).

    ``enabled=False`` returns the original contiguous batches with no sharing,
    which is the exact behaviour that predates this module.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >=1, got {batch_size}")
    tokens = _as_token_tensors(token_lists)
    n = len(tokens)
    if n == 0:
        return []
    if positions is not None and len(positions) != n:
        raise ValueError(
            f"positions has {len(positions)} entries for {n} prompts; it must "
            "carry one index list per prompt, in the same order."
        )
    if not enabled or n == 1:
        return _contiguous_chunks(n, batch_size)

    # 1) Sort so that prompts sharing a long prefix become neighbours. Keys are
    #    dropped as soon as the order is known — they are the planner's only
    #    non-trivial allocation.
    keys = [_sort_key(t) for t in tokens]
    order = sorted(range(n), key=lambda i: (keys[i], i))
    del keys

    # 2) The common prefix of every adjacent pair in that order. Everything
    #    below reads this array rather than the tokens: the prefix common to a
    #    whole RANGE of the sorted order is the minimum of its adjacent LCPs.
    lcp = [0] + [
        common_prefix_len(tokens[order[k - 1]], tokens[order[k]])
        for k in range(1, n)
    ]

    # 3) Choose the groups, then chunk each one. Everything that can disqualify
    #    a shared prefix is settled by then, so the forward path downstream sees
    #    one number.
    chunks: list[PrefixChunk] = []
    group_id = 0
    for members, prefix_len in _choose_groups(
            order, lcp, tokens, positions,
            min_prefix_tokens=min_prefix_tokens,
            min_suffix_tokens=min_suffix_tokens):
        gid = group_id if prefix_len > 0 else -1
        if prefix_len > 0:
            group_id += 1
        for lo in range(0, len(members), batch_size):
            chunks.append(
                PrefixChunk(tuple(members[lo:lo + batch_size]), prefix_len, gid)
            )
    return chunks


def _choose_groups(
    order: list[int],
    lcp: list[int],
    tokens: list[torch.Tensor],
    positions: Optional[Sequence[Sequence[int]]],
    *,
    min_prefix_tokens: int,
    min_suffix_tokens: int,
) -> list[tuple[list[int], int]]:
    """Split the sorted order into groups, coarse or fine, whichever saves more.

    The prompts here nest: everything in a belief cluster shares a system prompt
    (a few hundred tokens), and within that, everything built on one dialog
    shares system + dialog (a thousand or more). Both are real shared prefixes,
    and they compete — a group can have the short one across many prompts, or
    the long one across the prompts of a single dialog, but not both, because a
    group's prefix is the minimum over its members.

    Taking the coarse one is a trap, and the obvious rule — start a new group
    wherever the adjacent prefix falls below some floor — walks straight into
    it: consecutive dialogs of one cluster still share their system prompt,
    which clears any sensible floor, so they never get cut apart and the whole
    cluster collapses into one group holding only the system prompt. On a real
    run that was 36 groups of ~214 shared tokens where there should have been
    ~250 of ~900.

    So the choice is made by what it SAVES rather than by a threshold. A group
    of m prompts sharing p tokens forwards those p once instead of m times, so
    it saves ``(m - 1) * p`` token-forwards. This walks the sorted order's
    nesting structure bottom-up — an interval's narrowest points are where it
    splits into the next level down — and at every level keeps the coarse group
    only when it beats the sum of what its children would save. Nesting deeper
    than two levels (a shared preamble above the system prompt, say) needs no
    special case: it is the same comparison one level up.

    Returns ``(members, prefix_len)`` per group, in sorted order, covering every
    prompt exactly once.
    """
    n = len(order)
    if n == 0:
        return []

    def usable(lo: int, hi: int) -> int:
        """The prefix a group over ``order[lo:hi]`` could really serve."""
        return _usable_prefix_len(
            [order[i] for i in range(lo, hi)],
            min(lcp[lo + 1:hi]) if hi - lo > 1 else 0,
            tokens, positions,
            min_prefix_tokens=min_prefix_tokens,
            min_suffix_tokens=min_suffix_tokens,
        )

    def children_of(lo: int, hi: int) -> list[tuple[int, int]]:
        """Split at the interval's narrowest adjacent prefix(es)."""
        floor_ = min(lcp[lo + 1:hi])
        cuts = [k for k in range(lo + 1, hi) if lcp[k] == floor_]
        return list(zip([lo] + cuts, cuts + [hi]))

    # Post-order over the nesting, on an explicit stack: the intervals can chain
    # thousands deep on adversarial input, which recursion would not survive.
    best: dict[tuple[int, int], tuple[int, list]] = {}
    stack = [(0, n, False)]
    while stack:
        lo, hi, expanded = stack.pop()
        if hi - lo == 1:
            best[(lo, hi)] = (0, [([order[lo]], 0)])
            continue
        if not expanded:
            stack.append((lo, hi, True))
            stack.extend((a, b, False) for a, b in children_of(lo, hi))
            continue
        kids = children_of(lo, hi)
        split_saving = sum(best[k][0] for k in kids)
        prefix_len = usable(lo, hi)
        keep_saving = (hi - lo - 1) * prefix_len
        if keep_saving >= split_saving:
            best[(lo, hi)] = (
                keep_saving, [([order[i] for i in range(lo, hi)], prefix_len)])
        else:
            best[(lo, hi)] = (
                split_saving, [g for k in kids for g in best[k][1]])
        for k in kids:
            del best[k]
    return best[(0, n)][1]


def _usable_prefix_len(
    members: list[int],
    prefix_len: int,
    tokens: list[torch.Tensor],
    positions: Optional[Sequence[Sequence[int]]],
    *,
    min_prefix_tokens: int,
    min_suffix_tokens: int,
) -> int:
    """Shrink a run's common prefix to the part that can really be cached.

    Three things can shorten it, and all three degrade gracefully to 0 (= no
    sharing, forward the rows whole):

    * a run of one has nothing to share it with;
    * every row needs ``min_suffix_tokens`` real tokens left after the prefix,
      so the prefix can never reach the shortest member's end;
    * a probed position inside the prefix would have to be read out of the KV
      cache, which is not possible, so the prefix stops before the earliest
      probed position in the run.

    Whatever survives is then re-checked against ``min_prefix_tokens``: a
    prefix clamped down to a handful of tokens is not worth a cache.
    """
    if len(members) < 2 or prefix_len <= 0:
        return 0
    shortest = min(int(tokens[i].shape[0]) for i in members)
    prefix_len = min(prefix_len, shortest - min_suffix_tokens)
    if positions is not None:
        earliest = min(
            (min(positions[i]) for i in members if len(positions[i]) > 0),
            default=None,
        )
        if earliest is not None:
            prefix_len = min(prefix_len, int(earliest))
    return prefix_len if prefix_len >= min_prefix_tokens else 0


def plan_summary(chunks: Sequence[PrefixChunk], token_lists: Sequence) -> str:
    """One line describing what the plan saves, for the run log.

    Reports token-forwards planned against token-forwards without sharing —
    the ratio the speedup is actually made of — counting each group's prefix
    once (it is forwarded once, at batch 1, and reused by every chunk of the
    group) and each row's suffix as the padded width of its chunk, which is
    what the GPU really sees.
    """
    tokens = _as_token_tensors(token_lists)
    lengths = [int(t.shape[0]) for t in tokens]
    baseline = 0
    planned = 0
    shared_rows = 0
    prefix_by_group: dict[int, int] = {}
    for chunk in chunks:
        widest = max(lengths[i] for i in chunk.indices)
        baseline += widest * len(chunk.indices)
        suffix_width = max(lengths[i] - chunk.prefix_len for i in chunk.indices)
        planned += suffix_width * len(chunk.indices)
        if chunk.prefix_len > 0:
            shared_rows += len(chunk.indices)
            prefix_by_group[chunk.group_id] = chunk.prefix_len
    planned += sum(prefix_by_group.values())
    if not prefix_by_group:
        return (f"[prefix] no shared prefixes found over {len(lengths)} prompt(s); "
                f"forwarding them whole")
    mean_prefix = sum(prefix_by_group.values()) / len(prefix_by_group)
    mean_len = sum(lengths) / len(lengths)
    speedup = baseline / planned if planned else 1.0
    return (
        f"[prefix] {shared_rows}/{len(lengths)} prompt(s) in {len(prefix_by_group)} "
        f"shared-prefix group(s); mean prefix {mean_prefix:.0f} of {mean_len:.0f} "
        f"tokens -> {speedup:.1f}x fewer token-forwards"
    )


def batch_prefix_len(
    token_lists: Sequence,
    *,
    floor: Optional[int] = None,
    min_prefix_tokens: int = DEFAULT_MIN_PREFIX_TOKENS,
    min_suffix_tokens: int = 1,
) -> int:
    """The prefix every row of ONE already-formed batch shares and can cache.

    :func:`plan_chunks` answers "which rows should be forwarded together, and how
    much of their front is shared"; this answers only the second half, for a
    batch somebody else has already chosen — the generation path, where the rows
    of a batch are fixed by the caller (a patched source list and its paired
    target list) rather than by a plan.

    ``floor`` is the first position that must stay OUT of the prefix: a patched
    or measured token, whose activation the forward has to compute and the hook
    has to reach. Everything a KV cache holds is keys and values, so a position
    inside the prefix has no hidden state to write onto or read from, and the
    prefix stops before the earliest such position (``None`` = no constraint).
    This is the same clamp :func:`plan_chunks` applies through ``positions``.

    ``min_suffix_tokens`` is how many real tokens must remain after the prefix;
    1 is enough to read the final position's logits, which is what a prefill
    needs to emit its first token.

    Returns 0 — meaning "forward the rows whole", the behaviour that predates
    any sharing — for fewer than two rows, for rows that diverge at the first
    token, or whenever the clamps leave less than ``min_prefix_tokens``.
    """
    tokens = _as_token_tensors(token_lists)
    if len(tokens) < 2:
        return 0
    # Position-wise equality is transitive, so the prefix common to the whole
    # batch is the minimum over CONSECUTIVE pairs — no need to compare all pairs.
    prefix_len = int(tokens[0].shape[0])
    for a, b in zip(tokens, tokens[1:]):
        prefix_len = min(prefix_len, common_prefix_len(a, b))
        if prefix_len == 0:
            return 0
    prefix_len = min(
        prefix_len,
        min(int(t.shape[0]) for t in tokens) - min_suffix_tokens,
    )
    if floor is not None:
        prefix_len = min(prefix_len, int(floor))
    return prefix_len if prefix_len >= min_prefix_tokens else 0


def plan_batches(
    token_lists: Sequence,
    *,
    batch_size: int,
    enabled: bool = True,
    min_prefix_tokens: int = DEFAULT_MIN_PREFIX_TOKENS,
) -> list[tuple[int, ...]]:
    """Group rows into batches that share a prefix — indices only, no lengths.

    For a caller that batches its own forwards and works out the cacheable
    prefix itself (with :func:`batch_prefix_len`, once the batch's patched and
    measured positions are known), but still needs the ROWS of a batch chosen so
    that there is a long shared prefix to find. Without that, a batch of
    consecutive items spans several dialogs and the only prefix they share is
    the belief cluster's system prompt — the coarse-group trap
    :func:`_choose_groups` exists to avoid.

    ``token_lists`` is one key per row. It need not be a prompt: for paired
    generation (a source prompt and a target prompt per row) the key is the two
    tokenizations concatenated, so rows land together only when they share BOTH
    contexts, which is what lets both sides be served from a cache.

    Returns each batch as a tuple of indices into ``token_lists``, covering every
    row exactly once. ``enabled=False`` returns the original contiguous batches.
    """
    return [
        chunk.indices
        for chunk in plan_chunks(
            token_lists, batch_size=batch_size, enabled=enabled,
            min_prefix_tokens=min_prefix_tokens,
        )
    ]
