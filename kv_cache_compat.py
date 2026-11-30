"""Reading and reshaping a transformers KV cache, across v4 and v5.

:mod:`prefix_batching` works out which prompts share a token prefix;
``activations._batched_last_token_activations`` (extraction) and
``steering.generate_with_patching`` (generation) forward that prefix once and
reuse its keys and values for every prompt that carries it. Between the two
sits an object whose internals transformers has moved: a ``DynamicCache`` keeps
its per-layer tensors in ``key_cache`` / ``value_cache`` lists on v4 and in
``layers[i].keys`` / ``.values`` on v5, and this repo supports both (see
requirements.txt — the v4 ceiling is a model-support ceiling, not a preference).

So the cache is touched through exactly two operations, both here:

* :func:`build_prefix_cache` — one forward of the prefix tokens at batch 1,
  returning whatever cache class the model produced.
* :func:`expand_cache` — a *copy* of that cache with every tensor broadcast to
  a batch of B, ready to be consumed (and mutated) by one chunk's forward.

Why a copy per chunk rather than one cache rewound between chunks: a forward
APPENDS the suffix's keys and values to the cache it is given, so the group's
prefix cache would have to be truncated back after every chunk. Truncation is
the part of the API that moved most (``crop`` came and went and changed
meaning); copying is a device-to-device memcpy of a few hundred MB — under a
millisecond next to the ~second-long forward it feeds — and leaves the batch-1
cache pristine for the group's next chunk. The simpler thing is also the
version-proof thing.

Both functions raise with the cache class named if neither layout matches, so a
future transformers lands here as one clear failure rather than as silently
wrong activations.
"""

from __future__ import annotations

import copy

import torch


def _layer_count(cache) -> int:
    """Number of layers the cache holds, whichever layout it uses."""
    layers = getattr(cache, "layers", None)
    if layers is not None:
        return len(layers)
    key_cache = getattr(cache, "key_cache", None)
    if key_cache is not None:
        return len(key_cache)
    raise TypeError(
        f"Cannot read a {type(cache).__name__}: it has neither .layers "
        "(transformers v5) nor .key_cache (v4). Shared-prefix batching needs "
        "to reshape the cache; run with --no_shared_prefix_batching, or teach "
        "kv_cache_compat about this cache class."
    )


def _get_layer(cache, i) -> tuple[torch.Tensor, torch.Tensor]:
    """This layer's ``(keys, values)``, whichever layout the cache uses."""
    layers = getattr(cache, "layers", None)
    if layers is not None:
        return layers[i].keys, layers[i].values
    return cache.key_cache[i], cache.value_cache[i]


def _set_layer(cache, i, keys: torch.Tensor, values: torch.Tensor) -> None:
    """Write this layer's ``(keys, values)`` back, whichever layout is in use."""
    layers = getattr(cache, "layers", None)
    if layers is not None:
        layers[i].keys = keys
        layers[i].values = values
        return
    cache.key_cache[i] = keys
    cache.value_cache[i] = values


def cache_bytes(cache) -> int:
    """Total size of the cache's key and value tensors, in bytes.

    What one batch slot of a shared prefix costs, and so — multiplied by the
    batch — what expanding it will allocate.
    """
    total = 0
    for i in range(_layer_count(cache)):
        for tensor in _get_layer(cache, i):
            total += tensor.numel() * tensor.element_size()
    return total


def cache_length(cache) -> int:
    """How many positions the cache holds (its sequence length)."""
    keys, _ = _get_layer(cache, 0)
    return int(keys.shape[-2])


def logits_to_keep_kwarg(model) -> str | None:
    """Name of the forward kwarg that limits the LM head to the last N positions.

    Returns ``"logits_to_keep"`` (transformers>=4.49) or ``"num_logits_to_keep"``
    (older), or ``None`` if neither is accepted. A ``**kwargs`` in the signature
    (e.g. PEFT wrappers forward to the base model) is treated as accepting the
    modern ``logits_to_keep`` — required by requirements.txt (transformers>=4.51).

    It lives here because every prefix forward wants it: the cache build below
    needs the keys and values only, and logits over a thousand prefix positions
    times a 150k vocab are a gigabyte of float32 computed to be discarded.
    """
    import inspect

    try:
        params = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return None
    if "logits_to_keep" in params:
        return "logits_to_keep"
    if "num_logits_to_keep" in params:
        return "num_logits_to_keep"
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return "logits_to_keep"
    return None


@torch.no_grad()
def build_prefix_cache(model, prefix_tokens: torch.Tensor, *,
                       logits_to_keep_kwarg: str | None = None):
    """Forward ``prefix_tokens`` once at batch 1 and return the populated cache.

    ``prefix_tokens`` is a 1-D tensor of token IDs on any device; it is moved to
    the model's. Only the keys and values matter here, so pass
    ``logits_to_keep_kwarg`` (from :func:`logits_to_keep_kwarg`) to
    cap the LM head at one position: on a 150k vocab, logits over a
    1000-token prefix would be a gigabyte of transient float32 that is
    discarded on the next line.
    """
    device = next(model.parameters()).device
    input_ids = prefix_tokens.reshape(1, -1).to(device)
    forward_kwargs = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "use_cache": True,
    }
    if logits_to_keep_kwarg:
        forward_kwargs[logits_to_keep_kwarg] = 1
    out = model(**forward_kwargs)
    cache = out.past_key_values
    if cache is None:
        raise RuntimeError(
            "The model returned no past_key_values for the prefix forward, so "
            "there is nothing to share. Run with --no_shared_prefix_batching."
        )
    return cache


@torch.no_grad()
def expand_cache(cache, batch_size: int):
    """A copy of ``cache``, its keys and values broadcast to ``batch_size``.

    The source must be batch 1 (what :func:`build_prefix_cache` returns). The
    result is contiguous — a broadcast view would be a stride-0 batch dimension,
    which the attention kernels are not obliged to accept — and is the caller's
    to hand to a forward and then discard.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >=1, got {batch_size}")
    expanded = copy.deepcopy(cache)
    for i in range(_layer_count(expanded)):
        keys, values = _get_layer(expanded, i)
        if keys.shape[0] != 1:
            raise ValueError(
                f"expand_cache expects a batch-1 prefix cache, but layer {i} "
                f"has batch {keys.shape[0]}."
            )
        _set_layer(
            expanded, i,
            keys.expand(batch_size, *keys.shape[1:]).contiguous(),
            values.expand(batch_size, *values.shape[1:]).contiguous(),
        )
    return expanded
