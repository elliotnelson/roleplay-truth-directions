"""Reuse extracted activations across probe-training runs.

Probe training is two very different jobs stapled together: an expensive
extraction pass (load a 32B model, forward every rendered prompt, read the
residual stream at the probed positions) followed by a cheap fit (seconds of
numpy per layer). Re-running ``learn_probes.py`` because you changed the probe
method, the position weighting, or the fold split pays the extraction cost again
for activations that are bit-identical to the ones the previous run already
computed.

This module lets that second run skip straight to the fit. It stores one file
per (key, layer) — the :class:`activations.PairedActivations` or
:class:`activations.MultiPositionActivations` object as extracted — and hands it
back when a later run's key matches.

**Per layer, not per run.** The layer set is deliberately NOT in the key: it is
in the filename. A run over layers 45-52 followed by a run over 45-56 re-extracts
only 53-56, and the shared eight come off disk. A layer's activations don't
depend on which other layers were read in the same forward pass, so this is
exact, not an approximation.

**The key is what the model saw.** The hash covers the full rendered prompt text
of every pair, in order — which carries the system prompt, the dialog, the final
user turn with its statement and claim, the assistant prefill, and the truth-
claim variant — plus the things the text does not pin down: the model id and
adapter, the backend (``tl`` prepends a BOS that ``hf`` does not), the compute
dtype, the probed position, and the multi-position regions. Anything that would
change an activation value or add a row is in there, so a changed prompt or a
changed readout is a miss.

Excluded on purpose: batch size and shared-prefix batching (neither changes what
is computed — both only regroup the forwards, which moves bf16 reduction order
the way any batch_size change does), the train/test split, the probe method, the
position weighting, ``--seed``, and every output path. Those are exactly the
knobs you re-run to sweep, and they are why this cache exists.

A miss — file absent, unreadable, half-written, or built under a different key —
is never an error. It falls back to extraction, which is what the run would have
done anyway.

Nothing is ever evicted: a changed dataset writes new files beside the old ones,
and a multi-position layer is several GB. The cache directory is yours to prune
(``rm`` it, or the ``probe_acts_<key>_L*.pt`` group you no longer want) — every
file it holds is recomputable.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch

# Bump when the stored payload's meaning changes (a new field folded into the
# key, a changed activation layout), so old files miss instead of misloading.
CACHE_VERSION = 1


def resolve_dtype_label(device: str | None = None) -> str:
    """The dtype activations will be computed in, as a stable string.

    Mirrors ``activations.load_model``'s rule exactly (bfloat16 everywhere but
    CPU, which uses float32) so the key can be computed BEFORE the model is
    loaded — the whole point being to decide on a cache hit without paying for
    the load. ``device=None`` resolves the same way ``load_model`` does.
    """
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    return "float32" if str(device).startswith("cpu") else "bfloat16"


def activation_cache_key(
    *,
    model_id: str,
    ft_model_name: str | None,
    backend: str,
    dtype: str,
    probed_position: str,
    probe_token_regions: list[str] | tuple[str, ...],
    rendered_texts: list[tuple[str, str]] | list[list[str]],
    prefix_text: str | None = None,
) -> str:
    """SHA-256 over everything that determines the extracted activation values.

    ``rendered_texts`` is the (true, false) rendered pair text for every training
    pair, in pair order — the order matters, since cached rows are reused
    positionally against this run's ``rendered_pairs``.
    """
    payload = {
        "version": CACHE_VERSION,
        "model_id": model_id,
        "ft_model_name": ft_model_name or None,
        "backend": backend,
        "dtype": dtype,
        "probed_position": probed_position,
        "probe_token_regions": list(probe_token_regions),
        "prefix_text": prefix_text,
        "texts": [list(t) for t in rendered_texts],
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def layer_cache_path(cache_dir: str | Path, key: str, layer: int) -> Path:
    """Where one layer's activations live under ``cache_dir``."""
    return Path(cache_dir) / f"probe_acts_{key[:16]}_L{layer}.pt"


def save_layer(path: Path, activations: Any, key: str, meta: dict) -> None:
    """Atomically write one layer's ``activations`` plus its validating ``key``.

    Writes a temp file and renames, so a crash mid-write (or a run killed while
    flushing tens of GB of multi-position rows) cannot leave a truncated file
    that a later run would load as valid.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"key": key, "meta": meta, "activations": activations}, tmp)
    tmp.replace(path)  # atomic within the same filesystem


def load_layer(path: Path, key: str, *, layer: int,
               log_prefix: str = "[acts-cache]") -> Any | None:
    """Load and validate one layer's cached activations, or return ``None``.

    ``None`` means "extract it" — for an absent, unreadable, or half-written
    file, a key mismatch, or a payload whose recorded layer disagrees with the
    filename. Never raises: a bad cache must not be able to stop a run that can
    recompute what it holds.
    """
    if not path.is_file():
        return None
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:  # corrupt / partial / pickle-incompatible
        print(f"{log_prefix} layer {layer}: {path.name} unreadable ({exc}); "
              f"re-extracting.", flush=True)
        return None
    if blob.get("key") != key:
        print(f"{log_prefix} layer {layer}: {path.name} was built under "
              f"different conditions (key mismatch); re-extracting.", flush=True)
        return None
    acts = blob.get("activations")
    if acts is None or int(getattr(acts, "layer", layer)) != int(layer):
        print(f"{log_prefix} layer {layer}: {path.name} holds layer "
              f"{getattr(acts, 'layer', None)}; re-extracting.", flush=True)
        return None
    return acts


def hydrate_activations_blob(blob: dict, *,
                             log_prefix: str = "[acts-cache]") -> bool:
    """Fill an ``activations.pt`` blob's missing tensors from the cache.

    A layer whose activations were reused from ``--activation_cache_dir`` is not
    copied into the run's ``activations.pt`` (that would be a second copy of a
    file still on disk); the blob carries ``acts_cache_path`` pointing at the
    cache entry instead. This resolves that pointer in place, so a consumer that
    wants the tensors sees the same keys it would have seen under
    ``--save_activations``.

    Returns True if the blob now holds tensors. False — cache file gone, moved,
    or unreadable — leaves ``acts_omitted`` set and is the caller's cue to fall
    back to re-extraction, exactly as for a run that never saved them.
    """
    path = blob.get("acts_cache_path")
    if not blob.get("acts_omitted") or not path:
        return not blob.get("acts_omitted")
    path = Path(path)
    if not path.is_file():
        print(f"{log_prefix} {path} (recorded as this run's cached "
              f"activations) is gone.", flush=True)
        return False
    try:
        acts = torch.load(path, map_location="cpu",
                          weights_only=False).get("activations")
    except Exception as exc:
        print(f"{log_prefix} {path} unreadable ({exc}).", flush=True)
        return False
    if acts is None:
        return False
    if getattr(acts, "acts", None) is not None:   # multi-position layout
        blob["acts"] = acts.acts
    else:
        blob["acts_true"] = acts.acts_true
        blob["acts_false"] = acts.acts_false
    blob.pop("acts_omitted", None)
    print(f"{log_prefix} activation tensors loaded from {path}.", flush=True)
    return True


def cached_d_model(activations: Any) -> int:
    """``d_model`` read off a cached activation object, whichever layout it is.

    Lets a fully-cached run report and record ``d_model`` without loading the
    model just to ask it.
    """
    acts = getattr(activations, "acts", None)
    if acts is None:
        acts = activations.acts_true
    return int(acts.shape[-1])
