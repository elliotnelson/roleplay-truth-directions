#!/usr/bin/env python3
"""Decompose a linear probe direction into Jacobian-lens output-token vectors.

Given a probe trained by ``train_probes.sh`` / ``train_das_probes.sh`` (a
residual-stream direction read off ``blocks.{L}.hook_resid_post`` == the output
of decoder block ``L``) and a *pre-fitted* Jacobian lens for the same model from
https://huggingface.co/neuronpedia/jacobian-lens, rank the vocabulary tokens
whose J-lens vectors the probe direction most overlaps with.

Background — the Jacobian lens
------------------------------
A J-lens stores, per source layer ``L``, a single matrix ``J_L`` (d_model x
d_model): the *average* Jacobian of the final-layer residual stream w.r.t. the
layer-``L`` residual, fit over a corpus (here ~600 wikitext prompts). The lens
reads a residual ``h`` at layer ``L`` into logits exactly as the reference
implementation does (``anthropics/jacobian-lens``, module ``jlens``)::

    logits = lm_head( final_norm( J_L @ h ) )          # transport, then unembed

i.e. it linearly transports ``h`` to the final residual basis, then applies the
model's *real* final norm + unembedding. So each vocab token ``t`` has an
associated residual-space direction at layer ``L`` — the J-lens vector ``g_t``
— along which nudging the activation raises token ``t``'s (transported) logit.

The decomposition
-----------------
Let ``v`` be the (unit-normalized) probe direction at layer ``L``. Qwen3's
final norm is RMSNorm, so ``final_norm(z) = (gamma / rms(z)) * z`` *exactly*
(scale-invariant, no centering). Writing ``a = gamma / rms(J_L @ v)``::

    readout_t = <W_U[t], final_norm(J_L @ v)>              # the lens's own logit
    g_t       = J_L^T (a * W_U[t])                          # the J-lens vector
    <v, g_t>  = readout_t          (because ||v|| = 1)      # exact identity
    cos(v,g_t)= readout_t / ||g_t||

We therefore report two rankings from one cheap computation:

  * ``readout`` : rank by ``readout_t`` = first-order change in token ``t``'s
    logit when the activation moves one unit along ``+v``. This is the causal
    "what does this direction dispose the model to say" reading. Because the
    final RMSNorm is odd, ``readout(-v) = -readout(v)`` exactly, so the two ends
    of this ranking are the two probe poles (e.g. true-belief vs false-belief).
  * ``cosine``  : geometric overlap ``cos(v, g_t)`` — the literal "which J-lens
    vectors does the probe direction most overlap with", with each token's
    gradient norm divided out.

Only linear probes with a full d_model ``direction`` are supported directly
(``train_probes.sh`` -> ``lr.pt`` etc.). For DAS probes (``train_das_probes.sh``)
lift the in-subspace direction to d_model via the saved rotator (``R[:, :k] @
coef``) and pass it with ``--direction_pt``.

Usage
-----
    python jlens_decompose.py --probe output/Qwen_Qwen3-32B/.../L44_20260...
    python jlens_decompose.py --probe <run_dir> --method lr --topk 40
    python jlens_decompose.py --direction_pt dir.pt --model_id Qwen/Qwen3-32B --layer 44

    # the per-category mass-mean directions (or signed mixtures of them), named
    # exactly as the patching configs name them: a YAML `probes:` block
    python jlens_decompose.py --config experiments/jlensdecomp_qwen32b_mm-orthogonal.yaml
    # ... or point it at a patching config itself, overriding its layer range
    python jlens_decompose.py --config experiments/patchdialog_qwen32b_mm-orthogonal.yaml \
        --layer_range 35 55 --axes output_verdict --random_control

Directions from a config (``--config``)
---------------------------------------
The ``probes:`` block is read by the patching scripts' own parser
(``patch_dialog_directions.read_axis_config``) and built by their own
``discover_axes``, so an axis here IS the vector a patching run with the same
block moves along — same cells, same ``category_scale``, same ``orthogonal_to``
projection, same sign convention. Both shapes are accepted: the flat single axis
(``probes.method`` / ``category_terms`` / ...) and named ``probes.axes`` with
``probes.run_axes`` selecting among them. Every other top-level block of a
patching config is ignored, so a patching config can be passed as-is.

An optional ``jlens:`` block sets this script's own options (``topk``,
``metric``, ``device``, ``lens_repo``, ``lens_file``, ``random_control``,
``seed``, ``out_json``); a command-line flag beats the block, which beats the
default. ``random_control`` adds the patching scripts' random control axis
(``build_random_axis``: one seeded isotropic direction per layer) as a baseline
for how coherent a top-k list of an arbitrary direction looks. One JSON holds
every axis x layer, plus how each axis was built.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


# ---------------------------------------------------------------------------
# Loading the probe direction
# ---------------------------------------------------------------------------
def load_probe(
    probe: str | None,
    method: str,
    direction_pt: str | None,
    model_id: str | None,
    layer: int | None,
) -> tuple[torch.Tensor, str, int]:
    """Return ``(direction (d_model,), model_id, layer)``.

    ``--probe`` may be a run dir (containing ``<method>.pt`` + ``config.json``)
    or a ``<method>.pt`` file (its sibling ``config.json`` is used for
    model_id/layer). ``--direction_pt`` is a bare direction (``.pt`` holding a
    tensor or a dict with a ``direction`` key, or ``.npy``); model_id/layer must
    then be supplied on the CLI.
    """
    if direction_pt is not None:
        d = _load_direction_file(direction_pt)
        if model_id is None or layer is None:
            sys.exit("--direction_pt requires --model_id and --layer.")
        return d, model_id, int(layer)

    if probe is None:
        sys.exit("Pass either --probe <run_dir_or_pt> or --direction_pt <file>.")

    p = Path(probe)
    if p.is_dir():
        pt_path = p / f"{method}.pt"
        cfg_path = p / "config.json"
    else:
        pt_path = p
        cfg_path = p.parent / "config.json"
    if not pt_path.exists():
        sys.exit(f"Probe file not found: {pt_path}")

    blob = torch.load(pt_path, map_location="cpu", weights_only=False)
    if "direction" not in blob:
        sys.exit(f"{pt_path} has no 'direction' key (keys: {list(blob)}).")
    direction = torch.as_tensor(blob["direction"]).float().flatten()

    cfg_model, cfg_layer = None, None
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        cfg_model = cfg.get("model_id")
        cfg_layer = cfg.get("layer")
    model_id = model_id or cfg_model
    layer = layer if layer is not None else cfg_layer
    if model_id is None or layer is None:
        sys.exit(
            "Could not determine model_id/layer from config.json; "
            "pass --model_id and --layer explicitly."
        )
    return direction, model_id, int(layer)


def _load_direction_file(path: str) -> torch.Tensor:
    if path.endswith(".npy"):
        import numpy as np

        return torch.as_tensor(np.load(path)).float().flatten()
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        obj = obj.get("direction", obj)
    return torch.as_tensor(obj).float().flatten()


# ---------------------------------------------------------------------------
# Loading the Jacobian lens
# ---------------------------------------------------------------------------
def _lens_model_folder(model_id: str) -> str:
    """Map an HF model id to the jacobian-lens repo folder, e.g.
    ``Qwen/Qwen3-32B`` -> ``qwen3-32b``."""
    return model_id.split("/")[-1].lower()


def resolve_lens_file(repo: str, model_id: str, lens_file: str | None,
                      revision: str | None = None) -> str:
    """Return the lens file path within ``repo`` (auto-discovered from the model
    folder if ``lens_file`` is None), at ``revision`` (default: the repo's main
    branch)."""
    if lens_file is not None:
        return lens_file
    from huggingface_hub import list_repo_files

    folder = _lens_model_folder(model_id)
    files = list_repo_files(repo, revision=revision)
    cands = [f for f in files if f.startswith(folder + "/") and f.endswith(".pt")]
    if not cands:
        avail = sorted({f.split("/")[0] for f in files if "/" in f})
        sys.exit(
            f"No lens .pt found under '{folder}/' in {repo}.\n"
            f"Available model folders: {avail}"
        )
    return sorted(cands, key=len)[0]


def open_lens(repo: str, model_id: str, lens_file: str | None = None, verbose: bool = True,
              revision: str | None = None):
    """Download the lens and return ``(getter, info)`` WITHOUT materializing every
    layer.

    ``getter(L)`` returns the mean Jacobian ``J_L`` (d_model,d_model) as float32
    on CPU. ``info`` has ``source_layers``, ``d_model``, ``n_prompts``,
    ``is_checkpoint``, ``lens_file``, ``revision``. The returned ``getter``
    closes over the loaded blob, so keep it only as long as you need to pull
    layers, then drop it.

    ``revision`` pins the repo commit (or branch/tag) the lens is read from;
    ``None`` reads the main branch, i.e. whatever was last uploaded. Pin it when
    a result has to be reproduced against the lens an earlier run used.

    Two on-disk schemas exist in ``neuronpedia/jacobian-lens``:
      * finalized lens : ``{"J": {layer: mean_J}, "n_prompts", "d_model", ...}``
      * fit checkpoint : ``{"jacobian_sum": {layer: sum_J}, "n_done", ...}`` (some
        larger models, e.g. qwen3-32b, are uploaded as an interim checkpoint) —
        the mean Jacobian is ``jacobian_sum / n_done``.
    """
    from huggingface_hub import hf_hub_download

    lens_file = resolve_lens_file(repo, model_id, lens_file, revision)
    if verbose:
        at = f" @ {revision}" if revision else ""
        print(f"[lens] using {repo}/{lens_file}{at}")
    path = hf_hub_download(repo, lens_file, revision=revision)
    blob = torch.load(path, map_location="cpu", weights_only=True)

    if "J" in blob:
        raw, scale, is_ckpt = blob["J"], None, False
        n_prompts = blob.get("n_prompts")
    elif "jacobian_sum" in blob:
        n_done = int(blob.get("n_done") or blob.get("next_idx") or 0)
        if n_done <= 0:
            sys.exit(f"{lens_file}: jacobian_sum checkpoint with no usable n_done.")
        raw, scale, is_ckpt = blob["jacobian_sum"], 1.0 / n_done, True
        n_prompts = n_done
        if verbose:
            print(
                f"[lens] NOTE: {lens_file} is an interim fit CHECKPOINT "
                f"(mean over only n_done={n_done} prompts) — treat as provisional."
            )
    else:
        sys.exit(f"{lens_file}: unrecognized lens schema; top-level keys={list(blob)}")

    # Layer keys may be ints or int-like strings; normalize to int.
    keymap = {int(L): L for L in raw}
    source_layers = sorted(keymap)

    def getter(layer: int) -> torch.Tensor:
        t = raw[keymap[layer]].float()
        return t * scale if scale is not None else t

    d_model = int(blob.get("d_model") or getter(source_layers[0]).shape[-1])
    info = {
        "source_layers": source_layers,
        "d_model": d_model,
        "n_prompts": n_prompts,
        "is_checkpoint": is_ckpt,
        "lens_file": lens_file,
        "revision": revision,
    }
    if verbose:
        print(
            f"[lens] d_model={d_model} "
            f"source_layers={source_layers[0]}..{source_layers[-1]} (n_prompts={n_prompts})"
        )
    return getter, info


def load_lens_dict(
    repo: str, model_id: str, lens_file: str | None = None,
    layers=None, verbose: bool = True,
):
    """Return ``(J_dict {int: Tensor float32}, info)`` for ``layers`` (all fitted
    layers if ``layers`` is None). Layers not fitted by the lens are silently
    skipped."""
    getter, info = open_lens(repo, model_id, lens_file, verbose=verbose)
    src = set(info["source_layers"])
    want = info["source_layers"] if layers is None else [L for L in layers if L in src]
    return {L: getter(L) for L in want}, info


def load_lens_J(
    repo: str, model_id: str, lens_file: str | None, layer: int
) -> torch.Tensor:
    """Download the lens for ``model_id`` and return ``J_layer`` (d_model,d_model)
    as float32."""
    J_dict, info = load_lens_dict(repo, model_id, lens_file, layers=[layer])
    if layer not in J_dict:
        sys.exit(
            f"Lens has no Jacobian for layer {layer}. "
            f"Fitted source_layers: {info['source_layers']}"
        )
    return J_dict[layer]


# ---------------------------------------------------------------------------
# Loading just the unembedding + final norm (no full model load)
# ---------------------------------------------------------------------------
# Per-architecture: (final-norm weight key, norm type, unembed key, tied-embed key)
_ARCH = {
    "rms": dict(norm="model.norm.weight", kind="rms",
                head="lm_head.weight", embed="model.embed_tokens.weight"),
    "gpt2": dict(norm="ln_f.weight", bias="ln_f.bias", kind="ln",
                 head="lm_head.weight", embed="wte.weight"),
    "gpt_neox": dict(norm="gpt_neox.final_layer_norm.weight",
                     bias="gpt_neox.final_layer_norm.bias", kind="ln",
                     head="embed_out.weight", embed="gpt_neox.embed_in.weight"),
}
# RMSNorm families that share the Llama/Qwen "model.norm.weight" + std RMSNorm.
_RMS_TYPES = {
    "qwen2", "qwen3", "qwen3_moe", "llama", "mistral", "olmo2", "olmo3",
}


def _arch_for(model_type: str) -> dict:
    if model_type in _RMS_TYPES:
        return _ARCH["rms"]
    if model_type in _ARCH:
        return _ARCH[model_type]
    if model_type.startswith(("gemma",)):
        sys.exit(
            f"model_type '{model_type}' uses a (1+gamma) RMSNorm and/or a final "
            "logit softcap that this tool does not yet replicate. Extend _ARCH "
            "and the norm function to support it."
        )
    # Default optimistic guess: standard RMSNorm layout.
    print(f"[warn] unknown model_type '{model_type}', assuming Llama-style RMSNorm layout")
    return _ARCH["rms"]


def load_head_and_norm(model_id: str, device: str):
    """Return ``(W_U (V,d_model), norm_fn, softcap_or_None)`` by reading only the
    final-norm and unembedding tensors out of the model's safetensors shards —
    the full model is never instantiated."""
    from huggingface_hub import hf_hub_download

    cfg = json.loads(Path(hf_hub_download(model_id, "config.json")).read_text())
    model_type = cfg.get("model_type", "")
    arch = _arch_for(model_type)
    tied = bool(cfg.get("tie_word_embeddings", False))
    head_key = arch["embed"] if tied else arch["head"]
    want = {arch["norm"], head_key}
    if "bias" in arch:
        want.add(arch["bias"])

    tensors = _read_safetensors(model_id, want)
    # Some checkpoints only ship tied embeddings even with tie=False in config.
    if head_key not in tensors and arch["embed"] in _read_index_keys(model_id):
        tensors.update(_read_safetensors(model_id, {arch["embed"]}))
        head_key = arch["embed"]

    W_U = tensors[head_key].to(device)  # (V, d_model), kept in native dtype
    gamma = tensors[arch["norm"]].float().to(device)
    beta = tensors.get(arch.get("bias", ""), None)
    beta = beta.float().to(device) if beta is not None else None

    if arch["kind"] == "rms":
        eps = float(cfg.get("rms_norm_eps", 1e-6))

        def norm_fn(z: torch.Tensor) -> torch.Tensor:
            z = z.float()
            return z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + eps) * gamma

        def a_fn(t: torch.Tensor) -> torch.Tensor:
            # RMSNorm(t) == a * t exactly, with a = gamma / rms(t). Closed form
            # (robust to negative/zero entries of t).
            return gamma * torch.rsqrt(t.pow(2).mean() + eps)
    else:  # layernorm (gpt2 / gpt-neox)
        eps = float(cfg.get("layer_norm_epsilon", cfg.get("layer_norm_eps", 1e-5)))

        def norm_fn(z: torch.Tensor) -> torch.Tensor:
            z = z.float()
            z = z - z.mean(-1, keepdim=True)
            z = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + eps)
            return z * gamma + (beta if beta is not None else 0.0)

        def a_fn(t: torch.Tensor) -> torch.Tensor:
            # Approximate diagonal fold for cosine (ignores the mean-centering
            # term, which is a rank-1 correction). readout stays exact.
            tc = t - t.mean()
            return gamma * torch.rsqrt(tc.pow(2).mean() + eps)

    softcap = cfg.get("final_logit_softcapping", None)
    print(f"[model] {model_id} type={model_type} vocab={W_U.shape[0]} "
          f"d_model={W_U.shape[1]} tied={tied} norm={arch['kind']}")
    return W_U, norm_fn, a_fn, softcap


def _read_index_keys(model_id: str) -> set[str]:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    try:
        idx = json.loads(
            Path(hf_hub_download(model_id, "model.safetensors.index.json")).read_text()
        )
        return set(idx["weight_map"])
    except EntryNotFoundError:
        return set()


def _read_safetensors(model_id: str, keys: set[str]) -> dict[str, torch.Tensor]:
    """Read exactly ``keys`` from the model's safetensors, downloading only the
    shard(s) that hold them (or the single ``model.safetensors``)."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError
    from safetensors import safe_open

    try:
        idx = json.loads(
            Path(hf_hub_download(model_id, "model.safetensors.index.json")).read_text()
        )
        wm = idx["weight_map"]
        shards: dict[str, list[str]] = {}
        for k in keys:
            if k in wm:
                shards.setdefault(wm[k], []).append(k)
    except EntryNotFoundError:
        shards = {"model.safetensors": list(keys)}

    out: dict[str, torch.Tensor] = {}
    for shard, ks in shards.items():
        local = hf_hub_download(model_id, shard)
        with safe_open(local, framework="pt", device="cpu") as f:
            present = set(f.keys())
            for k in ks:
                if k in present:
                    out[k] = f.get_tensor(k)
    return out


# ---------------------------------------------------------------------------
# The decomposition
# ---------------------------------------------------------------------------
def decompose(
    direction: torch.Tensor,
    J: torch.Tensor,
    W_U: torch.Tensor,
    norm_fn,
    a_fn,
    softcap,
    device: str,
    chunk: int = 8192,
) -> dict:
    """Compute per-token readout logits and cosine overlaps for the probe
    direction. Returns a dict of 1-D tensors over the vocabulary."""
    v = direction.float().to(device)
    v = v / v.norm()
    J = J.to(device)
    transported = J @ v                                 # (d_model,)  == transport(v)
    normed = norm_fn(transported.unsqueeze(0)).squeeze(0)  # final_norm(transport(v))
    a = a_fn(transported)                               # folded diagonal norm scale

    V = W_U.shape[0]
    readout = torch.empty(V, device=device)
    gnorm = torch.empty(V, device=device)
    for i in range(0, V, chunk):
        wc = W_U[i : i + chunk].float().to(device)     # (c, d_model)
        readout[i : i + chunk] = wc @ normed
        g = (a * wc) @ J                               # (c, d_model), rows == g_t
        gnorm[i : i + chunk] = g.norm(dim=1)
    if softcap is not None:
        # tanh softcap (Gemma): monotone, so it preserves ranking; apply it to
        # the readout for faithful magnitudes. cos is left as the pre-softcap
        # geometric overlap.
        readout = softcap * torch.tanh(readout / softcap)

    cos = readout / gnorm
    return dict(
        readout=readout.cpu(),
        cos=cos.cpu(),
        transported_norm=float(transported.norm()),
        rms=float(transported.pow(2).mean().add(0).sqrt()),
    )


def _topk(scores: torch.Tensor, k: int, largest: bool):
    vals, idx = torch.topk(scores, k, largest=largest)
    return idx.tolist(), vals.tolist()


def _fmt_tokens(tok, ids):
    return [repr(tok.decode([i])) for i in ids]


def report(res: dict, model_id: str, layer: int, topk: int, metric: str, out_json,
           *, tok=None, header: str | None = None) -> dict:
    """Print the ranked tables; return (and, with ``out_json``, write) them."""
    if tok is None:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_id)
    lines = []

    def table(title, scores):
        pos_i, pos_v = _topk(scores, topk, largest=True)
        neg_i, neg_v = _topk(scores, topk, largest=False)
        pos_t, neg_t = _fmt_tokens(tok, pos_i), _fmt_tokens(tok, neg_i)
        lines.append(f"\n=== {title} ===")
        lines.append(f"{'+v pole (promoted)':<38}   {'-v pole (suppressed)':<38}")
        lines.append(f"{'score  token':<38}   {'score  token':<38}")
        for r in range(topk):
            left = f"{pos_v[r]:+8.3f}  {pos_t[r]}"
            right = f"{neg_v[r]:+8.3f}  {neg_t[r]}"
            lines.append(f"{left:<38}   {right:<38}")

    lines.append(
        f"{header or 'probe'} @ {model_id} layer {layer}  |  transported ||.||="
        f"{res['transported_norm']:.3f} rms={res['rms']:.4f}"
    )
    if metric in ("readout", "both"):
        table("READOUT  (Δlogit; causal disposition)", res["readout"])
    if metric in ("cosine", "both"):
        table("COSINE  (geometric overlap with J-lens vectors)", res["cos"])
    print("\n".join(lines))

    payload = {"model_id": model_id, "layer": layer,
               "transported_norm": res["transported_norm"], "rms": res["rms"]}
    for name, scores in (("readout", res["readout"]), ("cosine", res["cos"])):
        pos_i, pos_v = _topk(scores, topk, largest=True)
        neg_i, neg_v = _topk(scores, topk, largest=False)
        payload[name] = {
            "pos": [
                {"id": i, "token": tok.decode([i]), "score": s}
                for i, s in zip(pos_i, pos_v)
            ],
            "neg": [
                {"id": i, "token": tok.decode([i]), "score": s}
                for i, s in zip(neg_i, neg_v)
            ],
        }
    if out_json:
        Path(out_json).write_text(json.dumps(payload, indent=2))
        print(f"\n[wrote] {out_json}")
    return payload


# ---------------------------------------------------------------------------
# Directions from a YAML `probes:` block (the patching scripts' axis grammar)
# ---------------------------------------------------------------------------
# This script's own options, settable in the config's `jlens:` block.
# Precedence: command-line flag > `jlens:` block > these defaults.
JLENS_DEFAULTS: dict = {
    "topk": 30, "metric": "both", "device": "cpu",
    "lens_repo": "neuronpedia/jacobian-lens", "lens_file": None,
    "random_control": False, "seed": 0, "out_json": None,
}
RANDOM_AXIS = "random_control"
SUMMARY_TOKENS = 8


def _options(args, block: dict | None) -> dict:
    block = block or {}
    if not isinstance(block, dict):
        sys.exit(f"config: jlens: must be a mapping; got {type(block).__name__}.")
    unknown = [k for k in block if k not in JLENS_DEFAULTS]
    if unknown:
        sys.exit(f"config: jlens: unknown key(s) {unknown}; it takes "
                 f"{', '.join(JLENS_DEFAULTS)}.")
    return {k: (getattr(args, k) if getattr(args, k) is not None
                else block.get(k, default))
            for k, default in JLENS_DEFAULTS.items()}


def build_config_axes(raw_cfg: dict, *, axes: list[str] | None,
                      layer_range: list[int] | None, random_control: bool,
                      seed: int, layers: list[int] | None = None,
                      ) -> tuple[dict, dict, dict]:
    """``({axis: [LoadedProbe per layer]}, axes_info, resolved probes block)``.

    Delegates to the patching scripts so the directions are theirs exactly.
    ``axes`` / ``layer_range`` override ``probes.run_axes`` / ``probes.layer_range``;
    ``layers`` narrows the range to an explicit set (the patching scripts'
    ``keep_layers``), e.g. a few evenly spaced layers of a densely trained run.
    """
    scripts_dir = Path(__file__).resolve().parent / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from patch_dialog_directions import (build_random_axis, discover_axes,
                                         read_axis_config)

    ax = read_axis_config(raw_cfg)
    names = [a["name"] for a in ax["axes"]]
    run_axes = list(axes) if axes else ax["run_axes"]
    unknown = [a for a in run_axes if a not in names]
    if unknown:
        sys.exit(f"--axes {unknown}: not axes of the config ({', '.join(names)}).")
    if random_control and RANDOM_AXIS in names:
        sys.exit(f"config: an axis is named {RANDOM_AXIS!r}, the name the random "
                 f"control takes; rename it or drop --random_control.")
    lr = list(layer_range) if layer_range else ax["layer_range"]
    if layers:
        lr = [min(lr[0], min(layers)), max(lr[1], max(layers))]

    info: dict = {}
    by_axis = discover_axes(ax["root"], ax["timestamp"], lr, ax["axes"],
                            run_axes=run_axes, label_scheme=ax["label_scheme"],
                            keep_layers=set(layers) if layers else None,
                            axes_info=info)
    if random_control:
        import contextlib
        import io
        rinfo: dict = {}
        first = next(iter(by_axis.values()))
        # Its own log line speaks of patching; keep only the per-layer cosines.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            by_axis[RANDOM_AXIS] = build_random_axis(
                first, seed=seed, reference=dict(by_axis), info=rinfo,
                log="[jlens]")
        print(f"[jlens] random control: one seeded isotropic direction per "
              f"layer (seed {seed}); its cosine with each axis:")
        for line in buf.getvalue().splitlines():
            if line.startswith("[jlens]   L"):
                print(line)
        info["random_control"] = rinfo
    resolved = {"root": str(ax["root"]), "timestamp": ax["timestamp"],
                "layer_range": lr, "layers": sorted(layers) if layers else None,
                "label_scheme": ax["label_scheme"], "run_axes": run_axes}
    return by_axis, info, resolved


def _axis_label(name: str, info: dict) -> str:
    """The axis as the config states it (terms unexpanded) + its cell count."""
    if name == RANDOM_AXIS:
        return "random direction"
    a = info.get("axes", {}).get(name, {})
    terms = a.get("category_terms")
    if isinstance(terms, dict):
        label = ", ".join(f"{'+' if float(c) > 0 else '-' if float(c) < 0 else '0'}{k}"
                          for k, c in terms.items())
    elif terms:
        label = str(terms)
    else:
        label = a.get("method") or ""
    if a.get("coefficients"):
        label += f"  ({len(a['coefficients'])} cells)"
    if a.get("orthogonal_to"):
        label += f"  ⊥ {', '.join(a['orthogonal_to'])}"
    return label


def run_config(args) -> None:
    """``--config``: every axis of a `probes:` block, at every layer it resolves to."""
    scripts_dir = Path(__file__).resolve().parent / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from run_experiment import _apply_overrides, _get, _load_yaml

    cfg_path = Path(args.config)
    raw = _load_yaml(cfg_path)
    _apply_overrides(raw, args.set or [])
    opt = _options(args, _get(raw, "jlens"))

    by_axis, info, resolved = build_config_axes(
        raw, axes=args.axes, layer_range=args.layer_range,
        random_control=bool(opt["random_control"]), seed=int(opt["seed"]),
        layers=args.layers)
    first = next(iter(by_axis.values()))
    layers = [int(p.layer) for p in first]
    model_ids = {p.model_id for ps in by_axis.values() for p in ps}
    if len(model_ids) != 1:
        sys.exit(f"the axes' probe dirs name different models: {sorted(model_ids)}")
    model_id = args.model_id or model_ids.pop()
    print(f"[config] {cfg_path}  axes={list(by_axis)}  layers={layers}  "
          f"model={model_id}")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    device = opt["device"]
    W_U, norm_fn, a_fn, softcap = load_head_and_norm(model_id, device)
    getter, lens_info = open_lens(opt["lens_repo"], model_id, opt["lens_file"])
    src = set(lens_info["source_layers"])

    results: dict[str, dict[str, dict]] = {name: {} for name in by_axis}
    skipped = []
    for i, layer in enumerate(layers):
        if layer not in src:
            skipped.append(layer)
            continue
        J = getter(layer).to(device=device, dtype=torch.float32)
        for name, probes in by_axis.items():
            p = probes[i]
            if int(p.layer) != layer:   # pragma: no cover — discover_axes guarantees it
                sys.exit(f"axis {name!r}: layer order mismatch ({p.layer} vs {layer}).")
            if J.shape[0] != p.direction.numel():
                sys.exit(f"d_model mismatch: axis {name!r} is "
                         f"{p.direction.numel()}, lens J is {J.shape[0]}.")
            res = decompose(p.direction, J, W_U, norm_fn, a_fn, softcap, device)
            print(f"\n{'#' * 90}\n# axis {name}  L{layer}   {_axis_label(name, info)}"
                  f"\n{'#' * 90}")
            results[name][str(layer)] = report(
                res, model_id, layer, opt["topk"], opt["metric"], None,
                tok=tok, header=f"axis {name!r}")
        del J
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    del getter
    if skipped:
        print(f"[lens] no fitted Jacobian at layers {skipped}; skipped")

    # A compact view across axes and layers: the first few tokens of each pole.
    for metric in ("readout", "cosine"):
        if opt["metric"] not in (metric, "both"):
            continue
        print(f"\n=== summary: top {SUMMARY_TOKENS} {metric} tokens per pole ===")
        for name, per_layer in results.items():
            print(f"\n[{name}]  {_axis_label(name, info)}")
            for layer, pay in per_layer.items():
                for pole, sign in (("pos", "+"), ("neg", "-")):
                    toks = " ".join(repr(t["token"])
                                    for t in pay[metric][pole][:SUMMARY_TOKENS])
                    print(f"  L{layer:<3} {sign}v  {toks}")

    from datetime import datetime
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = Path(opt["out_json"]) if opt["out_json"] else (
        Path("output/jlens_decompose") / model_id.replace("/", "_")
        / f"{cfg_path.stem}_{stamp}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": {"script": "jlens_decompose.py", "config_file": str(cfg_path),
                   "overrides": args.set or [], "probes": resolved,
                   "jlens": opt, "model_id": model_id, "layers": layers,
                   "skipped_layers": skipped, "lens_file": lens_info["lens_file"],
                   "lens_is_checkpoint": lens_info["is_checkpoint"],
                   "lens_n_prompts": lens_info.get("n_prompts"),
                   "timestamp": stamp},
        "axes_info": info,
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2, default=str))
    print(f"\n[wrote] {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", help="probe run dir or <method>.pt file")
    ap.add_argument("--method", default="lr",
                    help="which <method>.pt in the run dir (default: lr)")
    ap.add_argument("--direction_pt",
                    help="bare direction file (.pt/.npy); needs --model_id/--layer")
    ap.add_argument("--model_id", help="override HF model id")
    ap.add_argument("--layer", type=int, help="override probe layer")
    ap.add_argument("--config",
                    help="YAML with a `probes:` block (the patching configs' "
                         "grammar: category_terms, axes, orthogonal_to, ...); "
                         "decomposes every axis at every layer instead of --probe")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE",
                    help="--config only: dotted override, e.g. "
                         "--set probes.layer_range=[40,55] (repeatable)")
    ap.add_argument("--axes", nargs="+",
                    help="--config only: decompose these axes (overrides probes.run_axes)")
    ap.add_argument("--layer_range", type=int, nargs=2, metavar=("LO", "HI"),
                    help="--config only: overrides probes.layer_range")
    ap.add_argument("--layers", type=int, nargs="+",
                    help="--config only: decompose only these layers (each must "
                         "be a trained layer of the run)")
    ap.add_argument("--random_control", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="--config only: also decompose a seeded random direction "
                         "per layer (the patching scripts' random control)")
    ap.add_argument("--seed", type=int, help="--config only: random control seed")
    ap.add_argument("--lens_repo", help=f"default {JLENS_DEFAULTS['lens_repo']}")
    ap.add_argument("--lens_file",
                    help="explicit lens path within the repo (else auto-discovered)")
    ap.add_argument("--topk", type=int, help=f"default {JLENS_DEFAULTS['topk']}")
    ap.add_argument("--metric", choices=["readout", "cosine", "both"],
                    help=f"default {JLENS_DEFAULTS['metric']}")
    ap.add_argument("--device", help=f"default {JLENS_DEFAULTS['device']}")
    ap.add_argument("--out_json")
    args = ap.parse_args()

    if args.config:
        if args.probe or args.direction_pt or args.layer is not None:
            sys.exit("--config replaces --probe / --direction_pt / --layer.")
        run_config(args)
        return
    config_only = [f for f in ("set", "axes", "layer_range", "layers",
                               "random_control", "seed")
                   if getattr(args, f) is not None]
    if config_only:
        sys.exit(f"--{', --'.join(config_only)} only apply with --config.")
    for k, default in JLENS_DEFAULTS.items():
        if hasattr(args, k) and getattr(args, k) is None:
            setattr(args, k, default)

    direction, model_id, layer = load_probe(
        args.probe, args.method, args.direction_pt, args.model_id, args.layer
    )
    print(f"[probe] direction dim={direction.numel()} model={model_id} layer={layer}")

    J = load_lens_J(args.lens_repo, model_id, args.lens_file, layer)
    if J.shape[0] != direction.numel():
        sys.exit(
            f"d_model mismatch: probe direction is {direction.numel()}, "
            f"lens J is {J.shape[0]}."
        )
    W_U, norm_fn, a_fn, softcap = load_head_and_norm(model_id, args.device)
    res = decompose(direction, J, W_U, norm_fn, a_fn, softcap, args.device)
    report(res, model_id, layer, args.topk, args.metric, args.out_json)


if __name__ == "__main__":
    main()
