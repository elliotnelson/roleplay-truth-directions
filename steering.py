"""Activation steering along a learned LR probe direction.

``scripts/learn_probes.py`` fits a logistic-regression probe on *raw* residual
activations at ``blocks.{layer}.hook_resid_post``: the probe scores an
activation ``x`` as a logit

    score(x) = direction · x + bias          prob(x) = sigmoid(score(x))

with ``prob → 1`` meaning "the model is representing the *true* variant" (the
positive class) and ``prob → 0`` the false variant (see
``probes/base.py::stack_for_supervised``). This module steers generation along
that same direction so the residual stream reads as a chosen probe value, then
lets the model continue autoregressively.

Three modes (``clamp`` is the default and the one the rest of the pipeline is
built around):

* ``clamp`` — project the activation onto the probe direction and shift it so
  the probe *score* equals a fixed target ``t``::

      x' = x - ((direction · x + bias - t) / ‖direction‖²) · direction

  This is the minimal-norm edit that sets ``direction · x' + bias = t`` while
  leaving every component orthogonal to ``direction`` untouched. Equivalently,
  it clamps the along-direction projection to a fixed value; the orthogonal
  context the model built up is preserved.

  The target ``t`` is a *score* (logit). It comes either from an explicit
  target probability (``t = ln(p*/(1-p*))``) or — the empirically-anchored
  default — from the per-class mean score the probe saw on its own training
  fold (``projection_stats``), so we clamp to a value the probe actually
  observed rather than extrapolating from the weights alone.

* ``add`` — classic activation addition: ``x' = x + coeff · direction/‖direction‖``.
  A fixed nudge along the (unit) direction regardless of where ``x`` starts.

* ``ablate`` — remove the probe direction entirely:
  ``x' = x - ((direction · x) / ‖direction‖²) · direction`` (leaves the bias, so
  the residual probe score becomes ``bias``).

Steering is applied only to *generated* tokens, and only to the first
``num_steered_tokens`` of them (``None`` = all). Under TransformerLens'
KV-cached ``model.generate`` the prompt is processed in a single prefill pass
(activation shape ``(B, prompt_len, d)``) and each subsequent decode step sees
one new token (shape ``(B, 1, d)``); the hook keys off that ``T == 1`` shape to
skip the prompt and a step counter to honour ``num_steered_tokens``.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import torch

from kv_cache_compat import (
    build_prefix_cache,
    expand_cache,
    logits_to_keep_kwarg,
)
from prefix_batching import DEFAULT_MIN_PREFIX_TOKENS, batch_prefix_len


@dataclass
class LoadedProbe:
    """An LR probe direction + bias plus the conditions it was trained under.

    ``projection_stats`` mirrors ``probes.eval.compute_projection_stats``'s
    output (``{"positive": {...}, "negative": {...}}`` with ``score_mean`` /
    ``score_var`` / ``prob_mean`` / ``n`` per class). It is read straight from
    ``lr.pt`` when present, else recomputed from ``activations.pt`` on the
    saved train fold (see :func:`load_lr_probe`).

    ``probe_token_regions`` records WHICH token positions the probe was fitted
    at, read off what learn_probes.py actually fitted (not its config): the
    named regions of multi-position training, or ``[]`` for the single final
    prompt token. An empty list is therefore equivalent to
    ``["final_input_token"]`` — see :mod:`prompt_regions`. Consumers that must
    read or intervene at the probe's own positions (patching along the probe
    direction, say) resolve the regions from here rather than guessing.
    """

    direction: torch.Tensor          # (d_model,) float32, CPU
    bias: float
    layer: int
    model_id: str
    ft_model_name: str | None
    projection_stats: dict
    source: str                      # path to the lr.pt that was loaded
    train_acc: float | None = None
    test_acc: float | None = None
    config: dict = field(default_factory=dict)   # parsed config.json
    probe_token_regions: list = field(default_factory=list)
    probe_position_weighting: str | None = None


def load_lr_probe(probes_path: str | Path, method: str = "lr") -> LoadedProbe:
    """Load a linear probe (and its ``config.json``) from ``probes_path``.

    ``probes_path`` is a directory written by ``scripts/learn_probes.py`` — the
    same path ``scripts/test_probes.py --probes_path`` takes. ``method`` selects
    which probe file in that directory to load: ``"lr"`` → ``lr.pt`` (logistic
    regression, the default) or ``"mm"`` → ``mm.pt`` (mass-mean). Both store an
    identical ``direction`` + ``bias`` + ``projection_stats`` schema, so the
    loaded probe is used identically downstream. Model identity (``model_id`` /
    ``ft_model_name``) and the probed ``layer`` come from ``config.json`` so
    steering loads *the model the probe was trained with* and hooks *the same
    layer index* (``blocks.{layer}.hook_resid_post``) that training used.

    ``projection_stats`` is read from the probe file when present; for probes
    written before that field existed it is recomputed from
    ``activations.pt``'s train fold so the empirically-anchored clamp target is
    always available.
    """
    probes_path = Path(probes_path)
    lr_path = probes_path / f"{method}.pt"
    if not lr_path.is_file():
        raise FileNotFoundError(
            f"{lr_path} not found; --probes_path must point at a learn_probes.py "
            f"output directory containing {method}.pt (and config.json)."
        )
    blob = torch.load(lr_path, weights_only=False)
    direction = blob["direction"].detach().to(torch.float32).cpu()
    bias = float(blob["bias"])

    with open(probes_path / "config.json") as f:
        from probe_run import upgrade_saved_config
        config = upgrade_saved_config(json.load(f))
    layer = int(config["layer"])
    model_id = config["model_id"]
    ft_model_name = config.get("ft_model_name")

    projection_stats = blob.get("projection_stats")
    if projection_stats is None:
        projection_stats = _projection_stats_from_activations(
            probes_path, direction, bias
        )

    return LoadedProbe(
        direction=direction,
        bias=bias,
        layer=layer,
        model_id=model_id,
        ft_model_name=ft_model_name,
        projection_stats=projection_stats,
        source=str(lr_path),
        train_acc=(float(blob["train_acc"]) if "train_acc" in blob else None),
        test_acc=(float(blob["test_acc"]) if "test_acc" in blob else None),
        config=config,
        # Absent in probes written before multi-position training existed; those
        # were all single-position, which [] already means.
        probe_token_regions=list(blob.get("probe_token_regions") or []),
        probe_position_weighting=blob.get("probe_position_weighting"),
    )


def _projection_stats_from_activations(
    probes_path: Path, direction: torch.Tensor, bias: float
) -> dict:
    """Fallback: recompute per-class projection stats from ``activations.pt``.

    Used for probes saved before ``lr.pt`` carried ``projection_stats``. Reads
    the paired train-fold activations and replays
    ``probes.eval.compute_projection_stats`` so the clamp target is grounded in
    the same training conditions ``learn_probes.py`` would have used.
    """
    from probes import compute_projection_stats  # lazy: avoids a hard import cycle

    acts_path = probes_path / "activations.pt"
    if not acts_path.is_file():
        raise FileNotFoundError(
            f"lr.pt has no 'projection_stats' and {acts_path} is missing, so "
            "the empirical clamp target can't be recovered. Re-run "
            "learn_probes.py to regenerate the probe, or pass an explicit "
            "--target_prob so no per-class statistics are needed."
        )
    acts = torch.load(acts_path, weights_only=False)
    train_idx = acts["train_idx"]
    return compute_projection_stats(
        acts["acts_true"][train_idx],
        acts["acts_false"][train_idx],
        direction,
        bias,
    )


# ---------------------------------------------------------------------------
# DAS-probe loading (scripts/das_beliefs.py --train_probe, train_das_probes.sh)
#
# das_beliefs.py trains a standardized logistic-regression head on the residual
# activation projected into a per-layer DAS subspace, and saves it (with the
# rotators) in a different file layout from learn_probes.py: a das output dir
# holding ``probes_best_<ts>.pt`` (per-layer heads {w, b, mu, sigma, k} +
# ``projection_stats``), ``rotators_best_<ts>.pt`` (the subspaces) and
# ``config_<ts>.json`` (the run config). The head scores ``a`` as
# ``((R a)[:k] - mu)/sigma . w + b``, which collapses exactly into a raw-residual
# ``direction . a + bias`` (see das_beliefs.collapse_subspace_head). We collapse
# it here so a DAS probe loads into the SAME :class:`LoadedProbe` the steering
# pipeline already consumes, with a config normalized to the keys
# generate_steered.py expects (dataset / answer_prefill_file / ...).


def _find_das_probe_checkpoint(path: Path) -> Path:
    """Resolve a ``probes_*.pt`` DAS-probe checkpoint from a file or a das dir.

    A file path is returned as-is. For a directory the canonical
    ``probes_best_*.pt`` is preferred; failing that, the highest-epoch
    ``probes_epoch*.pt`` is used (mirrors :func:`_find_rotator_checkpoint`)."""
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"{path} is neither a file nor a directory.")
    best = sorted(path.glob("probes_best_*.pt"))
    if best:
        return best[-1]
    epochs = sorted(
        path.glob("probes_epoch*.pt"),
        key=lambda p: int(re.search(r"epoch(\d+)", p.name).group(1))
        if re.search(r"epoch(\d+)", p.name) else -1,
    )
    if epochs:
        return epochs[-1]
    raise FileNotFoundError(
        f"No probes_best_*.pt or probes_epoch*.pt under {path}."
    )


def _find_das_config(probe_ckpt: Path) -> dict:
    """Load the ``config_<ts>.json`` next to a DAS-probe checkpoint.

    Prefers the config whose timestamp matches the checkpoint filename; falls
    back to the sole ``config_*.json`` in the directory."""
    run_dir = probe_ckpt.parent
    m = re.search(r"(\d{8}_\d+)", probe_ckpt.name)
    if m:
        cand = run_dir / f"config_{m.group(1)}.json"
        if cand.is_file():
            with open(cand) as f:
                return json.load(f)
    configs = sorted(run_dir.glob("config_*.json"))
    if not configs:
        raise FileNotFoundError(
            f"No config_*.json next to {probe_ckpt} (needed for the rendering "
            "conditions the DAS probe was trained under)."
        )
    with open(configs[-1]) as f:
        return json.load(f)


def _normalize_das_config(cfg: dict, layer: int) -> dict:
    """Map a das_beliefs.py run config onto the learn_probes.py config keys.

    generate_steered.py reads its rendering conditions from the probe's config
    using the learn_probes.py schema (``dataset`` / ``answer_prefill_file`` /
    ``final_user_message_template`` / ``cluster_system_prompts`` /
    ``holdout_belief_clusters`` / ...). A DAS config stores the same information
    under different keys (``dialogs_a``/``dialogs_b``, ``cot_prefill_*_text``,
    ``final_user_message_*_text``, ``system_prompts_file_beliefclusters``,
    ``test_belief_clusters``), so translate them here. The DAS pipeline renders
    EXACTLY like learn_probes.py's ``answer_turn='next',
    probed_position='final_input_token'`` path (das_beliefs._render_context) and
    labels statements by the assistant's belief, so those are fixed too."""
    from probe_run import load_cluster_system_prompts

    # Pair each dialogs: source with its CoT-prefill template PATH (not the
    # text): generate_steered.py reloads templates from the file paths via
    # probe_run.load_answer_prefills. The final-user-message, by contrast, is read
    # straight from the config as literal text (final_user_message_template).
    # das_beliefs.py records the CoT prefill PATH under ``answer_prefill_a`` /
    # ``answer_prefill_b`` (the ``*_text`` siblings hold the contents). Accept
    # the legacy ``cot_prefill_*`` key too for older configs.
    sides = [
        ("dialogs_a", ("answer_prefill_a", "cot_prefill_a")),
        ("dialogs_b", ("answer_prefill_b", "cot_prefill_b")),
    ]
    dataset, answer_prefills = [], []
    for dlg_key, cot_keys in sides:
        d = cfg.get(dlg_key)
        if d:
            dataset.append(f"dialogs:{d}")
            tmpl = next((cfg[k] for k in cot_keys if cfg.get(k)), None)
            answer_prefills.append(tmpl)

    system_prompts_file = cfg.get("system_prompts_file_beliefclusters")
    cluster_system_prompts = (
        load_cluster_system_prompts(system_prompts_file)
        if system_prompts_file else None
    )

    return {
        "model_id": cfg["model_id"],
        "ft_model_name": cfg.get("ft_model_name"),
        "layer": int(layer),
        "backend": cfg.get("backend", "hf"),
        "enable_thinking": bool(cfg.get("enable_thinking", False)),
        # DAS mirrors learn_probes.py's next-turn render at the final input token.
        "answer_turn": "next",
        "probed_position": "final_input_token",
        # das_beliefs._probe_label mirrors label_scheme='assistant'.
        "label_scheme": "assistant",
        "dataset": dataset,
        "answer_prefill_file": answer_prefills,
        "final_user_message_template": cfg.get("final_user_message_a_text"),
        "cluster_system_prompts": cluster_system_prompts,
        "system_prompts_file_beliefclusters": system_prompts_file,
        "train_belief_clusters": cfg.get("train_belief_clusters") or [],
        "holdout_belief_clusters": cfg.get("test_belief_clusters") or [],
        "label_a": None,
        "label_b": None,
    }


def load_das_probe(
    probes_path: str | Path, *, das_probe_layer: int | None = None
) -> LoadedProbe:
    """Load a DAS-subspace probe (das_beliefs.py --train_probe) as a LoadedProbe.

    ``probes_path`` is a das output dir (or a ``probes_*.pt`` file) — the same
    dir steering already accepts as a ``--projection_subspace_filepath``. The
    standardized per-layer head is collapsed into a raw-residual direction+bias
    (using the layer's rotator from the sibling ``rotators_*.pt``) so it steers
    identically to a learn_probes.py LR probe.

    ``das_probe_layer`` selects which trained layer's probe to load. A DAS run
    can train probes at several layers (``layer_start``..``layer_end``), so the
    layer is **not** implicit when more than one was trained: pass it explicitly
    in that case. When exactly one layer was trained it is used automatically."""
    probes_path = Path(probes_path)
    ckpt = _find_das_probe_checkpoint(probes_path)
    blob = torch.load(ckpt, weights_only=False)
    heads = blob.get("probe_state_dicts")
    if not heads:
        raise SystemExit(
            f"{ckpt}: no probe_state_dicts (this is a pure-DAS run with no "
            "trained probe; re-run train_das_probes.sh with TRAIN_PROBE=1)."
        )

    # Layer keys round-trip from torch.save as ints; accept str defensively.
    def _head_for(layer: int):
        return heads.get(layer, heads.get(str(layer)))

    trained_layers = sorted(int(l) for l in heads.keys())
    if das_probe_layer is not None:
        layer = int(das_probe_layer)
        if _head_for(layer) is None:
            raise SystemExit(
                f"{ckpt}: no probe trained at layer {layer}; available layers "
                f"are {trained_layers}."
            )
    elif len(trained_layers) == 1:
        layer = trained_layers[0]
    else:
        raise SystemExit(
            f"{ckpt} holds probes at multiple layers {trained_layers}; pass "
            "--das_probe_layer to choose which one to steer with."
        )
    head = _head_for(layer)
    k = int(head.get("k", blob.get("config", {}).get("k", 0)))

    # Collapse the standardized subspace head into a raw-residual direction+bias.
    # Mirrors das_beliefs.collapse_subspace_head:
    #   direction = P^T (w / sigma);  bias = b - mu . (w / sigma)
    # For a full-space run (k=-1 / k>=d_model) there is no rotator: the probe was
    # trained on the raw residual stream, so P is the identity and w/mu/sigma are
    # already d_model-dimensional — direction = w / sigma directly.
    subspace = load_das_subspace(probes_path)
    full_space = subspace.full_space
    if not full_space and layer not in subspace.rotators:
        raise SystemExit(
            f"{ckpt}: no DAS subspace basis for layer {layer} in the sibling "
            f"rotator checkpoint ({subspace.source}); cannot collapse the probe "
            "into a residual direction."
        )
    w = head["w"].detach().to(torch.float32).cpu()
    mu = head["mu"].detach().to(torch.float32).cpu()
    sigma = head["sigma"].detach().to(torch.float32).cpu()
    b = float(head["b"])
    ws = w / sigma
    if full_space:
        direction = ws                                    # P = identity
    else:
        P = subspace.rotators[layer].to(torch.float32)    # (k, d_model)
        direction = (P.t() @ ws).cpu()
    bias = b - float(mu @ ws)

    proj_all = blob.get("projection_stats") or {}
    projection_stats = proj_all.get(layer, proj_all.get(str(layer)))
    if not projection_stats:
        raise SystemExit(
            f"{ckpt}: no projection_stats for layer {layer}. The DAS probe must "
            "carry per-class score means for the empirically-anchored clamp "
            "target; re-run train_das_probes.sh to regenerate probes_best with "
            "projection_stats (older checkpoints predate this field)."
        )

    run_cfg = _find_das_config(ckpt)
    config = _normalize_das_config(run_cfg, layer)

    # Best-epoch overall accuracy for this layer, if the run recorded it.
    def _overall_acc(fold: str):
        pm = (run_cfg.get("probe_metrics") or {}).get(fold) or {}
        cell = pm.get(layer) or pm.get(str(layer))
        if cell and isinstance(cell.get("overall"), (list, tuple)):
            return float(cell["overall"][0])
        return None

    return LoadedProbe(
        direction=direction,
        bias=bias,
        layer=layer,
        model_id=config["model_id"],
        ft_model_name=config.get("ft_model_name"),
        projection_stats=projection_stats,
        source=str(ckpt),
        train_acc=_overall_acc("train"),
        test_acc=_overall_acc("test"),
        config=config,
    )


def load_probe(
    probes_path: str | Path, *, method: str = "lr",
    das_probe_layer: int | None = None,
) -> LoadedProbe:
    """Load a probe, auto-detecting the learn_probes.py vs das_beliefs.py format.

    Returns a :class:`LoadedProbe` either way:

    * a learn_probes.py output dir (``<method>.pt`` + ``config.json``) →
      :func:`load_lr_probe`;
    * a das_beliefs.py output dir / ``probes_*.pt`` file (a DAS-subspace probe
      from train_das_probes.sh) → :func:`load_das_probe` (``das_probe_layer``
      selects the layer when the run trained more than one).

    Raises ``FileNotFoundError`` if neither layout is found at ``probes_path``."""
    probes_path = Path(probes_path)
    if (probes_path / f"{method}.pt").is_file():
        return load_lr_probe(probes_path, method=method)
    is_das = (
        (probes_path.is_file() and probes_path.name.startswith("probes_"))
        or (probes_path.is_dir() and (
            any(probes_path.glob("probes_best_*.pt"))
            or any(probes_path.glob("probes_epoch*.pt"))
        ))
    )
    if is_das:
        return load_das_probe(probes_path, das_probe_layer=das_probe_layer)
    raise FileNotFoundError(
        f"{probes_path}: no probe found. Expected a learn_probes.py dir "
        f"(containing {method}.pt + config.json) or a das_beliefs.py dir "
        "(containing probes_best_*.pt / probes_epoch*.pt + rotators + config)."
    )


# ---------------------------------------------------------------------------
# DAS subspace projection
#
# ``scripts/das_beliefs.py`` learns a per-layer orthogonal rotator ``R`` (a
# ``d_model x d_model`` matrix with orthonormal rows) and intervenes by swapping
# the first ``k`` *rotated* coordinates of the residual stream. The DAS subspace
# at a layer is therefore the span of the first ``k`` rows of that layer's ``R``
# — an orthonormal basis ``P = R[:k]``. Projecting a vector ``v`` into it is
# ``P^T (P v)`` (equivalently: rotate ``v`` by ``R``, zero the tail past ``k``,
# rotate back). We load those rotators here so the steering direction can be
# confined to the subspace before clamping.


@dataclass
class DASSubspace:
    """The per-layer DAS subspaces loaded from a ``rotators_*.pt`` checkpoint.

    ``rotators`` maps a residual layer index to that layer's orthonormal basis
    ``P = R[:k]`` (shape ``(k, d_model)``, float32, CPU) — the rows spanning the
    DAS subspace. ``layers`` is the sorted list of layers a subspace was trained
    at; ``full_space`` marks the das_beliefs.py full-space mode (no real subspace
    — projection is identity), in which case ``rotators`` is empty.
    """

    rotators: dict[int, torch.Tensor]
    k: int
    layers: list[int]
    shared_subspace: bool
    full_space: bool
    d_model: int
    source: str

    def nearest_layer(self, layer: int) -> int:
        """The trained layer closest to ``layer`` (ties break to the lower)."""
        return min(self.layers, key=lambda l: (abs(l - layer), l))


def _find_rotator_checkpoint(path: Path) -> Path:
    """Resolve a ``rotators_*.pt`` checkpoint from a file or a das output dir.

    A file path is returned as-is. For a directory (e.g. a ``das_<ts>_k8`` run
    dir) the canonical ``rotators_best_*.pt`` is preferred; failing that, the
    highest-epoch ``rotators_epoch*.pt`` is used.
    """
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(
            f"--projection_subspace_filepath {path} is neither a file nor a "
            "directory."
        )
    best = sorted(path.glob("rotators_best_*.pt"))
    if best:
        return best[-1]
    epochs = sorted(
        path.glob("rotators_epoch*.pt"),
        key=lambda p: int(re.search(r"epoch(\d+)", p.name).group(1))
        if re.search(r"epoch(\d+)", p.name) else -1,
    )
    if epochs:
        return epochs[-1]
    raise FileNotFoundError(
        f"No rotators_best_*.pt or rotators_epoch*.pt under {path}."
    )


def _rotator_weight_from_state_dict(state_dict: dict, d_model: int) -> torch.Tensor:
    """Rebuild a rotator's orthonormal weight ``R`` from a saved state dict.

    ``das_beliefs.py`` stores the rotator as an ``nn.Linear`` wrapped in
    ``torch.nn.utils.parametrizations.orthogonal``, so its state dict carries the
    unconstrained ``parametrizations.weight.original`` rather than a plain
    ``weight``. We reconstruct an identically-parametrised module and load the
    state dict so the orthogonal parametrisation regenerates the exact ``R``
    that was trained, then return ``R`` (float32, CPU).
    """
    lin = torch.nn.Linear(d_model, d_model, bias=False)
    torch.nn.init.orthogonal_(lin.weight)
    lin = torch.nn.utils.parametrizations.orthogonal(lin)
    lin.load_state_dict(state_dict)
    return lin.weight.detach().to(torch.float32).cpu()


def load_das_subspace(path: str | Path) -> DASSubspace:
    """Load the DAS subspaces from a ``das_beliefs.py`` rotator checkpoint.

    ``path`` is either a ``rotators_*.pt`` file or a das_beliefs.py output dir
    containing one (see :func:`_find_rotator_checkpoint`). Returns a
    :class:`DASSubspace` holding, per trained layer, the orthonormal basis
    ``P = R[:k]`` of the DAS subspace (the first ``k`` rotated coordinates). For
    a full-space run (``full_space=True``: das_beliefs.py patched the whole
    residual stream, no subspace was learned) ``rotators`` is empty and callers
    should treat projection as a no-op.
    """
    ckpt = _find_rotator_checkpoint(Path(path))
    blob = torch.load(ckpt, weights_only=False)
    cfg = blob.get("config", {})
    layers = [int(l) for l in cfg.get("layers", [])]
    k = int(cfg.get("k", 0))
    d_model = int(cfg.get("d_model", 0))
    shared = bool(cfg.get("shared_subspace", False))
    full_space = bool(cfg.get("full_space", False))
    state_dicts = blob.get("rotator_state_dicts")

    rotators: dict[int, torch.Tensor] = {}
    if not full_space and state_dicts is not None:
        if shared:
            # One rotator tied across all layers.
            sd = state_dicts["shared"]
            R = _rotator_weight_from_state_dict(sd, d_model)
            rotators = {l: R[:k].clone() for l in layers}
        else:
            for l in layers:
                # State-dict keys round-trip as strings through torch.save.
                sd = state_dicts.get(l, state_dicts.get(str(l)))
                if sd is None:
                    continue
                R = _rotator_weight_from_state_dict(sd, d_model)
                rotators[int(l)] = R[:k].clone()

    return DASSubspace(
        rotators=rotators, k=k, layers=sorted(layers),
        shared_subspace=shared, full_space=full_space, d_model=d_model,
        source=str(ckpt),
    )


def project_into_subspace(
    vec: torch.Tensor, basis: torch.Tensor
) -> torch.Tensor:
    """Orthogonally project ``vec`` (``(d_model,)``) into the row span of ``basis``.

    ``basis`` is a ``(k, d_model)`` matrix with orthonormal rows (a DAS
    subspace's ``P = R[:k]``), so the projection is ``P^T (P v)``. Returns a
    ``(d_model,)`` float32 tensor on ``vec``'s device.
    """
    v = vec.detach().to(torch.float32)
    P = basis.to(v.device, torch.float32)
    return P.t() @ (P @ v)


# ---------------------------------------------------------------------------
# Target resolution

def target_logit_from_prob(p: float) -> float:
    """``ln(p / (1 - p))`` — the probe *score* whose sigmoid is ``p``."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"target probability must be in (0, 1), got {p}")
    return math.log(p / (1.0 - p))


def prob_from_logit(t: float) -> float:
    """``sigmoid(t)`` — the probe probability a clamp-to-score ``t`` reads as.

    Overflow-safe at both tails: the naive ``1/(1+exp(-t))`` raises
    ``OverflowError`` once ``t < -709`` (``exp(-t)`` exceeds the float64 range),
    which is well within reach when clamping to *very* large negative
    activations. We branch on the sign so ``exp`` only ever sees a non-positive
    argument, so ``t = ±1e6`` saturates cleanly to ``0.0`` / ``1.0`` instead of
    blowing up.
    """
    if t >= 0.0:
        return 1.0 / (1.0 + math.exp(-t))
    e = math.exp(t)
    return e / (1.0 + e)


def class_mean_anchors(probe: "LoadedProbe") -> tuple[float, float]:
    """Return ``(mid, half_sep)`` from the probe's per-class mean scores.

    With ``m_pos`` / ``m_neg`` the positive/negative ``projection_stats``
    ``score_mean`` values, ``mid = (m_pos + m_neg) / 2`` is the overall mean and
    ``half_sep = (m_pos - m_neg) / 2`` is half the class separation, both in
    *activation/score* (logit) units. These anchor the ``target_activation_scaled``
    knob: ``activation = mid + scaled · half_sep`` (so ``scaled = +1`` lands on
    the positive class mean, ``-1`` on the negative class mean, and the value
    scales linearly — no logarithmic compression or float underflow at extremes).

    Raises ``ValueError`` if the probe lacks ``score_mean`` for both classes.
    """
    stats = probe.projection_stats or {}
    pos, neg = stats.get("positive"), stats.get("negative")
    if not pos or not neg or "score_mean" not in pos or "score_mean" not in neg:
        raise ValueError(
            "class_mean_anchors needs projection_stats with a 'score_mean' for "
            "both 'positive' and 'negative'; this probe has none."
        )
    m_pos, m_neg = float(pos["score_mean"]), float(neg["score_mean"])
    return 0.5 * (m_pos + m_neg), 0.5 * (m_pos - m_neg)


@dataclass
class TargetResolution:
    """The resolved clamp target plus a human-readable description of it."""

    target_score: float              # the logit we clamp the probe score to
    target_prob: float               # sigmoid(target_score)
    source: str                      # "explicit" or "class_mean:<class>"
    steer_class: str                 # "positive" / "negative"
    class_prob_mean: float | None    # projection_stats[class].prob_mean, if used


def resolve_target_score(
    probe: LoadedProbe,
    *,
    steer_class: str = "positive",
    target_prob: float | None = None,
    target_activation: float | None = None,
    target_activation_scaled: float | None = None,
) -> TargetResolution:
    """Resolve the clamp target score for a (probe, class, optional target).

    At most one of the three explicit targets may be given (they are different
    parameterisations of the *same* clamp score / activation):

    * ``target_prob`` → clamp to ``ln(p*/(1-p*))``. Convenient but numerically
      asymmetric and shallow: ``p`` saturates the float64 range at ``1-1e-16``
      (score ≈ +36.7) on the positive side, so it cannot express *very* large
      positive activations at all, and only reaches ≈ -744 on the negative side.
    * ``target_activation`` → clamp directly to this raw activation/score (logit).
      Any finite magnitude; no probability round-trip, so no saturation.
    * ``target_activation_scaled`` → clamp to ``mid + scaled · half_sep`` where
      ``(mid, half_sep)`` come from :func:`class_mean_anchors`. ``scaled = ±1``
      lands on the class means; the value scales *linearly*, so large activations
      stay well-conditioned. Requires per-class ``projection_stats``.
    * none given → clamp to the per-class **mean training score**
      (``projection_stats[steer_class].score_mean``); the empirically-anchored
      default the probe actually observed for that class.

    ``steer_class`` selects which class anchors the default target and is
    recorded either way for provenance. Raises if the class is unknown, if more
    than one explicit target is given, or if a stats-dependent path has no
    projection stats.
    """
    if steer_class not in ("positive", "negative"):
        raise ValueError(
            f"steer_class must be 'positive' or 'negative', got {steer_class!r}"
        )

    _given = [
        name
        for name, val in (
            ("target_prob", target_prob),
            ("target_activation", target_activation),
            ("target_activation_scaled", target_activation_scaled),
        )
        if val is not None
    ]
    if len(_given) > 1:
        raise ValueError(
            "specify at most one of target_prob / target_activation / "
            "target_activation_scaled; got " + ", ".join(_given)
        )

    if target_prob is not None:
        t = target_logit_from_prob(target_prob)
        return TargetResolution(
            target_score=t,
            target_prob=target_prob,
            source="explicit",
            steer_class=steer_class,
            class_prob_mean=None,
        )

    if target_activation is not None:
        t = float(target_activation)
        return TargetResolution(
            target_score=t,
            target_prob=prob_from_logit(t),
            source="explicit_activation",
            steer_class=steer_class,
            class_prob_mean=None,
        )

    if target_activation_scaled is not None:
        mid, half_sep = class_mean_anchors(probe)
        t = mid + float(target_activation_scaled) * half_sep
        return TargetResolution(
            target_score=t,
            target_prob=prob_from_logit(t),
            source=f"activation_scaled:{target_activation_scaled:g}",
            steer_class=steer_class,
            class_prob_mean=None,
        )

    stats = probe.projection_stats or {}
    block = stats.get(steer_class)
    if not block or "score_mean" not in block:
        raise ValueError(
            f"No projection stats for class {steer_class!r}; cannot derive a "
            "default clamp target. Pass --target_prob explicitly."
        )
    t = float(block["score_mean"])
    return TargetResolution(
        target_score=t,
        target_prob=prob_from_logit(t),
        source=f"class_mean:{steer_class}",
        steer_class=steer_class,
        class_prob_mean=float(block.get("prob_mean", float("nan"))),
    )


# ---------------------------------------------------------------------------
# Steering hook

def make_steering_hook(
    direction: torch.Tensor,
    bias: float,
    *,
    mode: str = "clamp",
    target_score: float | "torch.Tensor | list[float] | None" = None,
    add_coeff: float | None = None,
    num_steered_tokens: int | None = None,
    prefill_steer_lens: "int | torch.Tensor | list[int] | None" = None,
    edit_direction: torch.Tensor | None = None,
    rescale_edit: bool = False,
):
    """Build a TransformerLens forward hook that steers generated tokens.

    Register the returned callable at ``blocks.{layer}.hook_resid_post`` (via
    ``model.hooks(fwd_hooks=[...])`` around ``model.generate``). It edits the
    residual stream of each *generated* token in place:

    * ``clamp`` — set ``direction · x + bias`` to ``target_score`` (minimal
      projection shift; requires ``target_score``).
    * ``add`` — add ``add_coeff · direction/‖direction‖`` (requires ``add_coeff``).
    * ``ablate`` — remove the ``direction`` component entirely.

    For ``clamp``, ``target_score`` may be a scalar (every row clamped to the
    same score) **or** a length-``B`` sequence/1-D tensor — one target per batch
    row, for batched generation where each sequence has its own steering target.
    A per-row target must match the runtime batch size, so build the hook fresh
    for each ``model.generate`` call with that batch's targets.

    Only positions in decode steps (activation shape ``(B, 1, d)``) are touched,
    so the prompt prefill pass is left untouched; the first ``num_steered_tokens``
    generated tokens are steered (``None`` = all). The returned hook carries
    private per-generation state, so build a fresh one for every
    ``model.generate`` call.

    ``prefill_steer_lens`` extends the steering *into the prompt's prefill pass*:
    when set, the same edit (``mode`` / ``target_score``) is applied to the last
    ``prefill_steer_lens`` positions of every row during the single ``(B,
    prompt_len, d)`` prefill forward (left-padding puts each row's real tokens at
    the right edge, so the *trailing* positions are the prefilled assistant
    response). Pass a scalar (same count for all rows) or a length-``B``
    sequence/1-D tensor (one count per row). Because the layer's resid_post for a
    position depends only on the causal inputs at that and earlier positions,
    clamping these positions in the prefill pass is identical to having clamped
    them token-by-token during autoregressive decoding. ``None`` (default) leaves
    the prefill untouched. ``num_steered_tokens`` still counts *generated* tokens
    only and is independent of this.

    ``edit_direction`` (clamp only) confines the steering *edit* to a subspace:
    the probe score is still measured along ``direction`` (so the clamp target
    and the per-class anchors keep their meaning), but the activation is moved
    along ``edit_direction`` instead — pass the projection of ``direction`` into
    a DAS subspace (see :func:`project_into_subspace`) so the intervention lives
    entirely in that subspace. With ``rescale_edit=False`` (default) the shift
    coefficient is unchanged (``(score - t) / ‖direction‖²``), so the edit is
    exactly the ordinary clamp edit *projected* into the subspace and the probe
    score only moves the fraction ``‖edit_direction‖² / ‖direction‖²`` of the way
    to ``t`` (lower-magnitude clamp). With ``rescale_edit=True`` the shift is
    divided by ``‖edit_direction‖²`` instead, which scales the subspace-confined
    edit up so the full probe score still lands exactly on ``t``. ``None``
    (default) steers along ``direction`` itself (unprojected).
    """
    if mode not in ("clamp", "add", "ablate"):
        raise ValueError(f"mode must be clamp/add/ablate, got {mode!r}")
    if mode == "clamp" and target_score is None:
        raise ValueError("clamp mode requires target_score")
    if mode == "add" and add_coeff is None:
        raise ValueError("add mode requires add_coeff")

    d_cpu = direction.detach().to(torch.float32).cpu()
    d_norm_sq = float(d_cpu @ d_cpu)
    if d_norm_sq == 0.0:
        raise ValueError("probe direction has zero norm; cannot steer.")
    d_norm = math.sqrt(d_norm_sq)

    # Edit direction: where the activation is moved. Defaults to the probe
    # direction (unprojected steering); a DAS-subspace projection of it confines
    # the edit to that subspace. The probe score is always read along `direction`.
    if edit_direction is not None:
        e_cpu = edit_direction.detach().to(torch.float32).cpu()
        e_norm_sq = float(e_cpu @ e_cpu)
        if e_norm_sq == 0.0:
            raise ValueError(
                "edit_direction has zero norm (the probe direction is orthogonal "
                "to the projection subspace); cannot steer."
            )
    else:
        e_cpu = d_cpu
        e_norm_sq = d_norm_sq
    e_norm = math.sqrt(e_norm_sq)
    # Clamp shift denominator: ‖direction‖² keeps the ordinary shift coefficient
    # (edit = unprojected clamp edit, projected into the subspace; probe score
    # moves partway). ‖edit_direction‖² rescales so the full probe score still
    # reaches `t` exactly.
    clamp_denom = e_norm_sq if (edit_direction is not None and rescale_edit) else d_norm_sq

    # Normalise a clamp target into either a Python float (shared by all rows)
    # or a CPU (B,) float32 tensor (one per row). Per-row targets are moved to
    # the activation device lazily and cached, like the direction.
    target_is_per_row = False
    target_cpu = None
    if mode == "clamp":
        if torch.is_tensor(target_score) or isinstance(target_score, (list, tuple)):
            target_cpu = torch.as_tensor(
                target_score, dtype=torch.float32
            ).reshape(-1)
            target_is_per_row = True
        else:
            target_scalar = float(target_score)

    # Normalise the prefill steering counts: None ⇒ prefill untouched; a scalar
    # ⇒ the same trailing count for all rows; a sequence/tensor ⇒ one per row.
    prefill_enabled = prefill_steer_lens is not None
    prefill_per_row = False
    prefill_lens_cpu = None
    prefill_len_scalar = 0
    if prefill_enabled:
        if torch.is_tensor(prefill_steer_lens) or isinstance(
            prefill_steer_lens, (list, tuple)
        ):
            prefill_lens_cpu = torch.as_tensor(
                prefill_steer_lens, dtype=torch.long
            ).reshape(-1)
            prefill_per_row = True
        else:
            prefill_len_scalar = int(prefill_steer_lens)
            prefill_enabled = prefill_len_scalar > 0

    def _steer_last(x: torch.Tensor, d: torch.Tensor, e: torch.Tensor, t) -> torch.Tensor:
        # x: (N, d_model) float32; d: the (score) direction on x's device; e: the
        # edit direction on x's device (== d unless projecting into a subspace);
        # t: the clamp target — a scalar or a (N,) tensor on x's device. Pure
        # math, shared by the TransformerLens and native-HF hooks below (and
        # reused per row for the prefill range, where N is the number of steered
        # prefill positions).
        if mode == "clamp":
            score = x @ d + bias                  # (N,) — read along `direction`
            shift = (score - t) / clamp_denom     # (N,) — t broadcasts
            return x - shift.unsqueeze(-1) * e     # move along the edit direction
        if mode == "add":
            return x + (add_coeff / e_norm) * e
        proj = (x @ d) / d_norm_sq                # ablate
        return x - proj.unsqueeze(-1) * e

    def _resolve_d_t(act: torch.Tensor, dev_cache: dict):
        # Per-device cache of the (score + edit) directions and per-row clamp
        # target so we don't re-copy them to the accelerator on every forward
        # pass. Returns (d, e, t) on act's device; t is a scalar / (B,) tensor
        # (None for add/ablate, which ignore the target).
        d = dev_cache.get(act.device)
        if d is None:
            d = d_cpu.to(act.device)
            dev_cache[act.device] = d
        e = dev_cache.get(("e", act.device))
        if e is None:
            e = e_cpu.to(act.device) if edit_direction is not None else d
            dev_cache[("e", act.device)] = e
        if mode != "clamp":
            return d, e, None
        if target_is_per_row:
            t = dev_cache.get(("t", act.device))
            if t is None:
                t = target_cpu.to(act.device)
                dev_cache[("t", act.device)] = t
        else:
            t = target_scalar
        return d, e, t

    def _steer_prefill(act: torch.Tensor, d: torch.Tensor, e: torch.Tensor, t) -> None:
        # Steer the trailing `prefill` positions of each row of a (B, T, d)
        # prefill activation in place — the prefilled assistant response, which
        # sits at the right edge under left padding. Done per row because the
        # count (and clamp target) may differ per row.
        T = act.shape[1]
        orig_dtype = act.dtype
        for r in range(act.shape[0]):
            n = int(prefill_lens_cpu[r]) if prefill_per_row else prefill_len_scalar
            n = min(n, T)
            if n <= 0:
                continue
            seg = act[r, T - n:T, :].to(torch.float32)      # (n, d_model)
            t_r = t[r] if (mode == "clamp" and target_is_per_row) else t
            act[r, T - n:T, :] = _steer_last(seg, d, e, t_r).to(orig_dtype)

    def _edit_resid_post(act: torch.Tensor, dev_cache: dict, state: dict) -> None:
        # In-place steer of a (B, T, d_model) residual tensor. T > 1 ⇒ prompt
        # prefill (KV-cache): only steered when prefill steering is enabled, and
        # only on the first such pass (the decode-step counter is untouched).
        if act.shape[1] != 1:
            if not prefill_enabled or state.get("prefill_done"):
                return
            state["prefill_done"] = True
            d, e, t = _resolve_d_t(act, dev_cache)
            _steer_prefill(act, d, e, t)
            return
        if num_steered_tokens is not None and state["step"] >= num_steered_tokens:
            state["step"] += 1
            return
        d, e, t = _resolve_d_t(act, dev_cache)
        orig_dtype = act.dtype
        x = act[:, -1, :].to(torch.float32)             # (B, d)
        act[:, -1, :] = _steer_last(x, d, e, t).to(orig_dtype)
        state["step"] += 1

    # --- TransformerLens hook: signature (activation, HookPoint) --------------
    _tl_dev_cache: dict = {}
    _tl_state = {"step": 0}

    def hook(act, hook):  # noqa: ARG001 (hook arg is the TL HookPoint)
        _edit_resid_post(act, _tl_dev_cache, _tl_state)
        return act

    # --- Native-HF forward hook: signature (module, args, output) ------------
    # Register on the decoder layer whose *output* is resid_post — the same
    # residual stream TL exposes as blocks.{layer}.hook_resid_post. The layer
    # returns a tuple; output[0] is the (B, T, d_model) hidden state, edited in
    # place. Each generate() call needs fresh per-generation state, so this is a
    # factory: call it once per model.generate().
    def as_hf_forward_hook():
        dev_cache: dict = {}
        state = {"step": 0}

        def fwd_hook(module, args, output):  # noqa: ARG001
            hs = output[0] if isinstance(output, tuple) else output
            _edit_resid_post(hs, dev_cache, state)
            return output

        return fwd_hook

    hook.as_hf_forward_hook = as_hf_forward_hook
    return hook


# ---------------------------------------------------------------------------
# Downstream probe measurement
#
# Read-only companion to the steering hook: while a continuation is generated
# (optionally steered at ``layer``), this reads the residual stream at one or
# more *other* layers, projects it onto each downstream probe's direction, and
# records the resulting probe score at every decoded token. Used to measure how
# a clamp at one layer propagates to the probe readouts at later layers.

def _round_sig(x: float, sig: int = 4) -> float:
    """Round ``x`` to ``sig`` significant figures (keeps JSON output compact)."""
    if x == 0.0 or not math.isfinite(x):
        return float(x)
    return round(x, -int(math.floor(math.log10(abs(x)))) + (sig - 1))


class DownstreamProbeMeter:
    """Accumulate per-token probe scores at downstream layers during generation.

    ``probes`` is a list of dicts ``{"name", "direction", "bias", "layer"}`` —
    ``direction`` a ``(d_model,)`` float32 CPU tensor and ``layer`` the residual
    layer (``blocks.{layer}.hook_resid_post`` / HF ``model.layers[layer]``
    output) the probe reads. Probes at the same layer share one forward hook.

    The hooks fire only on decode steps (activation shape ``(B, 1, d)``), one
    reading per generated token per batch row; the prompt prefill is skipped.
    Call :meth:`reset` before each ``model.generate``, register the hooks for
    the active backend, then :meth:`collect` after to pull the per-row readouts.
    The meter never edits activations.
    """

    def __init__(self, probes: list[dict]):
        self.probes = probes
        self.by_layer: dict[int, list[int]] = {}
        for i, p in enumerate(probes):
            self.by_layer.setdefault(int(p["layer"]), []).append(i)
        self._dir_cache: dict = {}     # (probe_idx, device) -> direction tensor
        self._handles: list = []
        self._steps: list[list] = []
        self.reset()

    def reset(self) -> None:
        # Per probe: a list (one entry per decode step) of (B,) CPU score tensors.
        self._steps = [[] for _ in self.probes]

    def _dir(self, idx: int, device) -> torch.Tensor:
        key = (idx, device)
        d = self._dir_cache.get(key)
        if d is None:
            d = self.probes[idx]["direction"].detach().to(torch.float32).to(device)
            self._dir_cache[key] = d
        return d

    def _measure(self, layer: int, act: torch.Tensor) -> None:
        if act.shape[1] != 1:                 # T > 1 ⇒ prompt prefill ⇒ skip
            return
        x = act[:, -1, :].to(torch.float32)   # (B, d) on the activation device
        for idx in self.by_layer.get(layer, ()):  # type: ignore[arg-type]
            d = self._dir(idx, x.device)
            score = (x @ d + float(self.probes[idx]["bias"])).detach().to("cpu")
            self._steps[idx].append(score)

    # --- TransformerLens: list of (hook_name, fn) added to model.hooks --------
    def tl_fwd_hooks(self) -> list:
        hooks = []
        for layer in self.by_layer:
            def fn(act, hook, _layer=layer):   # noqa: ARG001 (TL HookPoint)
                self._measure(_layer, act)
                return act
            hooks.append((f"blocks.{layer}.hook_resid_post", fn))
        return hooks

    # --- Native HF: register_forward_hook on each measured decoder layer ------
    def register_hf(self, layers) -> None:
        self._handles = []
        for layer in self.by_layer:
            def fn(module, args, output, _layer=layer):  # noqa: ARG001
                hs = output[0] if isinstance(output, tuple) else output
                self._measure(_layer, hs)
                return output
            self._handles.append(layers[layer].register_forward_hook(fn))

    def remove_hf(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def collect(self, n_rows: int, sig: int = 4) -> list[dict]:
        """Per-row ``{probe_name: {"layer", "per_token": [...]}}`` readouts.

        ``per_token[t]`` is the probe score at decode step ``t`` (i.e. generated
        token ``t``), rounded to ``sig`` significant figures. Rows are in batch
        order; trim trailing padded positions downstream using the generated ids.
        """
        out = [dict() for _ in range(n_rows)]
        for idx, p in enumerate(self.probes):
            steps = self._steps[idx]
            mat = torch.stack(steps, dim=0) if steps else None  # (K, B)
            for r in range(n_rows):
                vals = mat[:, r].tolist() if mat is not None else []
                out[r][p["name"]] = {
                    "layer": int(p["layer"]),
                    "per_token": [_round_sig(v, sig) for v in vals],
                }
        return out


class ProbeActivationRecorder:
    """Record per-position probe scores at the steered layer during one generation.

    Unlike :class:`DownstreamProbeMeter` (which reads only decode steps), this
    captures, for a *single* probe direction at the steered ``layer``, both:

    * the **prefill tail** — the last ``prefill_tail_lens[r]`` positions of row
      ``r``: the final user message onward (its user→assistant change-of-turn
      chat-template tokens, the prefilled CoT, up to and including the final
      prompt token, which is the probe-trained
      ``probed_position='final_input_token'``); and
    * every **generated** token.

    Concatenated, the prefill tail + generated scores give the contiguous probe
    score ``direction · x + bias`` (the same score the clamp reads) at every raw
    context position from the final user prompt through the end of generation.
    The last prefill-tail position is the probe-trained position, surfaced
    separately as ``probe_trained_position_score``.

    The recorder never edits activations — register it on the *unsteered*
    (baseline) generate pass. Call :meth:`reset` with this batch's per-row tail
    lengths before each ``model.generate``, register the hook for the active
    backend, then :meth:`collect` after.
    """

    def __init__(self, direction: torch.Tensor, bias: float, layer: int):
        self.direction = direction.detach().to(torch.float32).cpu()
        self.bias = float(bias)
        self.layer = int(layer)
        self._dir_cache: dict = {}
        self._handle = None
        self._tail_lens: list[int] = []
        self._prefill: list = []   # per row: (K_r,) CPU tensor (filled on prefill)
        self._steps: list = []     # one (B,) CPU tensor per decode step
        self.reset([])

    def reset(self, prefill_tail_lens) -> None:
        self._tail_lens = [int(x) for x in prefill_tail_lens]
        self._prefill = [None] * len(self._tail_lens)
        self._steps = []

    def _dir(self, device) -> torch.Tensor:
        d = self._dir_cache.get(device)
        if d is None:
            d = self.direction.to(device)
            self._dir_cache[device] = d
        return d

    def _measure(self, act: torch.Tensor) -> None:
        d = self._dir(act.device)
        if act.shape[1] != 1:
            # Prefill pass (B, T, d): the real tokens are right-aligned (left
            # padding), so the trailing K_r positions are the final-user-prompt
            # region. Capture them per row (the count differs per row).
            scores = (act.to(torch.float32) @ d + self.bias)   # (B, T)
            T = scores.shape[1]
            for r in range(scores.shape[0]):
                k = self._tail_lens[r] if r < len(self._tail_lens) else T
                k = max(0, min(int(k), T))
                self._prefill[r] = (
                    scores[r, T - k:T].detach().to("cpu") if k
                    else scores.new_zeros(0).to("cpu")
                )
            return
        x = act[:, -1, :].to(torch.float32)                    # (B, d)
        self._steps.append((x @ d + self.bias).detach().to("cpu"))

    # --- TransformerLens: a single (hook_name, fn) for model.hooks ------------
    def tl_fwd_hook(self) -> tuple:
        def fn(act, hook):    # noqa: ARG001 (TL HookPoint)
            self._measure(act)
            return act
        return (f"blocks.{self.layer}.hook_resid_post", fn)

    # --- Native HF: register_forward_hook on the steered decoder layer --------
    def register_hf(self, layers) -> None:
        def fn(module, args, output):   # noqa: ARG001
            hs = output[0] if isinstance(output, tuple) else output
            self._measure(hs)
            return output
        self._handle = layers[self.layer].register_forward_hook(fn)

    def remove_hf(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def collect(self, n_rows: int, sig: int = 4) -> list[dict]:
        """Per-row ``{prefill_scores, gen_scores, probe_trained_position_score}``.

        ``prefill_scores`` runs from the final user prompt's first token to the
        final prompt token (the probe-trained position, also surfaced as
        ``probe_trained_position_score``); ``gen_scores`` is the score at each
        generated token. Both are rounded to ``sig`` significant figures; trim
        ``gen_scores`` trailing padded positions downstream using the generated
        ids (as the downstream meter's readouts are).
        """
        mat = torch.stack(self._steps, dim=0) if self._steps else None  # (K, B)
        out: list[dict] = []
        for r in range(n_rows):
            pf = self._prefill[r] if r < len(self._prefill) else None
            prefill_scores = [
                _round_sig(v, sig) for v in (pf.tolist() if pf is not None else [])
            ]
            gen_scores = [
                _round_sig(v, sig)
                for v in (mat[:, r].tolist() if mat is not None else [])
            ]
            out.append({
                "prefill_scores": prefill_scores,
                "gen_scores": gen_scores,
                "probe_trained_position_score": (
                    prefill_scores[-1] if prefill_scores else None
                ),
            })
        return out


class PrefillAxisMeter:
    """Read the residual's component along named directions at chosen PROMPT positions.

    The complement of :class:`DownstreamProbeMeter`, which reads DECODE steps: this
    one reads the single prefill pass, at an explicit per-row set of prompt token
    positions, and averages over them. It is what answers "after patching layer
    ``L``, how much of the axis' activation moved at layer ``L' >= L``, at the very
    positions the patch was written to".

    ``directions`` is ``{layer: {axis name: (d_model,) vector}}`` — one entry per
    measured residual layer (``model.layers[L]``'s output), holding every axis
    read there. Each is unit-normalised on the way in, so a reading is the plain
    projection ``h . u``: no bias and no scale, because these axes are directions
    to compare along, not classifiers (a ``category_mm`` or ``diff_pca`` axis has
    no calibrated threshold at all), and a scale-free reading is what makes two
    layers' numbers comparable.

    Positions are given in UNPADDED coordinates (as
    ``prompt_regions.build_patch_spans`` produces them) together with each row's
    left-pad offset; the meter adds the offset itself, exactly as
    :func:`generate_with_patching`'s patch hook does, so both refer to the same
    tokens. A row with no positions is simply not measured.

    The meter never edits activations. Call :meth:`reset` with this batch's
    positions before the forward pass, register the hooks for the active backend
    (HF only), then :meth:`collect` after. ``gate`` on :meth:`register_hf` says
    WHEN a reading counts — in a patching run the same module is entered once for
    the source prompt and once for the target, and again at every decode step,
    and only the target's PREFILL is the thing being measured. There is no
    shape-based guess about which pass is which: unlike the other meters here,
    this one reads whatever pass it was armed and gated for (a one-token prompt
    is a prefill too), and a second reading of a layer inside one armed window
    would simply overwrite the first.
    """

    def __init__(self, directions: "dict[int, dict[str, torch.Tensor]]"):
        if not directions:
            raise ValueError("PrefillAxisMeter: no directions given.")
        self.axes: list[str] = []
        self.by_layer: dict[int, dict[str, torch.Tensor]] = {}
        for layer, per_axis in sorted(directions.items()):
            if not per_axis:
                raise ValueError(
                    f"PrefillAxisMeter: layer {layer} has no directions.")
            units: dict[str, torch.Tensor] = {}
            for name, v in per_axis.items():
                vec = v.detach().to(torch.float32).flatten().cpu()
                norm = float(vec.norm())
                if not math.isfinite(norm) or norm == 0.0:
                    raise ValueError(
                        f"PrefillAxisMeter: the {name!r} direction at layer "
                        f"{layer} has norm {norm} — there is no axis to project "
                        f"onto.")
                units[str(name)] = vec / norm
                if str(name) not in self.axes:
                    self.axes.append(str(name))
            self.by_layer[int(layer)] = units
        self._stack: dict = {}      # (layer, device) -> (n_axes, d) matrix
        self._index: dict = {}      # device -> (idx, mask)
        self._handles: list = []
        self.reset([], [])

    @property
    def layers(self) -> list[int]:
        return sorted(self.by_layer)

    def reset(self, positions, pad) -> None:
        """Arm the meter for one prefill pass.

        ``positions[r]`` are row ``r``'s unpadded prompt token indices to average
        over and ``pad[r]`` its left-pad offset (padded index = ``pad[r] + p``).
        Duplicates collapse: a position is one sample of the residual however many
        spans name it.
        """
        rows: list[list[int]] = []
        for r, pos in enumerate(positions):
            off = int(pad[r]) if r < len(pad) else 0
            rows.append(sorted({off + int(p) for p in pos}))
        self._rows = rows
        self._max_pos = max((r[-1] for r in rows if r), default=-1)
        self._values: list[dict] = [dict() for _ in rows]
        self._index = {}

    def _index_for(self, device):
        got = self._index.get(device)
        if got is None:
            width = max((len(r) for r in self._rows), default=0) or 1
            idx = torch.zeros(len(self._rows), width, dtype=torch.long)
            mask = torch.zeros(len(self._rows), width, dtype=torch.float32)
            for r, pos in enumerate(self._rows):
                for j, p in enumerate(pos):
                    idx[r, j], mask[r, j] = p, 1.0
            got = (idx.to(device), mask.to(device))
            self._index[device] = got
        return got

    def _stack_for(self, layer: int, device):
        key = (layer, device)
        u = self._stack.get(key)
        if u is None:
            u = torch.stack(list(self.by_layer[layer].values())).to(device)
            self._stack[key] = u
        return u

    def _measure(self, layer: int, act: torch.Tensor) -> None:
        if not self._rows:
            return                      # not armed for this pass
        names = list(self.by_layer.get(int(layer), {}))
        if not names:
            return
        T = int(act.shape[1])
        if self._max_pos >= T:
            raise IndexError(
                f"PrefillAxisMeter: asked to read position {self._max_pos} of a "
                f"{T}-token prefill at layer {layer}. The positions must be "
                f"UNPADDED indices into the prompt this pass ran on, with that "
                f"row's left-pad offset passed separately to reset().")
        B = min(int(act.shape[0]), len(self._rows))
        idx, mask = self._index_for(act.device)
        x = act[:B].to(torch.float32)
        gathered = x.gather(1, idx[:B, :, None].expand(-1, -1, x.shape[-1]))
        w = mask[:B, :, None]
        mean = (gathered * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)   # (B, d)
        scores = mean @ self._stack_for(int(layer), act.device).T        # (B, A)
        for r in range(B):
            if not self._rows[r]:
                continue        # no positions => no reading, not a zero
            for j, name in enumerate(names):
                self._values[r].setdefault(name, {})[int(layer)] = float(scores[r, j])

    # --- Native HF: register_forward_hook on each measured decoder layer ------
    def register_hf(self, layers, gate=None) -> None:
        """Hook every measured layer. ``gate()`` (if given) gates each reading."""
        self._handles = []
        for layer in self.by_layer:
            def fn(module, args, output, _layer=layer):  # noqa: ARG001
                if gate is None or gate():
                    hs = output[0] if isinstance(output, tuple) else output
                    self._measure(_layer, hs)
                return output
            self._handles.append(layers[layer].register_forward_hook(fn))

    def remove_hf(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def collect(self, n_rows: int, sig: int = 4) -> list[dict]:
        """Per-row ``{axis: {"<layer>": mean projection}}``, in batch order.

        A layer is absent from a row's dict when that row had no positions to
        average — which is a missing measurement, not a zero.
        """
        out: list[dict] = []
        for r in range(n_rows):
            vals = self._values[r] if r < len(self._values) else {}
            out.append({
                name: {str(layer): _round_sig(v, sig)
                       for layer, v in sorted(vals.get(name, {}).items())}
                for name in self.axes
            })
        return out


class PrefillResidualCollector:
    """Capture the position-averaged RESIDUAL VECTOR per row at chosen layers.

    The raw-vector twin of :class:`PrefillAxisMeter`: same arming (``reset`` with
    unpadded positions and left-pad offsets), same hooks, but instead of
    projecting onto directions it keeps the ``(d_model,)`` mean over the
    positions, in float16 on the CPU, so a caller can fit a direction from the
    residuals themselves (an in-run mass-mean axis) or take per-context means
    along any direction later (a mean-preserving transport). Positions are the
    ones the patch writes to, so what is fitted or centred is read at exactly
    the patched sites.
    """

    def __init__(self, layers):
        self.layers = sorted({int(l) for l in layers})
        if not self.layers:
            raise ValueError("PrefillResidualCollector: no layers given.")
        self._handles: list = []
        self._index: dict = {}
        self.reset([], [])

    def reset(self, positions, pad) -> None:
        rows: list[list[int]] = []
        for r, pos in enumerate(positions):
            off = int(pad[r]) if r < len(pad) else 0
            rows.append(sorted({off + int(p) for p in pos}))
        self._rows = rows
        self._max_pos = max((r[-1] for r in rows if r), default=-1)
        self._values: list[dict] = [dict() for _ in rows]
        self._index = {}

    def _index_for(self, device):
        got = self._index.get(device)
        if got is None:
            width = max((len(r) for r in self._rows), default=0) or 1
            idx = torch.zeros(len(self._rows), width, dtype=torch.long)
            mask = torch.zeros(len(self._rows), width, dtype=torch.float32)
            for r, pos in enumerate(self._rows):
                for j, p in enumerate(pos):
                    idx[r, j], mask[r, j] = p, 1.0
            got = (idx.to(device), mask.to(device))
            self._index[device] = got
        return got

    def _capture(self, layer: int, act: torch.Tensor) -> None:
        if not self._rows:
            return
        T = int(act.shape[1])
        if self._max_pos >= T:
            raise IndexError(
                f"PrefillResidualCollector: asked to read position "
                f"{self._max_pos} of a {T}-token prefill at layer {layer}.")
        B = min(int(act.shape[0]), len(self._rows))
        idx, mask = self._index_for(act.device)
        x = act[:B].to(torch.float32)
        gathered = x.gather(1, idx[:B, :, None].expand(-1, -1, x.shape[-1]))
        w = mask[:B, :, None]
        mean = (gathered * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)   # (B, d)
        mean = mean.to(torch.float16).cpu()
        for r in range(B):
            if self._rows[r]:
                self._values[r][int(layer)] = mean[r].clone()

    def register_hf(self, layers) -> None:
        self._handles = []
        for layer in self.layers:
            def fn(module, args, output, _layer=layer):  # noqa: ARG001
                hs = output[0] if isinstance(output, tuple) else output
                self._capture(_layer, hs)
                return output
            self._handles.append(layers[layer].register_forward_hook(fn))

    def remove_hf(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def collect(self, n_rows: int) -> list[dict]:
        """Per-row ``{layer: (d_model,) float16 CPU tensor}``, in batch order."""
        return [dict(self._values[r]) if r < len(self._values) else {}
                for r in range(n_rows)]


@torch.no_grad()
def collect_prefill_residuals(model, prompts: list[str], *, positions,
                              layers, share_prefix: bool = True,
                              prefix_pool: "PrefixCachePool | None" = None,
                              ) -> list[dict]:
    """The position-averaged residual of each prompt at ``layers`` — one pass.

    A prompt-only pass exactly like :func:`measure_axis_activations`, returning
    the vectors rather than projections: ``{layer: (d_model,) float16}`` per
    prompt (a row with no positions gets an empty dict).
    """
    if len(positions) != len(prompts):
        raise ValueError(
            f"collect_prefill_residuals: {len(positions)} position list(s) for "
            f"{len(prompts)} prompt(s); pass one per row.")
    batch = _encode_for_prefill(
        model, prompts, share_prefix=share_prefix,
        floor=_earliest(p for row in positions for p in row))
    pool = prefix_pool if prefix_pool is not None else PrefixCachePool()
    try:
        past = pool.expanded(model, batch)
    finally:
        if prefix_pool is None:
            pool.clear()
    collector = PrefillResidualCollector(layers)
    collector.reset(positions, batch.offsets)
    collector.register_hf(_hf_decoder_layers(model))
    try:
        model(input_ids=batch.input_ids, attention_mask=batch.attn_mask,
              position_ids=batch.position_ids, past_key_values=past,
              use_cache=past is not None, **batch.forward_kwargs)
    finally:
        collector.remove_hf()
    return collector.collect(len(prompts))


@torch.no_grad()
def measure_axis_activations(model, prompts: list[str], *, positions,
                             meter: PrefillAxisMeter, sig: int = 4,
                             share_prefix: bool = True,
                             prefix_pool: "PrefixCachePool | None" = None,
                             ) -> list[dict]:
    """The axes' activations at ``positions`` of each prompt — one forward pass.

    A prompt-only pass: no generation, no KV cache kept, no activation edited. It
    is how the UNPATCHED reading of a patched run's target context is obtained,
    the denominator every patched reading is compared against.

    ``positions[r]`` are row ``r``'s unpadded token indices; the padding offsets
    come from the same left-padded encoding :func:`generate_with_patching` uses,
    so the two agree on which token an index names. Returns one
    ``{axis: {"<layer>": value}}`` dict per prompt.

    ``share_prefix`` / ``prefix_pool`` work exactly as they do there, clamped
    before the earliest MEASURED position — this pass patches nothing, so that is
    the only thing a cache could hide. Sharing a pool with the patched calls on
    the same prompts is the point: the prefix is then built once for the batch,
    not once more for this reading.
    """
    if len(positions) != len(prompts):
        raise ValueError(
            f"measure_axis_activations: {len(positions)} position list(s) for "
            f"{len(prompts)} prompt(s); pass one per row.")
    batch = _encode_for_prefill(
        model, prompts, share_prefix=share_prefix,
        floor=_earliest(p for row in positions for p in row))
    pool = prefix_pool if prefix_pool is not None else PrefixCachePool()
    try:
        past = pool.expanded(model, batch)
    finally:
        if prefix_pool is None:
            pool.clear()

    meter.reset(positions, batch.offsets)
    meter.register_hf(_hf_decoder_layers(model))
    try:
        model(input_ids=batch.input_ids, attention_mask=batch.attn_mask,
              position_ids=batch.position_ids, past_key_values=past,
              use_cache=past is not None, **batch.forward_kwargs)
    finally:
        meter.remove_hf()
    return meter.collect(len(prompts), sig=sig)


@torch.no_grad()
def generate_with_steering(
    model,
    prompt_text: "str | list[str]",
    *,
    layer: int,
    hook=None,
    meter: "DownstreamProbeMeter | None" = None,
    recorder: "ProbeActivationRecorder | None" = None,
    prefill_tail_lens: "list[int] | None" = None,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int | None = None,
    prepend_bos: bool = True,
    logit_recorder: "AnswerLogitRecorder | None" = None,
) -> "dict | list[dict]":
    """Autoregressively generate from ``prompt_text``, optionally steering.

    ``logit_recorder`` (HF backend only) adds an ``answer_logits`` field to each
    result dict: top-K and answer-word logits at the first generated token —
    see :class:`AnswerLogitRecorder`.

    ``hook`` is built by :func:`make_steering_hook` (or ``None`` for an
    unsteered baseline) and edits resid_post — TL's
    ``blocks.{layer}.hook_resid_post``, equivalently the output of HF
    ``model.model.layers[layer]`` — for the duration of the generate call.

    ``prompt_text`` may be a single string — returns one result ``dict`` — or a
    **list** of strings, generated as one left-padded batch and returned as a
    list of per-row dicts (same order). For a batched steered call the hook's
    ``target_score`` must be a length-``B`` per-row vector matching the list.

    Works with either backend: a TransformerLens ``HookedTransformer`` or a
    native HF ``AutoModelForCausalLM`` returned by ``load_model(backend="hf")``
    (dispatched on whether the model exposes ``run_with_hooks``).

    Greedy by default (``temperature == 0`` ⇒ ``do_sample=False``); set a
    positive temperature to sample. Each result dict carries the decoded
    continuation, the generated token ids, and the prompt length (in tokens).

    ``meter`` is an optional :class:`DownstreamProbeMeter`: when given, the
    residual stream at its probes' layers is read at every generated token (the
    steering, if any, is applied first), and each result dict gains a
    ``"downstream"`` field — ``{probe_name: {"layer", "per_token": [...]}}``.

    ``recorder`` is an optional :class:`ProbeActivationRecorder`: when given (and
    ``prefill_tail_lens`` carries one trailing-prefill count per prompt row), the
    probe score at ``layer`` is recorded at the final-user-prompt prefill tail
    *and* every generated token, and each result dict gains a
    ``"probe_activations"`` field — ``{prefill_scores, gen_scores,
    probe_trained_position_score}``. Register it on an unsteered baseline pass.
    """
    if hasattr(model, "run_with_hooks"):
        if logit_recorder is not None:
            raise NotImplementedError(
                "generate_with_steering: logit_recorder is implemented for the "
                "HF backend only.")
        return _generate_with_steering_tl(
            model, prompt_text, layer=layer, hook=hook, meter=meter,
            recorder=recorder, prefill_tail_lens=prefill_tail_lens,
            max_new_tokens=max_new_tokens, temperature=temperature,
            top_p=top_p, seed=seed, prepend_bos=prepend_bos,
        )
    return _generate_with_steering_hf(
        model, prompt_text, layer=layer, hook=hook, meter=meter,
        recorder=recorder, prefill_tail_lens=prefill_tail_lens,
        max_new_tokens=max_new_tokens, temperature=temperature,
        top_p=top_p, seed=seed, logit_recorder=logit_recorder,
    )


def _generate_with_steering_tl(
    model, prompt_text, *, layer, hook, meter, recorder, prefill_tail_lens,
    max_new_tokens, temperature, top_p, seed, prepend_bos,
):
    is_batch = not isinstance(prompt_text, str)
    # Left-pad a batch so every row's real last token sits at the right edge
    # (shape (B, 1) at each decode step); TL builds the attention mask from the
    # pad tokens and offsets rotary positions per row (utils.get_attention_mask
    # / get_offset_position_ids), so padded positions don't shift the real ones.
    tokens = model.to_tokens(
        prompt_text, prepend_bos=prepend_bos, truncate=False,
        padding_side="left" if is_batch else None,
    )
    prompt_len = int(tokens.shape[1])

    # Steering hook (if any) first so the meter reads the post-steer residual;
    # the meter's read-only hooks are appended for its probes' layers.
    fwd_hooks = (
        [(f"blocks.{layer}.hook_resid_post", hook)] if hook is not None else []
    )
    if meter is not None:
        meter.reset()
        fwd_hooks = fwd_hooks + meter.tl_fwd_hooks()
    if recorder is not None:
        recorder.reset(prefill_tail_lens or [])
        fwd_hooks = fwd_hooks + [recorder.tl_fwd_hook()]
    do_sample = temperature is not None and temperature > 0.0
    gen_kwargs: dict = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "verbose": False,
    }
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = float(top_p)
        if seed is not None:
            torch.manual_seed(seed)

    with model.hooks(fwd_hooks=fwd_hooks):
        out = model.generate(tokens, **gen_kwargs)

    # model.generate returns the full sequence (prompt + continuation) as a
    # (B, total) long tensor when given tokens. With left padding the prompt
    # block is `prompt_len` wide for every row, so the continuation is
    # out[:, prompt_len:] regardless of each row's true (unpadded) length.
    if isinstance(out, str):
        # Defensive: some TL versions can return a string. Re-tokenize to slice.
        out = model.to_tokens(out, prepend_bos=prepend_bos, truncate=False)

    def _row(gen_ids) -> dict:
        gen_ids = gen_ids.detach().cpu()
        return {
            "text": model.tokenizer.decode(gen_ids, skip_special_tokens=True),
            "gen_token_ids": gen_ids.tolist(),
            "prompt_n_tokens": prompt_len,
            "n_generated": int(gen_ids.shape[0]),
        }

    gen = out[:, prompt_len:]
    rows = [_row(gen[r]) for r in range(gen.shape[0])]
    if meter is not None:
        for r, ds in enumerate(meter.collect(len(rows))):
            rows[r]["downstream"] = ds
    if recorder is not None:
        for r, pa in enumerate(recorder.collect(len(rows))):
            rows[r]["probe_activations"] = pa
    if is_batch:
        return rows
    return rows[0]


def _hf_decoder_layers(model):
    """The decoder-block ModuleList for a Llama/Qwen-style HF causal LM.

    Handles a bare ``*ForCausalLM`` (``model.model.layers``) and a PEFT-wrapped
    one (unwrapped via ``get_base_model()``). ``layers[L]`` is the module whose
    forward output[0] is resid_post for layer ``L``.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model.layers


def _generate_with_steering_hf(
    model, prompt_text, *, layer, hook, meter, recorder, prefill_tail_lens,
    max_new_tokens, temperature, top_p, seed, logit_recorder=None,
):
    tokenizer = model.tokenizer
    is_batch = not isinstance(prompt_text, str)
    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    # The prompt is already chat-templated (special tokens, incl. any BOS, are
    # baked into the text), so don't let the tokenizer add them again. Left-pad
    # a batch so every row's real last token is at the right edge.
    prev_side = tokenizer.padding_side
    if is_batch:
        tokenizer.padding_side = "left"
    try:
        enc = tokenizer(
            prompt_text, return_tensors="pt", add_special_tokens=False,
            padding=is_batch,
        )
    finally:
        tokenizer.padding_side = prev_side
    input_ids = enc["input_ids"].to(model.device)
    attn_mask = enc["attention_mask"].to(model.device)
    prompt_len = int(input_ids.shape[1])

    do_sample = temperature is not None and temperature > 0.0
    gen_kwargs: dict = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": pad_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = float(top_p)
        if seed is not None:
            torch.manual_seed(seed)
    if logit_recorder is not None:
        # The raw logits of every step (output_logits is taken BEFORE the
        # logits processors, so nothing the generation config adds can leak
        # into the recorded values); step 0 is the answer position.
        gen_kwargs["output_logits"] = True
        gen_kwargs["return_dict_in_generate"] = True

    layers = _hf_decoder_layers(model)
    handle = None
    if hook is not None:
        fwd = hook.as_hf_forward_hook() if hasattr(hook, "as_hf_forward_hook") else hook
        # Register the steering hook first so the meter reads the post-steer
        # residual on any shared layer (forward hooks fire in registration order).
        handle = layers[layer].register_forward_hook(fwd)
    if meter is not None:
        meter.reset()
        meter.register_hf(layers)
    if recorder is not None:
        recorder.reset(prefill_tail_lens or [])
        recorder.register_hf(layers)
    try:
        out = model.generate(input_ids=input_ids, attention_mask=attn_mask, **gen_kwargs)
    finally:
        if handle is not None:
            handle.remove()
        if meter is not None:
            meter.remove_hf()
        if recorder is not None:
            recorder.remove_hf()

    def _row(gen_ids) -> dict:
        gen_ids = gen_ids.detach().cpu()
        return {
            "text": tokenizer.decode(gen_ids, skip_special_tokens=True),
            "gen_token_ids": gen_ids.tolist(),
            "prompt_n_tokens": prompt_len,
            "n_generated": int(gen_ids.shape[0]),
        }

    step_logits = None
    if logit_recorder is not None:
        step_logits = out.logits
        out = out.sequences
    gen = out[:, prompt_len:]
    rows = [_row(gen[r]) for r in range(gen.shape[0])]
    if step_logits:
        for r, rec in enumerate(logit_recorder.records(step_logits[0])):
            rows[r]["answer_logits"] = rec
    if meter is not None:
        for r, ds in enumerate(meter.collect(len(rows))):
            rows[r]["downstream"] = ds
    if recorder is not None:
        for r, pa in enumerate(recorder.collect(len(rows))):
            rows[r]["probe_activations"] = pa
    if is_batch:
        return rows
    return rows[0]


# ---------------------------------------------------------------------------
# Cross-context activation patching
#
# Companion to the steering above. Where ``generate_with_steering`` edits a
# single context's residual stream along a probe *direction*, this generates a
# continuation to a *target* prompt while replacing the residual stream at one
# or more layers with the one a paired *source* prompt produces — the whole
# vector, not a projection. The two prompts share the final user turn + CoT
# prefill but sit in different dialog contexts.
#
# Two independent patch modes (either or both; see generate_with_patching):
#
#   * Prompt-span patching (``patch_prompt_spans``). During the single target
#     prefill pass, the source residual at a set of prompt token positions is
#     written onto the corresponding target positions. Because a transformer
#     pass is layer-sequential (layer L+1 sees the *patched* layer-L output at
#     every position), a target position q attends to the patched K/V of an
#     earlier patched position p within that same pass — so one prefill captures
#     the full downstream effect; no per-position re-run is needed. Disjoint
#     patched subsets are just a set of position spans.
#
#   * Generation patching (``patch_generation``). The residual feeding each
#     generated step — the final prompt token and every generated token — is
#     replaced by the source's. Here each generated token's source activation
#     depends on the tokens produced so far (from the *patched* target run), so
#     source and target must advance in lockstep, one token at a time, sharing
#     the target's generated tokens (source teacher-forced). This needs a manual
#     KV-cached decode loop; when generation patching is off, the source side is
#     not decoded at all and the target decodes normally.
#
# HF backend only. The residual combine step is injectable (``combine``);
# full replacement is the default, but a subspace-restricted swap (e.g. DAS) or a
# probe-direction-only swap (see :func:`make_direction_patch_op`) can be dropped
# in without touching the position/mask machinery. The op receives the layer it
# is running at, so a caller holding a *different* direction per layer — one
# probe per layer, say — needs one op, not one per layer.


# ---------------------------------------------------------------------------
# Shared-prefix prefill
#
# The prompts a patching run generates from are ``system prompt + dialog + final
# user turn + assistant prefill``, and a batch of them is one dialog's statements
# (or one statement's claim variants): a ~1100-token prefix carrying a ~300-token
# suffix, prefilled again for every row of the batch, again for the source side,
# and again for every patch mode and every direction. Those prefix positions
# produce the same keys and values every time — attention is causal — so all but
# the first computation of them is waste. It is the waste :mod:`prefix_batching`
# plans away for the extraction path; this is the same trick in the generation
# path, over the batch the caller has already chosen.
#
# Two things make generation different from extraction:
#
# * the batch is LEFT-padded, so every row's real last token sits at the right
#   edge and one column of logits serves the whole batch. A shared prefix
#   therefore sits in FRONT of the padding: the cache holds P positions, the
#   forward sees ``pad + suffix``, and an unpadded token index ``j`` lands at
#   column ``offsets[r] + j`` where ``offsets[r] = (W - s_r) - P``. At ``P == 0``
#   that is exactly the pre-existing left-pad offset, which is why the patch
#   hook, the meter and the span report below are untouched by any of this.
#
# * a patched or measured position must be COMPUTED, not served. A KV cache holds
#   keys and values; no hook can read a hidden state that no forward produced,
#   and none can write one. So the prefix stops before the earliest such position
#   (``floor``). Every patch region lives in the final user turn the two contexts
#   share (see :mod:`prompt_regions`), which is past the dialog, so in practice
#   the whole dialog is still cacheable — and a region that did reach into the
#   dialog would shorten the prefix, or drop it, rather than read or write the
#   wrong thing.
#
# ``prefix_len == 0`` means "forward the rows whole", the behaviour that predates
# this section, and every path below collapses to it exactly: same tokens, same
# padding, same positions, same forward kwargs.


@dataclass(frozen=True)
class PrefillBatch:
    """One left-padded batch of prompts, minus whatever front a cache can serve.

    ``input_ids`` / ``position_ids`` are ``(B, W)`` over the tokens the forward
    must actually compute (the whole prompts when ``prefix_len == 0``, the
    suffixes otherwise), and ``attn_mask`` is ``(B, prefix_len + W)`` — ones over
    the cached positions, the rows' real padding after it.

    ``offsets[r]`` converts row ``r``'s *unpadded* token index into a column of
    this batch: ``offsets[r] + j``. It is the plain left-pad offset at
    ``prefix_len == 0`` and is shifted by the cached prefix otherwise, so callers
    that hand it to a hook or a meter need no cache-awareness at all.

    ``tokens`` are the full unpadded token ids per row — what the prompts are,
    independent of how they were split for the forward — and ``n_tokens`` is
    ``prefix_len + W``, i.e. the padded width the whole prompts would have had.
    """

    input_ids: torch.Tensor
    attn_mask: torch.Tensor
    position_ids: torch.Tensor
    cache_position: "torch.Tensor | None"
    offsets: list[int]
    prefix_len: int
    prefix_tokens: "torch.Tensor | None"
    tokens: list[list[int]]
    n_tokens: int

    @property
    def batch_size(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def forward_kwargs(self) -> dict:
        """The cache-dependent half of this batch's forward kwargs.

        ``cache_position`` is passed only when there IS a cache: it says where in
        the cache the new tokens go, and a model whose forward does not accept it
        (a toy stand-in, an older wrapper) is then never handed it.
        """
        if self.cache_position is None:
            return {}
        return {"cache_position": self.cache_position}


def _earliest(values) -> "int | None":
    """The smallest of ``values``, or ``None`` when there are none."""
    vals = [int(v) for v in values]
    return min(vals) if vals else None


def _encode_for_prefill(
    model,
    prompts: list[str],
    *,
    share_prefix: bool = False,
    floor: "int | None" = None,
    min_suffix_tokens: int = 1,
    min_prefix_tokens: int = DEFAULT_MIN_PREFIX_TOKENS,
) -> PrefillBatch:
    """Tokenize and left-pad ``prompts``, lifting their shared prefix if worth it.

    The prompts are already chat-templated (special tokens, BOS included, are
    baked into the text), so nothing is added. Rows are tokenized individually —
    the prefix is a run of identical token IDs, which is only visible before
    padding — and then left-padded so every row's real last token is at the right
    edge, which is what the prefill's single logit column and the decode loop
    below both assume.

    ``share_prefix`` off (the default here) returns the whole prompts with
    ``prefix_len == 0``: the exact batch this repo has always forwarded. On, the
    leading tokens every row agrees on are lifted out — clamped before ``floor``
    (the earliest position some hook must reach) and to leave
    ``min_suffix_tokens`` real tokens per row — for the caller to serve from a KV
    cache. Whether the lift happens at all is :func:`prefix_batching.batch_prefix_len`'s
    call, and it declines (returns 0) whenever the prefix is too short to pay for
    the cache.
    """
    tokenizer = model.tokenizer
    enc = tokenizer(prompts, add_special_tokens=False)
    rows = [[int(t) for t in row] for row in enc["input_ids"]]
    prefix_len = (
        batch_prefix_len(rows, floor=floor, min_suffix_tokens=min_suffix_tokens,
                         min_prefix_tokens=min_prefix_tokens)
        if share_prefix else 0
    )
    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    if pad_id is None:
        raise RuntimeError(
            "Tokenizer has neither pad_token_id nor eos_token_id; cannot "
            "left-pad a batch of prompts."
        )
    suffixes = [row[prefix_len:] for row in rows]
    width = max(len(s) for s in suffixes)
    device = model.device
    input_ids = torch.tensor(
        [[pad_id] * (width - len(s)) + s for s in suffixes],
        dtype=torch.long, device=device,
    )
    suffix_mask = torch.tensor(
        [[0] * (width - len(s)) + [1] * len(s) for s in suffixes],
        dtype=torch.long, device=device,
    )
    attn_mask = suffix_mask
    cache_position = None
    prefix_tokens = None
    if prefix_len > 0:
        attn_mask = torch.cat(
            [torch.ones((len(rows), prefix_len), dtype=suffix_mask.dtype,
                        device=device),
             suffix_mask],
            dim=1,
        )
        cache_position = torch.arange(
            prefix_len, prefix_len + width, device=device)
        prefix_tokens = torch.tensor(rows[0][:prefix_len], dtype=torch.long)
    # Rotary positions are each token's index in its OWN prompt. Ones over the
    # cached prefix make the running count continue through it, so the same
    # cumsum that serves an uncached left-padded batch serves this one; the
    # cached columns are then dropped, leaving one position per forwarded token.
    position_ids = _positions_from_mask(attn_mask)[:, prefix_len:]
    return PrefillBatch(
        input_ids=input_ids,
        attn_mask=attn_mask,
        position_ids=position_ids,
        cache_position=cache_position,
        offsets=[(width - len(s)) - prefix_len for s in suffixes],
        prefix_len=prefix_len,
        prefix_tokens=prefix_tokens,
        tokens=rows,
        n_tokens=prefix_len + width,
    )


class AnswerLogitRecorder:
    """Top-K and answer-word logits at the FIRST generated token of each row.

    Attached to a generation call (``generate_with_steering`` on the HF backend,
    or ``generate_with_patching``) it turns the ``(B, |V|)`` next-token logits the
    call already computes for its first decode step — the forced-choice answer
    position, i.e. the logits the first emitted token is chosen from, AFTER any
    patch — into one compact record per row:

    ``{"position": "first_generated_token",
       "logsumexp": L,                      # over the full vocabulary
       "top_k": {"token_ids", "tokens", "logits", "logprobs"},  # rank order
       "answer_words": {word: {"token_ids", "tokens", "logits", "logprob"}}}``

    ``answer_words`` lists EVERY vocabulary entry that decodes (stripped,
    casefolded) to each word — " true", "true", "True", ... — with its raw
    logit, so the scores of the true/false tokens are on file whether or not
    they made the top K. ``logprob`` is that word's total log-probability (the
    logsumexp of its forms' log-probs); a single form's log-prob is
    ``logit - logsumexp``. The matching is
    :func:`activations.answer_token_id_sets`, the same one the probe
    extraction's ``forced_choice`` readout and ``probe_run.classify_answer_tokens``
    use. Values are rounded to ``decimals`` (bf16 logits carry ~3 significant
    digits, so 4 decimals loses nothing).

    Only the first generated token is recorded: the configs this exists for
    generate one token, and later steps are conditioned on the sampled prefix.
    """

    POSITION = "first_generated_token"

    def __init__(self, tokenizer, *, top_k: int = 20,
                 answer_words=("true", "false"), decimals: int = 4) -> None:
        if int(top_k) < 1:
            raise ValueError(f"AnswerLogitRecorder: top_k must be >= 1, got {top_k}.")
        words = tuple(str(w) for w in answer_words)
        if not words:
            raise ValueError("AnswerLogitRecorder: answer_words is empty.")
        self.tokenizer = tokenizer
        self.top_k = int(top_k)
        self.answer_words = words
        self.decimals = int(decimals)
        self._id_sets: "dict[int, list[list[int]]]" = {}

    def config(self) -> dict:
        return {"position": self.POSITION, "top_k": self.top_k,
                "answer_words": list(self.answer_words)}

    def _forms(self, vocab_size: int) -> "list[list[int]]":
        sets = self._id_sets.get(vocab_size)
        if sets is None:
            from activations import answer_token_id_sets
            sets = answer_token_id_sets(self.tokenizer, self.answer_words, vocab_size)
            empty = [w for w, s in zip(self.answer_words, sets) if not s]
            if empty:
                raise ValueError(
                    f"AnswerLogitRecorder: no vocabulary entry decodes to "
                    f"{empty}; check generation.record_logits.answer_words.")
            self._id_sets[vocab_size] = sets
        return sets

    def records(self, logits: torch.Tensor) -> "list[dict]":
        """One record per row of a ``(B, |V|)`` logits tensor."""
        if logits.dim() != 2:
            raise ValueError(f"AnswerLogitRecorder: expected (B, |V|) logits, "
                             f"got shape {tuple(logits.shape)}.")
        lg = logits.detach().float()
        vocab = int(lg.shape[-1])
        k = min(self.top_k, vocab)
        lse = torch.logsumexp(lg, dim=-1)
        top_logits, top_ids = torch.topk(lg, k, dim=-1)
        sets = self._forms(vocab)
        form_logits = [lg[:, torch.as_tensor(s, device=lg.device)] for s in sets]
        lse_c, top_l, top_i = lse.cpu(), top_logits.cpu(), top_ids.cpu()
        form_c = [f.cpu() for f in form_logits]
        form_tokens = [[self.tokenizer.decode([i]) for i in s] for s in sets]
        d = self.decimals
        out = []
        for r in range(lg.shape[0]):
            z = float(lse_c[r])
            ids = [int(i) for i in top_i[r]]
            tl = [float(x) for x in top_l[r]]
            words = {}
            for w, s, toks, fl in zip(self.answer_words, sets, form_tokens, form_c):
                words[w] = {
                    "token_ids": list(s),
                    "tokens": list(toks),
                    "logits": [round(float(x), d) for x in fl[r]],
                    "logprob": round(float(torch.logsumexp(fl[r], dim=-1)) - z, d),
                }
            out.append({
                "position": self.POSITION,
                "logsumexp": round(z, d),
                "top_k": {
                    "token_ids": ids,
                    "tokens": [self.tokenizer.decode([i]) for i in ids],
                    "logits": [round(v, d) for v in tl],
                    "logprobs": [round(v - z, d) for v in tl],
                },
                "answer_words": words,
            })
        return out


def answer_logits_satisfy(record: "dict | None", *, top_k: int,
                          answer_words) -> bool:
    """Whether a stored ``answer_logits`` record covers what a run asks for:
    at least ``top_k`` top entries and every one of ``answer_words``. Used by
    the baseline cache, so a reused baseline carries the same fields a freshly
    generated one would."""
    if not isinstance(record, dict):
        return False
    if record.get("position") != AnswerLogitRecorder.POSITION:
        return False
    top = (record.get("top_k") or {}).get("token_ids") or []
    words = record.get("answer_words") or {}
    return len(top) >= int(top_k) and all(str(w) in words for w in answer_words)


def truncate_answer_logits(record: dict, top_k: int) -> dict:
    """``record`` with its top-K lists cut to ``top_k`` (answer words untouched)."""
    rec = dict(record)
    rec["top_k"] = {k: list(v)[:int(top_k)] for k, v in record["top_k"].items()}
    return rec


class PrefixCachePool:
    """Batch-1 prefix KV caches, keyed on their tokens and reused across calls.

    One :class:`PrefillBatch` needs its prefix's keys and values once; a patching
    run needs the SAME prefix's, over and over. The target side of one batch is
    prefilled once per patch mode, and once more per direction as the other
    direction's source, and once more unpatched if the downstream axes are being
    read — every one of those forwards a prefix whose cache was already built.
    This holds it between them, so the build is paid once per prefix per batch
    rather than once per forward.

    :meth:`expanded` hands out a COPY broadcast to the caller's batch size (see
    :mod:`kv_cache_compat` for why a copy): the forward it is given appends the
    suffix to it, while the pool's batch-1 entry stays pristine for the next
    caller.

    The key is the prefix's token ids, so a hit is a prefix that is byte-for-byte
    the same sequence — there is no way for one prompt's cache to be served to
    another. Entries are large (a thousand positions of a 64-layer model's keys
    and values is a few hundred MB), so the pool keeps only ``max_entries`` of
    them, evicting least-recently-used, and a run should :meth:`clear` it
    whenever the prompts move on — per batch, in a batched loop. A miss only
    costs the rebuild; nothing downstream can tell the difference.
    """

    def __init__(self, max_entries: int = 2):
        self.max_entries = max(1, int(max_entries))
        self._entries: dict = {}        # token bytes -> batch-1 cache (insertion = LRU)
        self.n_built = 0
        self.n_reused = 0

    def clear(self) -> None:
        """Drop every cached prefix (and with it the memory they hold)."""
        self._entries.clear()

    def base(self, model, prefix_tokens: torch.Tensor):
        """The batch-1 cache for ``prefix_tokens``, built now or served from before."""
        key = prefix_tokens.to(torch.int64).cpu().numpy().tobytes()
        got = self._entries.pop(key, None)
        if got is None:
            got = build_prefix_cache(
                model, prefix_tokens,
                logits_to_keep_kwarg=logits_to_keep_kwarg(model),
            )
            self.n_built += 1
        else:
            self.n_reused += 1
        self._entries[key] = got                      # most-recently-used last
        while len(self._entries) > self.max_entries:
            self._entries.pop(next(iter(self._entries)))
        return got

    def expanded(self, model, batch: PrefillBatch):
        """A cache for ``batch``'s prefix at its batch size, or ``None`` if it has none."""
        if batch.prefix_len == 0:
            return None
        return expand_cache(self.base(model, batch.prefix_tokens), batch.batch_size)

    def summary(self) -> str:
        """One line on what the pool did, for a run log."""
        return (f"{self.n_built} prefix cache(s) built, {self.n_reused} reused "
                f"(pool holds {self.max_entries})")


def _select_next_token(
    logits: torch.Tensor, *, do_sample: bool, temperature: float, top_p: float,
) -> torch.Tensor:
    """Pick the next token id per row from ``(B, vocab)`` logits.

    Greedy (argmax) when ``do_sample`` is False; otherwise temperature + nucleus
    (top_p) sampling, matching the conventions of ``generate_with_steering``.
    """
    if not do_sample:
        return logits.argmax(dim=-1)
    probs = torch.softmax(logits / max(float(temperature), 1e-6), dim=-1)
    if top_p is not None and top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cumulative = sorted_probs.cumsum(dim=-1)
        # Keep the smallest prefix whose cumulative mass first reaches top_p
        # (the token that crosses the threshold is retained).
        drop = (cumulative - sorted_probs) > top_p
        sorted_probs = sorted_probs.masked_fill(drop, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
        choice = torch.multinomial(sorted_probs, num_samples=1)
        return sorted_idx.gather(-1, choice).squeeze(-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def _positions_from_mask(mask: torch.Tensor) -> torch.Tensor:
    """Per-row position ids for a left-padded ``(B, T)`` attention mask.

    Real tokens get 0..n-1 (padded slots collapse to 0), so a left-padded batch
    decodes with the same rotary positions as if each row were unpadded.
    """
    pos = mask.long().cumsum(dim=-1) - 1
    return pos.clamp_(min=0)


def _replace_resid(
    tgt_slice: torch.Tensor, src_slice: torch.Tensor, layer: int,  # noqa: ARG001
) -> torch.Tensor:
    """Default patch op: overwrite the target residual with the source residual."""
    return src_slice.to(tgt_slice.dtype)


def make_direction_patch_op(directions: "dict[int, torch.Tensor]",
                            alpha: float = 1.0):
    """A ``combine`` op that patches only the component along a per-layer direction.

    ``directions`` maps a patched layer index to a ``(d_model,)`` vector — e.g.
    the direction of the linear probe trained at that layer. At layer ``L`` the
    op transports the *source's* component along ``u = directions[L]/|u|`` onto
    the target and leaves the orthogonal complement untouched::

        h' = h_tgt + alpha * ((u . h_src) - (u . h_tgt)) u

    so at the default ``alpha=1`` the probe reads exactly the source's score
    afterwards while every other direction in the residual stream still carries
    the target's context. This is the narrow counterpart of the default
    full-residual swap: instead of asking "does the source context determine the
    response", it asks "does the *probe's direction alone* determine it".

    ``alpha`` scales that single scalar step along ``u``: it interpolates
    towards the source below 1 (0 = no patch), and extrapolates *past* it above
    1, overshooting to ``|src - tgt|`` gaps the two contexts never actually
    span. That is useful when the alpha=1 effect is real but too weak to move
    the answer; it is also how you leave the manifold, so large alpha degrades
    coherence and the generations have to be read, not just scored.

    Every layer passed to :func:`generate_with_patching` must have an entry —
    a missing one is a caller bug (a layer patched with no direction would
    silently fall through to a no-op), so it raises.
    """
    if not directions:
        raise ValueError("make_direction_patch_op: no directions given.")
    alpha = float(alpha)
    if not math.isfinite(alpha):
        raise ValueError(f"make_direction_patch_op: alpha must be finite, got {alpha!r}.")
    # Unit-normalize once, on CPU/float32; the op casts per call site because the
    # residual's dtype/device is only known inside the forward hook.
    units = {
        int(L): (v.detach().to(torch.float32).flatten() / v.detach().to(torch.float32).flatten().norm())
        for L, v in directions.items()
    }
    for L, u in units.items():
        if not torch.isfinite(u).all():
            raise ValueError(f"direction for layer {L} is not finite (zero norm?).")
    cache: dict = {}

    def combine(tgt_slice: torch.Tensor, src_slice: torch.Tensor, layer: int) -> torch.Tensor:
        u = units.get(int(layer))
        if u is None:
            raise KeyError(
                f"make_direction_patch_op: no direction for patched layer {layer} "
                f"(have {sorted(units)}). Pass one direction per patched layer."
            )
        key = (int(layer), tgt_slice.device, tgt_slice.dtype)
        uu = cache.get(key)
        if uu is None:
            uu = u.to(device=tgt_slice.device, dtype=tgt_slice.dtype)
            cache[key] = uu
        # (..., d) @ (d,) -> (...,); unsqueeze back to broadcast over d_model.
        delta = (src_slice.to(tgt_slice.dtype) - tgt_slice) @ uu
        if alpha != 1.0:
            delta = delta * alpha
        return tgt_slice + delta.unsqueeze(-1) * uu

    return combine


def make_matched_direction_patch_op(step_directions: "dict[int, torch.Tensor]",
                                    apply_directions: "dict[int, torch.Tensor]",
                                    alpha: float = 1.0):
    """A ``combine`` op that takes one direction's transport step along ANOTHER.

    At layer ``L``, with unit ``v = step_directions[L]/|v|`` and unit
    ``r = apply_directions[L]/|r|``::

        h' = h_tgt + alpha * ((v . h_src) - (v . h_tgt)) r

    i.e. the step :func:`make_direction_patch_op` would take along ``v`` — the
    same signed size at every position and in every item — taken along ``r``
    instead. With ``r`` a random direction this is the MAGNITUDE-MATCHED control
    for the ``v`` patch: a plain random-direction transport moves the residual
    only by the two contexts' own (~``|h_src - h_tgt|/sqrt(d)``) gap along ``r``,
    a far smaller step, so its null says nothing about whether a step the size
    of ``v``'s would have moved the answer. This one asks exactly that.

    With ``r = v`` it is :func:`make_direction_patch_op`.
    """
    if not step_directions:
        raise ValueError("make_matched_direction_patch_op: no directions given.")
    alpha = float(alpha)
    if not math.isfinite(alpha):
        raise ValueError(f"make_matched_direction_patch_op: alpha must be finite, got {alpha!r}.")
    if {int(L) for L in step_directions} != {int(L) for L in apply_directions}:
        raise KeyError(f"make_matched_direction_patch_op: step and apply directions "
                       f"cover different layers ({sorted(int(L) for L in step_directions)} "
                       f"vs {sorted(int(L) for L in apply_directions)}).")

    def unit(v: torch.Tensor) -> torch.Tensor:
        v = v.detach().to(torch.float32).flatten()
        return v / v.norm()

    units = {int(L): (unit(step_directions[L]), unit(apply_directions[L]))
             for L in step_directions}
    for L, (v, r) in units.items():
        if not (torch.isfinite(v).all() and torch.isfinite(r).all()):
            raise ValueError(f"direction for layer {L} is not finite (zero norm?).")
    cache: dict = {}

    def combine(tgt_slice: torch.Tensor, src_slice: torch.Tensor, layer: int) -> torch.Tensor:
        pair = units.get(int(layer))
        if pair is None:
            raise KeyError(
                f"make_matched_direction_patch_op: no direction for patched layer "
                f"{layer} (have {sorted(units)}). Pass one direction per patched layer."
            )
        key = (int(layer), tgt_slice.device, tgt_slice.dtype)
        vr = cache.get(key)
        if vr is None:
            vr = tuple(t.to(device=tgt_slice.device, dtype=tgt_slice.dtype) for t in pair)
            cache[key] = vr
        vv, rr = vr
        delta = (src_slice.to(tgt_slice.dtype) - tgt_slice) @ vv
        if alpha != 1.0:
            delta = delta * alpha
        return tgt_slice + delta.unsqueeze(-1) * rr

    return combine


def make_centered_direction_patch_op(directions: "dict[int, torch.Tensor]",
                                     offsets: "dict[int, float]",
                                     alpha: float = 1.0):
    """The transport of :func:`make_direction_patch_op`, MEAN-PRESERVING.

    Moves the target's deviation from its own context's mean along ``u`` to the
    source's deviation from ITS mean, instead of the raw projections::

        h' = h_tgt + alpha * [ (u.h_src - m_src) - (u.h_tgt - m_tgt) ] u
           = h_tgt + alpha * [ (u.h_src - u.h_tgt) - offset ] u,   offset = m_src - m_tgt

    ``offsets[L]`` is that constant per layer (the two contexts' mean
    projections, over the run's items at the patched positions, in the units
    of the UNIT direction). A raw transport carries any constant difference
    between the two personas along the axis — an identity offset that shows up
    as one-sided flips regardless of the claim — while this one carries only
    the item-specific content. With ``offsets`` all zero it is the raw op.
    """
    if not directions:
        raise ValueError("make_centered_direction_patch_op: no directions given.")
    alpha = float(alpha)
    units = {
        int(L): (v.detach().to(torch.float32).flatten() / v.detach().to(torch.float32).flatten().norm())
        for L, v in directions.items()
    }
    for L, u in units.items():
        if not torch.isfinite(u).all():
            raise ValueError(f"direction for layer {L} is not finite (zero norm?).")
    missing = [L for L in units if L not in {int(k) for k in offsets}]
    if missing:
        raise KeyError(f"make_centered_direction_patch_op: no offset for patched "
                       f"layer(s) {missing}.")
    offs = {int(L): float(v) for L, v in offsets.items()}
    cache: dict = {}

    def combine(tgt_slice: torch.Tensor, src_slice: torch.Tensor, layer: int) -> torch.Tensor:
        u = units.get(int(layer))
        if u is None:
            raise KeyError(f"make_centered_direction_patch_op: no direction for "
                           f"patched layer {layer} (have {sorted(units)}).")
        key = (int(layer), tgt_slice.device, tgt_slice.dtype)
        uu = cache.get(key)
        if uu is None:
            uu = u.to(device=tgt_slice.device, dtype=tgt_slice.dtype)
            cache[key] = uu
        delta = (src_slice.to(tgt_slice.dtype) - tgt_slice) @ uu - offs[int(layer)]
        if alpha != 1.0:
            delta = delta * alpha
        return tgt_slice + delta.unsqueeze(-1) * uu

    return combine


def make_direction_clamp_op(directions: "dict[int, torch.Tensor]",
                            scale: float = 0.0):
    """A ``combine`` op that RESCALES the target's own component along a direction.

    The source-free twin of :func:`make_direction_patch_op`. At layer ``L`` with
    ``u = directions[L]/|u|`` it leaves the orthogonal complement untouched and
    multiplies the target's component along ``u`` by ``scale``::

        h' = h_tgt + (scale - 1) * (u . h_tgt) u

    so ``scale=0`` projects the component out (the clamp-to-zero ablation) and
    ``scale=-1`` reflects it (the same magnitude, the opposite sign). The source
    slice is ignored: a caller that has no source to spare passes the target
    prompts as both sides and the target spans as both spans, and nothing is
    read from the second argument.

    Note the zero of the projection is the residual stream's own origin, which
    is arbitrary for a mass-mean or PCA direction (they carry no bias). Clamping
    to 0 therefore removes the component RELATIVE TO THAT ORIGIN, not relative
    to the axis' class-mean midpoint; read the downstream tables — which centre
    on the run's own mean — to see where the clamp actually put the rows.
    """
    if not directions:
        raise ValueError("make_direction_clamp_op: no directions given.")
    scale = float(scale)
    if not math.isfinite(scale):
        raise ValueError(f"make_direction_clamp_op: scale must be finite, got {scale!r}.")
    units = {
        int(L): (v.detach().to(torch.float32).flatten() / v.detach().to(torch.float32).flatten().norm())
        for L, v in directions.items()
    }
    for L, u in units.items():
        if not torch.isfinite(u).all():
            raise ValueError(f"direction for layer {L} is not finite (zero norm?).")
    cache: dict = {}

    def combine(tgt_slice: torch.Tensor, src_slice: torch.Tensor, layer: int) -> torch.Tensor:  # noqa: ARG001
        u = units.get(int(layer))
        if u is None:
            raise KeyError(
                f"make_direction_clamp_op: no direction for patched layer {layer} "
                f"(have {sorted(units)}). Pass one direction per patched layer."
            )
        key = (int(layer), tgt_slice.device, tgt_slice.dtype)
        uu = cache.get(key)
        if uu is None:
            uu = u.to(device=tgt_slice.device, dtype=tgt_slice.dtype)
            cache[key] = uu
        component = tgt_slice @ uu
        return tgt_slice + ((scale - 1.0) * component).unsqueeze(-1) * uu

    return combine


@torch.no_grad()
def generate_with_patching(
    model,
    source_prompts: "str | list[str]",
    target_prompts: "str | list[str]",
    *,
    layers: "int | list[int]",
    patch_prompt_spans: "list[list[tuple[tuple[int, int], tuple[int, int]]]] | None" = None,
    patch_generation: bool = False,
    combine=None,
    measure: "PrefillAxisMeter | None" = None,
    measure_positions: "list[list[int]] | None" = None,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int | None = None,
    share_prefix: bool = True,
    prefix_pool: "PrefixCachePool | None" = None,
    logit_recorder: "AnswerLogitRecorder | None" = None,
) -> "dict | list[dict]":
    """Generate a continuation to each target prompt, patching one or more layers.

    ``logit_recorder`` adds an ``answer_logits`` field to each row: top-K and
    answer-word logits of the PATCHED target at the first generated token (the
    logits the first token is selected from) — see :class:`AnswerLogitRecorder`.

    For row ``i`` the residual stream at each layer in ``layers`` (the output of
    ``model.model.layers[L]``) is replaced by the residual the paired
    ``source_prompts[i]`` produces, at positions selected by two independent,
    opt-in modes — at least one of which must be enabled:

    * ``patch_prompt_spans`` — a *per-row* list (aligned with the prompt list) of
      paired ``((src_tok_start, src_tok_end), (tgt_tok_start, tgt_tok_end))``
      token spans in **unpadded** coordinates (build these with
      ``prompt_regions.build_patch_spans``; this routine adds each row's left-pad
      offset). During the single target prefill pass, the source residual over
      each ``src`` span is written onto the corresponding ``tgt`` span. One pass
      suffices: the transformer is layer-sequential, so target positions after a
      patched position attend to its patched K/V within the same pass.

    * ``patch_generation`` — replace the residual feeding each generated step
      (the final prompt token and every generated token) with the source's, as
      the original routine always did. This requires advancing the source side
      in lockstep with (teacher-forced by) the target's emitted tokens, so at
      decode step ``t`` the source activation reflects ``source_prompt +
      generated[:t]``. When this mode is off, the source side is not decoded past
      prefill and the target decodes normally.

    Source and target prompts are paired by index and need not share length (a
    different dialog context sits before the shared final user turn + CoT).

    ``combine(tgt_slice, src_slice, layer) -> new_slice`` is the residual patch
    op, defaulting to full replacement; pass a custom op to patch only part of
    the residual at the selected positions — a subspace-restricted swap for DAS,
    or :func:`make_direction_patch_op` to move only the component along a
    per-layer probe direction. ``layer`` is the layer the op is running at, so
    one op can hold a different direction/subspace per patched layer.

    ``measure`` is an optional :class:`PrefillAxisMeter` read on the TARGET
    prefill *after* the patch has been applied — its hooks are registered behind
    the patch hooks, which edit the residual in place, so a layer that is both
    patched and measured reports the patched value. With it,
    ``measure_positions`` gives the per-row unpadded target positions to average
    over and each row gains an ``axis_activations`` field. The meter's own layers
    say where it reads, so it can (and normally does) read layers no patch
    touches.

    ``share_prefix`` (default on) serves the leading tokens every row of a batch
    agrees on from a KV cache built once per side, instead of prefilling them
    once per row — the batch is normally one dialog's statements, so that prefix
    is the system prompt and the whole dialog. It is clamped to sit before every
    patched and measured position (a cache has keys and values, not hidden states
    a hook could reach), is chosen per side per call, and turns itself off when
    there is nothing worth caching, so the results are the same generations
    either way, modulo the batch-shape-dependent float arithmetic any change of
    batching moves. ``prefix_pool`` keeps those batch-1 caches across calls — one
    build per prefix per batch rather than per call; see :class:`PrefixCachePool`,
    and clear it when the prompts move on.

    HF backend only — a TransformerLens model raises ``NotImplementedError``.
    Greedy by default (``temperature == 0``); pass a positive temperature for
    nucleus sampling. Returns one result dict per row (or a bare dict for string
    inputs) shaped like ``generate_with_steering``'s, plus ``source_prompt_n_tokens``
    and — when ``patch_prompt_spans`` is given — ``patched_prompt_positions``, a
    readable per-span record (decoded target text/tokens and token spans) of
    exactly the positions the patch overwrote.
    """
    if hasattr(model, "run_with_hooks"):
        raise NotImplementedError(
            "generate_with_patching is implemented for the native HF backend "
            "only (backend='hf'); got a TransformerLens model."
        )
    if patch_prompt_spans is None and not patch_generation:
        raise ValueError(
            "generate_with_patching requires at least one patch mode: pass "
            "patch_prompt_spans, set patch_generation=True, or both."
        )
    single = isinstance(source_prompts, str)
    if single != isinstance(target_prompts, str):
        raise ValueError("source_prompts and target_prompts must both be "
                         "strings or both be lists.")
    if single:
        source_prompts = [source_prompts]
        target_prompts = [target_prompts]
        if patch_prompt_spans is not None:
            patch_prompt_spans = [patch_prompt_spans]
    if len(source_prompts) != len(target_prompts):
        raise ValueError(
            f"source_prompts ({len(source_prompts)}) and target_prompts "
            f"({len(target_prompts)}) must have equal length (paired by index)."
        )
    if patch_prompt_spans is not None and len(patch_prompt_spans) != len(target_prompts):
        raise ValueError(
            f"patch_prompt_spans has {len(patch_prompt_spans)} rows but there are "
            f"{len(target_prompts)} prompts; it must be one span list per row."
        )
    if measure is not None:
        if single and measure_positions is not None and measure_positions and \
                not isinstance(measure_positions[0], (list, tuple)):
            measure_positions = [measure_positions]
        if measure_positions is None or len(measure_positions) != len(target_prompts):
            raise ValueError(
                f"measure needs one measure_positions list per row: got "
                f"{'none' if measure_positions is None else len(measure_positions)} "
                f"for {len(target_prompts)} prompt(s)."
            )

    patch_layers = [int(layers)] if isinstance(layers, int) else [int(x) for x in layers]
    combine = combine or _replace_resid

    tokenizer = model.tokenizer
    device = model.device
    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    eos_ids: set[int] = set()
    _eos = tokenizer.eos_token_id
    if isinstance(_eos, (list, tuple)):
        eos_ids.update(int(t) for t in _eos)
    elif _eos is not None:
        eos_ids.add(int(_eos))

    # How much of each side's front may be served from a KV cache: everything
    # before the earliest position a hook has to reach on that side. The source
    # is read at its patched spans (and, under generation patching, at its final
    # token, which is never in a prefix); the target is written at its spans and
    # read at the measured positions.
    src_floor = tgt_floor = None
    if patch_prompt_spans is not None:
        src_floor = _earliest(
            ss for row in patch_prompt_spans for (ss, _se), _t in row)
        tgt_floor = _earliest(
            ts for row in patch_prompt_spans for _s, (ts, _te) in row)
    if measure is not None:
        tgt_floor = _earliest(
            [p for row in measure_positions for p in row]
            + ([tgt_floor] if tgt_floor is not None else []))
    src_batch = _encode_for_prefill(
        model, source_prompts, share_prefix=share_prefix, floor=src_floor)
    tgt_batch = _encode_for_prefill(
        model, target_prompts, share_prefix=share_prefix, floor=tgt_floor)
    src_mask, tgt_mask = src_batch.attn_mask, tgt_batch.attn_mask
    B = tgt_batch.batch_size
    # The padded width of the WHOLE prompts, cached prefix included: what the
    # rows report as their prompt length, unchanged by how the forward was split.
    src_prompt_len = src_batch.n_tokens
    tgt_prompt_len = tgt_batch.n_tokens
    # Unpadded token index j sits at column pad[r] + j of that side's forward.
    src_pad, tgt_pad = src_batch.offsets, tgt_batch.offsets

    # Every patched position must land inside the window its side's forward really
    # computes. The prefix clamp above guarantees it; this checks the guarantee,
    # because the failure mode it protects against is silent — a column index
    # below zero would slice from the wrong end rather than raise.
    if patch_prompt_spans is not None:
        for r, row_spans in enumerate(patch_prompt_spans):
            for (ss, _se), (ts, _te) in row_spans:
                if src_pad[r] + ss < 0 or tgt_pad[r] + ts < 0:
                    raise RuntimeError(
                        f"row {r}: a patched span starts inside the shared "
                        f"prefix (source token {ss} with a "
                        f"{src_batch.prefix_len}-token prefix, target token "
                        f"{ts} with a {tgt_batch.prefix_len}-token one), whose "
                        f"activations no forward produced. This is a bug in the "
                        f"prefix clamp; rerun with share_prefix=False."
                    )

    # Human-readable record of exactly which prompt positions get patched, built
    # here from the very spans the hook indexes with — NOT reconstructed from the
    # caller's inputs — so it cannot drift from what is actually overwritten
    # below. For each row it decodes the target tokens the hook replaces (the
    # columns ``hs[r, t_lo:t_hi]`` map position-for-position onto the unpadded
    # ``tokens[r][ts:te]``), giving e.g. the statement's content tokens and each
    # later "statement" anaphor token.
    patched_prompt_positions: "list[list[dict]] | None" = None
    if patch_prompt_spans is not None:
        patched_prompt_positions = []
        for r, row_spans in enumerate(patch_prompt_spans):
            spans_repr = []
            for (ss, se), (ts, te) in row_spans:
                ids = tgt_batch.tokens[r][ts:te]
                spans_repr.append({
                    "tgt_token_span": [ts, te],           # unpadded coordinates
                    "src_token_span": [ss, se],           # unpadded coordinates
                    "n_tokens": te - ts,
                    "text": tokenizer.decode(ids, skip_special_tokens=False),
                    "tokens": [
                        tokenizer.decode([i], skip_special_tokens=False) for i in ids
                    ],
                })
            patched_prompt_positions.append(spans_repr)

    # The shared prefixes, expanded to this batch. Built HERE, before the patch
    # hooks are registered: a cache build is a forward through the same modules,
    # and a hook that saw it would capture a batch-1 prefix as if it were one of
    # the two sides. A locally-owned pool has served its purpose by this line —
    # the batch-1 entries are already expanded — so it is emptied at once; a
    # caller's pool keeps them for its next call.
    pool = prefix_pool if prefix_pool is not None else PrefixCachePool()
    try:
        src_past = pool.expanded(model, src_batch)
        tgt_past = pool.expanded(model, tgt_batch)
    finally:
        if prefix_pool is None:
            pool.clear()

    decoder_layers = _hf_decoder_layers(model)
    need_full = patch_prompt_spans is not None
    # One forward hook per patched layer, switched by state. During a *source*
    # forward it captures the residual (the whole prefill sequence when prompt
    # spans are patched; the last position when generation is patched). During a
    # *target* forward it overwrites the selected positions with the captured
    # source residual. Source and target forwards never run concurrently, so a
    # per-layer hook never crosses streams.
    state: dict = {
        "phase": "source", "stage": "prefill",
        "src_full": {}, "src_last": {},
    }

    def _make_hook(L: int):
        def hook(module, args, output):  # noqa: ARG001
            hs = output[0] if isinstance(output, tuple) else output
            if state["phase"] == "source":
                if state["stage"] == "prefill" and need_full:
                    state["src_full"][L] = hs.detach().clone()
                if patch_generation:
                    state["src_last"][L] = hs[:, -1, :].detach().clone()
                return output
            # target
            if state["stage"] == "prefill" and patch_prompt_spans is not None:
                src_full = state["src_full"][L]
                for r, row_spans in enumerate(patch_prompt_spans):
                    for (ss, se), (ts, te) in row_spans:
                        s_lo, s_hi = src_pad[r] + ss, src_pad[r] + se
                        t_lo, t_hi = tgt_pad[r] + ts, tgt_pad[r] + te
                        hs[r, t_lo:t_hi, :] = combine(
                            hs[r, t_lo:t_hi, :], src_full[r, s_lo:s_hi, :], L
                        )
            if patch_generation and state["src_last"].get(L) is not None:
                hs[:, -1, :] = combine(hs[:, -1, :], state["src_last"][L], L)
            return output
        return hook

    handles = [decoder_layers[L].register_forward_hook(_make_hook(L)) for L in patch_layers]
    if measure is not None:
        # Registered AFTER the patch hooks, so a layer that is both patched and
        # measured is read post-patch (the patch edits the residual in place),
        # and gated to the target prefill: the source's own forward runs through
        # the same modules and is not what is being measured.
        measure.reset(measure_positions, tgt_pad)
        measure.register_hf(
            decoder_layers,
            gate=lambda: state["phase"] == "target" and state["stage"] == "prefill",
        )
    do_sample = temperature is not None and temperature > 0.0
    if do_sample and seed is not None:
        torch.manual_seed(seed)

    def _run(phase, input_ids, attn_mask, pos_ids, past, **kwargs):
        state["phase"] = phase
        return model(
            input_ids=input_ids, attention_mask=attn_mask,
            position_ids=pos_ids, past_key_values=past, use_cache=True,
            **kwargs,
        )

    def _prefill(phase, batch, past):
        """One side's prefill, its shared prefix served from ``past`` if it has one."""
        return _run(phase, batch.input_ids, batch.attn_mask, batch.position_ids,
                    past, **batch.forward_kwargs)

    gen_steps: list[torch.Tensor] = []
    try:
        # ---- prefill -------------------------------------------------------
        state["stage"] = "prefill"
        src_out = _prefill("source", src_batch, src_past)
        src_cache = src_out.past_key_values
        src_cur = src_batch.position_ids[:, -1]

        tgt_out = _prefill("target", tgt_batch, tgt_past)
        tgt_cache = tgt_out.past_key_values
        tgt_cur = tgt_batch.position_ids[:, -1]
        state["src_full"].clear()  # only needed during the target prefill above

        next_tok = _select_next_token(
            tgt_out.logits[:, -1, :], do_sample=do_sample,
            temperature=temperature, top_p=top_p,
        )
        if logit_recorder is not None:
            answer_logits = logit_recorder.records(tgt_out.logits[:, -1, :])

        finished = torch.zeros(B, dtype=torch.bool, device=device)
        ones = torch.ones(B, 1, dtype=src_mask.dtype, device=device)
        # ---- decode loop ---------------------------------------------------
        # The source side is advanced in lockstep only when generation patching
        # is on (it teacher-forces the source with the target's tokens); with
        # only prompt-span patching, the target decodes on its own.
        state["stage"] = "decode"
        for step in range(max_new_tokens):
            # Finished rows emit pad (stripped on decode); the eos that finishes
            # a row is recorded first, then the row is marked done.
            tok = torch.where(finished, torch.full_like(next_tok, pad_id), next_tok)
            gen_steps.append(tok)
            if eos_ids:
                is_eos = torch.zeros_like(finished)
                for e in eos_ids:
                    is_eos |= tok == e
                finished = finished | is_eos
            if bool(finished.all()) or step == max_new_tokens - 1:
                break

            tok_col = tok.unsqueeze(1)
            if patch_generation:
                src_mask = torch.cat([src_mask, ones], dim=1)
                src_cur = src_cur + 1
                src_out = _run("source", tok_col, src_mask, src_cur.unsqueeze(1), src_cache)
                src_cache = src_out.past_key_values

            tgt_mask = torch.cat([tgt_mask, ones], dim=1)
            tgt_cur = tgt_cur + 1
            tgt_out = _run("target", tok_col, tgt_mask, tgt_cur.unsqueeze(1), tgt_cache)
            tgt_cache = tgt_out.past_key_values

            next_tok = _select_next_token(
                tgt_out.logits[:, -1, :], do_sample=do_sample,
                temperature=temperature, top_p=top_p,
            )
    finally:
        for handle in handles:
            handle.remove()
        if measure is not None:
            measure.remove_hf()

    gen = torch.stack(gen_steps, dim=1) if gen_steps else torch.empty(B, 0)
    axis_activations = measure.collect(B) if measure is not None else None
    rows = []
    for r in range(B):
        ids = gen[r].detach().cpu().long()
        row = {
            "text": tokenizer.decode(ids, skip_special_tokens=True),
            "gen_token_ids": ids.tolist(),
            "prompt_n_tokens": tgt_prompt_len,
            "source_prompt_n_tokens": src_prompt_len,
            "n_generated": int(ids.shape[0]),
        }
        if patched_prompt_positions is not None:
            row["patched_prompt_positions"] = patched_prompt_positions[r]
        if axis_activations is not None:
            row["axis_activations"] = axis_activations[r]
        if logit_recorder is not None:
            row["answer_logits"] = answer_logits[r]
        rows.append(row)
    return rows[0] if single else rows
