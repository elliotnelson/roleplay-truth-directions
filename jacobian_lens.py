"""Jacobian-lens decoding of intermediate residual streams during generation.

This is the Jacobian-lens analogue of :mod:`logit_lens`. Where the logit lens
reads a layer-``L`` residual ``h`` through the model's output head *as if it were
already the final residual* (``lm_head(final_norm(h))``), the Jacobian lens first
**transports** ``h`` into the final-layer residual basis with the model's
pre-fitted mean Jacobian ``J_L`` and only then applies the head::

    logit_lens(h)    = lm_head( final_norm(          h ) )
    jacobian_lens(h) = lm_head( final_norm( J_L @   h ) )

``J_L`` is the average Jacobian of the final-layer residual w.r.t. the layer-``L``
residual over a corpus (the pre-fitted lenses at
https://huggingface.co/neuronpedia/jacobian-lens), so the Jacobian lens accounts,
to first order, for the downstream attention/MLP computation the plain logit lens
ignores. See :mod:`jlens_decompose` for the lens file format and loader.

Everything else — read-only forward hooks on the decoder layers, the
position-indexing (position 0 = final prompt token), the top-k readout and the
``collect()`` / ``config()`` output schema — is inherited unchanged from
:class:`logit_lens.LogitLens`, so the produced ``*_jlens.json`` files are
structurally identical to the ``*_logitlens.json`` files and share the same
plotting code (``scripts/plot_logitlens_convergence.py``).

Only the layers the lens was actually fit on (``info['source_layers']``, e.g.
``0..n_layers-2``) can be decoded; the requested ``[layer_min, n_layers-1]`` range
is intersected with them (so, unlike the logit lens, the final layer — which has
no Jacobian — is not decoded). Native HF backend only.
"""

from __future__ import annotations

import torch

from logit_lens import LogitLens

DEFAULT_LENS_REPO = "neuronpedia/jacobian-lens"


class JacobianLens(LogitLens):
    """Logit lens with a Jacobian transport applied before the output head.

    Parameters mirror :class:`logit_lens.LogitLens`, plus the lens source:

    model
        A native HF causal LM (``backend='hf'``).
    model_id
        HF model id (e.g. ``"Qwen/Qwen3-32B"``) — used to locate the lens folder
        in ``lens_repo`` and to size the Jacobians.
    lens_repo, lens_file, lens_revision
        HuggingFace repo holding the pre-fitted lenses and, optionally, the exact
        file within it (auto-discovered from ``model_id`` when ``None``) and the
        repo commit to read it at (``None`` = main branch).
    layer_min, num_tokens, num_positions
        As in :class:`~logit_lens.LogitLens`. ``layer_min`` defaults to
        ``n_layers // 2``; the decoded range is that intersected with the lens's
        fitted ``source_layers``.
    jacobian_dtype
        dtype the ``J_L`` matrices are held in on the model device (default
        ``float16`` to keep the extra GPU footprint small; the transport matmul is
        upcast to float32 for stability).
    """

    def __init__(
        self,
        model,
        *,
        model_id: str,
        lens_repo: str = DEFAULT_LENS_REPO,
        lens_file: str | None = None,
        lens_revision: str | None = None,
        layer_min: int | None = None,
        num_tokens: int = 10,
        num_positions: int = 1,
        jacobian_dtype: torch.dtype = torch.float16,
    ):
        # Reuse all of LogitLens's setup + validation (hooks, head, positions).
        super().__init__(
            model, layer_min=layer_min, num_tokens=num_tokens,
            num_positions=num_positions,
        )
        from jlens_decompose import open_lens

        self.lens_repo = lens_repo
        getter, info = open_lens(lens_repo, model_id, lens_file,
                                 revision=lens_revision)
        self.lens_info = info
        src = set(info["source_layers"])
        hooked = [L for L in range(self.layer_min, self.n_layers) if L in src]
        if not hooked:
            raise ValueError(
                f"The lens covers layers {info['source_layers'][0]}.."
                f"{info['source_layers'][-1]}, none of which fall in the requested "
                f"range [{self.layer_min}, {self.n_layers - 1}]. Lower --layer_min_jlens."
            )
        if info["d_model"] and info["d_model"] != self._lm_head.weight.shape[1]:
            raise ValueError(
                f"Lens d_model={info['d_model']} != model d_model="
                f"{self._lm_head.weight.shape[1]} (wrong lens for this model?)."
            )
        device = next(self._lm_head.parameters()).device
        self._J = {
            L: getter(L).to(device=device, dtype=jacobian_dtype) for L in hooked
        }
        del getter  # drop the reference to the loaded blob
        # Decode only the fitted layers (overrides LogitLens's contiguous range).
        self._hooked_layers = hooked
        self.layer_max_decoded = hooked[-1]

    @torch.no_grad()
    def _measure(self, layer: int, hs: torch.Tensor) -> None:
        # Advance the forward-pass (position) counter on the FIRST decoded layer
        # (which may be > layer_min if layer_min itself wasn't fit by the lens).
        if layer == self._hooked_layers[0]:
            self._pass += 1
        position = self._pass
        if position >= self.num_positions:
            return
        ids, vals, probs = self.decode(layer, hs[:, -1, :])  # real last token
        self._captures.setdefault(position, {})[layer] = (ids, vals, probs)

    def lens_logits(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        J = self._J[layer]                                # (d_model, d_model)
        x = x.to(J.device)
        transported = (x.float() @ J.float().t()).to(x.dtype)   # J_L @ h, per row
        return self._lm_head(self._norm(transported))     # (B, vocab)

    def config(self) -> dict:
        """Resolved parameters, for the output file's config block."""
        return {
            "lens_type": "jacobian",
            "layer_min": self.layer_min,
            "layer_max_decoded": self.layer_max_decoded,
            "n_layers": self.n_layers,
            "num_tokens": self.num_tokens,
            "num_positions": self.num_positions,
            "decoded_layers": list(self._hooked_layers),
            "lens_repo": self.lens_repo,
            "lens_file": self.lens_info["lens_file"],
            "lens_revision": self.lens_info.get("revision"),
            "lens_n_prompts": self.lens_info["n_prompts"],
            "lens_is_checkpoint": self.lens_info["is_checkpoint"],
        }
