"""Logit-lens decoding of intermediate residual streams during generation.

The "logit lens" (nostalgebraist, 2020) reads a transformer's *intermediate*
residual stream through the model's own output head — the final norm + the
unembedding (``lm_head``) — as if that layer's residual were the final one. Doing
this at every layer for the position whose next-token prediction *is* the token
the model ultimately emits shows how the residual stream's implied next-token
distribution evolves layer by layer, and at which layer it converges to the
token actually output.

This module is deliberately self-contained and imported only where needed (e.g.
``scripts/generate_baseline.py`` behind ``--logit_lens``) so it minimally
touches the rest of the pipeline. It never edits activations — it registers
read-only forward hooks on the decoder layers in
``[layer_min, n_layers - 1]``, decodes the residual at the position(s) of
interest through the output head, and keeps the top-k tokens per (position,
layer).

Position indexing
-----------------
"Position 0" is the **final prompt token** — the position whose next-token
distribution produced the first generated token — read during the prefill
forward. "Position 1" is the first generated token's own position (read on the
first decode step), and so on. With ``num_positions == 1`` (the default, and the
intended single-generated-token setting) only position 0 is decoded, i.e. the
convergence of the model's prediction of the one token it emits.

Backend
-------
Native HF (``AutoModelForCausalLM`` / PEFT-wrapped) only — the scripts that use
this run ``backend='hf'``. A TransformerLens model raises ``NotImplementedError``.
"""

from __future__ import annotations

import torch

from steering import _round_sig


def _hf_base(model):
    """Unwrap a (possibly PEFT-wrapped) HF causal LM to the base model."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def _hf_decoder_layers(model):
    """The decoder-block ``ModuleList`` (``base.model.layers``)."""
    return _hf_base(model).model.layers


def _output_head(model):
    """``(final_norm, lm_head)`` — the modules the logit lens applies to a residual.

    ``final_norm`` is the model's last pre-head norm (``base.model.norm`` for
    Llama/Qwen-style models); ``lm_head`` is the unembedding
    (``base.get_output_embeddings()``, which resolves tied embeddings too).
    """
    base = _hf_base(model)
    norm = getattr(base.model, "norm", None)
    if norm is None:  # some architectures name it differently
        norm = getattr(base.model, "final_layernorm", None)
    if norm is None:
        raise AttributeError(
            "Could not locate the final norm on the model "
            f"({type(base).__name__}); logit lens needs base.model.norm."
        )
    lm_head = base.get_output_embeddings()
    if lm_head is None:
        raise AttributeError(
            "Could not locate the output embedding (lm_head) on the model "
            f"({type(base).__name__})."
        )
    return norm, lm_head


class LogitLens:
    """Decode intermediate residual streams through the output head during generation.

    Register the read-only forward hooks (:meth:`register`) *before* the
    ``model.generate`` call that produces the response, then :meth:`collect` the
    per-row readouts after and :meth:`remove` the hooks. Because the hooks live
    on the decoder-layer modules, they fire throughout whatever generate call
    runs in between (e.g. ``generate_with_steering``) with no changes to that
    code path.

    Parameters
    ----------
    model
        A native HF causal LM (``backend='hf'``).
    layer_min
        First layer (inclusive) to decode; ``None`` defaults to ``n_layers // 2``.
        The range is ``[layer_min, n_layers - 1]`` — the top layer reproduces the
        model's actual output distribution, a useful sanity check.
    num_tokens
        Top-k tokens kept per (position, layer). Default 10.
    num_positions
        How many token positions (starting at the final prompt token) to decode.
        Default 1 — only the final prompt token, i.e. the single generated
        token's prediction. Intended for single-token generation.
    """

    def __init__(self, model, *, layer_min: int | None = None,
                 num_tokens: int = 10, num_positions: int = 1):
        if hasattr(model, "run_with_hooks"):
            raise NotImplementedError(
                "LogitLens is implemented for the native HF backend only "
                "(backend='hf'); got a TransformerLens model."
            )
        self._model = model
        self._tokenizer = model.tokenizer
        self._layers = _hf_decoder_layers(model)
        self._norm, self._lm_head = _output_head(model)
        n_layers = len(self._layers)
        self.n_layers = int(n_layers)
        self.layer_min = int(n_layers // 2 if layer_min is None else layer_min)
        if not (0 <= self.layer_min < n_layers):
            raise ValueError(
                f"layer_min={self.layer_min} out of range [0, {n_layers - 1}]."
            )
        self.num_tokens = int(num_tokens)
        self.num_positions = max(1, int(num_positions))
        self._hooked_layers = list(range(self.layer_min, n_layers))

        self._handles: list = []
        # {position: {layer: (ids (B,k), logits (B,k), probs (B,k))}} on CPU.
        self._captures: dict[int, dict[int, tuple]] = {}
        self._pass = -1
        self.reset()

    # -- lifecycle -----------------------------------------------------------
    def reset(self) -> None:
        """Clear captured state; call before each ``model.generate``."""
        self._captures = {}
        self._pass = -1

    def register(self) -> None:
        """Register the read-only forward hooks on the decoded layers."""
        self._handles = []
        for layer in self._hooked_layers:
            def fn(module, args, output, _layer=layer):  # noqa: ARG001
                hs = output[0] if isinstance(output, tuple) else output
                self._measure(_layer, hs)
                return output
            self._handles.append(
                self._layers[layer].register_forward_hook(fn)
            )

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    # -- measurement ---------------------------------------------------------
    @torch.no_grad()
    def _measure(self, layer: int, hs: torch.Tensor) -> None:
        # All hooked layers fire once per forward pass, lowest first; use the
        # lowest layer's firing to advance the forward-pass (position) counter.
        # Prefill (T > 1) is pass 0 -> position 0 = the final prompt token;
        # decode step d (T == 1) is pass d -> position d.
        if layer == self.layer_min:
            self._pass += 1
        position = self._pass
        if position >= self.num_positions:
            return
        # Real last token sits at index -1 for both the (left-padded) prefill and
        # every single-token decode step.
        ids, vals, probs = self.decode(layer, hs[:, -1, :])
        self._captures.setdefault(position, {})[layer] = (ids, vals, probs)

    @property
    def decoded_layers(self) -> list[int]:
        """The layers this lens reads, lowest first."""
        return list(self._hooked_layers)

    def lens_logits(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        """Full-vocabulary lens logits ``(B, vocab)`` for residuals ``x`` ``(B, d_model)``
        read at ``layer``. The logit lens ignores ``layer``; subclasses don't."""
        return self._lm_head(self._norm(x))

    @torch.no_grad()
    def decode(self, layer: int, x: torch.Tensor,
               extra_ids: torch.Tensor | None = None) -> tuple:
        """Top-``num_tokens`` readout of residuals ``x`` ``(B, d_model)`` at ``layer``.

        Returns ``(ids, logits, probs)``, each ``(B, k)`` on CPU, rank-ordered;
        ``probs`` are over the full vocabulary. ``extra_ids`` ``(B, m)``, if
        given, are scored too and returned as a second triple ``(ids, logits,
        probs)`` of shape ``(B, m)`` — for tokens whose probability is needed
        whether or not they make the top k.
        """
        # The head may sit on another device than layer ``layer`` (device_map).
        x = x.to(self._lm_head.weight.device)
        logits = self.lens_logits(layer, x)                 # (B, vocab)
        vals, ids = torch.topk(logits, self.num_tokens, dim=-1)   # (B, k)
        full_probs = torch.softmax(logits.float(), dim=-1)
        top = (ids.detach().to("cpu"), vals.detach().float().to("cpu"),
               full_probs.gather(-1, ids).detach().to("cpu"))
        if extra_ids is None:
            return top
        extra_ids = extra_ids.to(logits.device)
        extra = (extra_ids.detach().to("cpu"),
                 logits.gather(-1, extra_ids).detach().float().to("cpu"),
                 full_probs.gather(-1, extra_ids).detach().to("cpu"))
        return top, extra

    # -- readout -------------------------------------------------------------
    def collect(self, n_rows: int, sig: int = 4) -> list[dict]:
        """Per-row logit-lens readouts, in batch order.

        Returns one dict per row shaped ``{position: {"layer_<L>": [entry, ...]}}``
        where ``position`` is a string index ("0" = final prompt token) and each
        ``entry`` is ``{"token", "token_id", "logit", "prob"}`` for one of the
        top-``num_tokens`` tokens (descending by logit). ``logit`` and ``prob``
        are rounded to ``sig`` significant figures.
        """
        out: list[dict] = [dict() for _ in range(n_rows)]
        for position, by_layer in sorted(self._captures.items()):
            for layer, (ids, logits, probs) in sorted(by_layer.items()):
                for r in range(n_rows):
                    entries = [
                        {
                            "token": self._tokenizer.decode([int(tid)]),
                            "token_id": int(tid),
                            "logit": _round_sig(float(lg), sig),
                            "prob": _round_sig(float(pr), sig),
                        }
                        for tid, lg, pr in zip(
                            ids[r].tolist(), logits[r].tolist(), probs[r].tolist()
                        )
                    ]
                    out[r].setdefault(str(position), {})[f"layer_{layer}"] = entries
        return out

    def config(self) -> dict:
        """Resolved parameters, for the output file's config block."""
        return {
            "layer_min_logitlens": self.layer_min,
            "layer_max_logitlens": self.n_layers - 1,
            "n_layers": self.n_layers,
            "num_tokens_logitlens": self.num_tokens,
            "num_positions_logitlens": self.num_positions,
        }
