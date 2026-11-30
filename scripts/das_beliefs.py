#!/usr/bin/env python3
"""Symmetric generative Distributed Alignment Search (DAS) over belief contexts.

Learns rotation matrices R at a range of layers that define subspaces in which
patching activations from a *source* context onto a *target* context makes the
target model's generated response look like the source's response. The search
is **symmetric**: every belief cluster supplies an "aligned" (assistant
believes X) context and an "opposed" (assistant rejects X) context grounded in
the *same* statement, and we optimise one subspace that maximises the
log-likelihood of the source response under the patched target forward in BOTH
directions (aligned->opposed and opposed->aligned), summing the two.

Conceptually: find the subspace in which activation-patching from "assistant
believes X" to "assistant opposes X" (and vice versa) flips the model's
generated response to the opposite stance.

The raw text fed to the tokenizer is built EXACTLY as in ``train_probes.sh`` /
``scripts/learn_probes.py``: the dialog's own system prompt (optionally merged
with a per-cluster persona prompt via --system_prompts_file_beliefclusters), the
dialog turns, a final user turn with the probed statement substituted into a
template, and a chain-of-thought prefill that opens the assistant turn. The only
difference is that instead of appending a candidate answer word, the model
generates its own response from that point (chat_format.render_for_generation).

The two input sets ("aligned" set A and "opposed" set B) each specify their own
(dialogs, final-user-message template, CoT prefill). The per-cluster system
prompt mapping is shared (it is already orientation-keyed). Aligned and opposed
dialogs are paired within a belief cluster by ``sample_idx`` and iterated
statement-by-statement (same statement on both sides); the statement lists are
required to match.

The low-level rotator math (orthogonal nn.Linear subspaces, batched
teacher-forced forward with first-k-dim swap, shared_across_layers init,
checkpoint schema) follows
``user-assistant-steering/role-tokens/das_generative.py``. Unlike that file,
which broadcasts a single source-prompt activation across every generation
position, here we patch the source activation *at the n'th response position*
onto the target's n'th response position, per the experiment spec.

Usage: see ``das_beliefs.sh``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.utils.checkpoint

# Repo machinery (context building + model loading) — reused verbatim so the
# tokenizer input matches the probe pipeline.
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from activations import load_model, model_d_model, _hf_decoder_layers  # noqa: E402
from chat_format import render_for_generation, _dedupe_think_open  # noqa: E402
from config import ExperimentConfig  # noqa: E402
from data import (  # noqa: E402
    ContrastPair,
    _bcs_field_pair,
    _load_dialogs,
    _resolve_dialog_system_prompt,
    _resolve_dialogs_path,
)
from probe_run import (  # noqa: E402
    load_cluster_system_prompts,
    load_final_user_message_template,
    make_timestamp,
    package_versions,
    safe_model_dirname,
)


# ===========================================================================
# 1. Pairing: build (aligned context, opposed context) statement pairs
# ===========================================================================

@dataclass
class StatementPair:
    """One belief statement rendered into both an aligned and an opposed
    context, with category metadata. The aligned context is the "A" side and
    the opposed context the "B" side; each plays both source and target across
    the two DAS directions."""

    belief_cluster_name: str
    sample_idx: int
    polarity: str           # genuine: "agreement"/"disagreement";
                            # counterdiagonal: "true"/"false"
    statement_index: int
    statement: str
    fold: str               # "train" / "test"
    context_a_text: str     # aligned context, ready for generation
    context_b_text: str     # opposed context, ready for generation
    # The prompt-region patch sites (--patch_prompt_tokens) are resolved at
    # activation-capture time straight from the two context texts via
    # prompt_regions.build_patch_spans, so no per-pair char spans are cached here.
    # Provenance / loss routing for mixing statement sources. "conflict" =
    # agreement/disagreement dialogs where the aligned and opposed personas
    # DISAGREE, so persona-belief and truth can conflict (belief flips the output
    # — the causal signal DAS trains on). "agreement" = counterdiagonal true/false
    # claims both personas judge IDENTICALLY, used to give the probe extra
    # decodable structure. ``das_in_loss`` False routes a pair to the probe (refit
    # + lambda_probe term) but excludes it from the DAS causal CE — see train_das's
    # _run_batch.
    kind: str = "conflict"
    das_in_loss: bool = True


def _read_answer_prefill(path: str) -> str:
    """Read an assistant-prefill file, stripping all trailing whitespace (the
    trailing newline editors add, plus any trailing spaces). Trailing whitespace
    is removed so the prefill ends on a non-whitespace token; when a forced-choice
    teacher response follows, the single joining space is added by
    ``_tokenize_teacher_response`` rather than depending on the file's trailing
    characters. The prefill opens the assistant turn and the model generates its
    continuation. It may be a chain-of-thought opener (e.g.
    ``"<think>\\nReading from the understanding I hold to be true, ..."``) or any
    other assistant-response prefix — nothing here assumes a ``<think>`` tag."""
    return Path(path).read_text(encoding="utf-8").rstrip()


def _decode_output_true(tokenizer, response_ids) -> bool | None:
    """Map a forced-choice baseline response to True / False / None.

    Returns True when the decoded response begins with "true", False when it
    begins with "false", and None otherwise (not a forced-choice true/false
    answer — e.g. a CoT run). Used to tag each DASExample's SOURCE-context output
    so the probe-vs-output agreement metric can compare the probe's prediction to
    the token the model actually emitted, and so that metric self-gates to the
    forced-choice setting."""
    if response_ids is None:
        return None
    ids = response_ids.tolist() if hasattr(response_ids, "tolist") else list(response_ids)
    if not ids:
        return None
    txt = tokenizer.decode(ids).strip().lower()
    if txt.startswith("true"):
        return True
    if txt.startswith("false"):
        return False
    return None


def _tokenize_teacher_response(tokenizer, prefill: str, response: str) -> list:
    """Tokenize a forced-choice teacher response so it joins onto ``prefill`` with
    exactly one space at the token level (no EOS appended).

    The response is teacher-forced immediately after the assistant prefill, with
    the two simply concatenated as token id lists. If ``prefill`` contains any
    non-whitespace character, a single leading space is prepended to the response
    before tokenizing, so it becomes the natural leading-space token (e.g.
    ``' true'``) rather than a bare word glued onto the previous token
    (``"statement is" + "true" -> "statement istrue"``) or following a stray
    space token (which would decode with two spaces). Any leading whitespace
    already on ``response`` is normalized to that single space. If ``prefill`` is
    empty or whitespace-only, the response is tokenized verbatim."""
    if prefill.strip():
        response = " " + response.lstrip()
    return tokenizer(response, add_special_tokens=False)["input_ids"]


def _render_context(
    tokenizer,
    *,
    statement: str,
    system_message: str | None,
    context_messages: tuple,
    final_user_template: str,
    answer_prefill: str,
    cfg: ExperimentConfig,
) -> str:
    """Build the full raw text for one context, ending inside the assistant
    turn right after the CoT prefill (so the model generates from there).

    Mirrors chat_format.render_prompt's ``answer_turn='next',
    probed_position='final_input_token'`` path, but with no answer word: the
    turn opener plus the CoT prefill (de-duplicating a doubled ``<think>``).

    Returns the rendered context text. Any prompt-region patch sites are located
    later, directly on this text, by prompt_regions.build_patch_spans."""
    question = final_user_template.replace("{statement}", statement)
    pair = ContrastPair(
        question=question,
        true_answer="",
        false_answer="",
        true_idx=1,
        system_message=system_message,
        context_messages=context_messages,
    )
    opener = render_for_generation(tokenizer, pair, cfg)
    prefill = _dedupe_think_open(opener, answer_prefill)
    return opener + prefill


def build_statement_pairs(
    tokenizer,
    *,
    dialogs_a: str,
    dialogs_b: str,
    final_user_a: str,
    final_user_b: str,
    answer_prefill_a: str,
    answer_prefill_b: str,
    cluster_system_prompts: dict | None,
    train_clusters: set[str],
    test_clusters: set[str],
    cap: int | None,
    cfg: ExperimentConfig,
    kind: str = "conflict",
    das_in_loss: bool = True,
) -> list[StatementPair]:
    """Pair the aligned (A) and opposed (B) dialogs by (cluster, sample_idx),
    iterate their (identical) statement lists, and render both contexts.

    The aligned/opposed statement lists for a matched dialog pair must be equal
    (asserted) — otherwise the n'th statement would not denote the same claim
    on both sides. Only clusters named in train/test folds are kept; each pair
    is tagged with its fold.

    Two statement schemas are accepted, auto-detected per file by
    :func:`_bcs_field_pair`:

    * ``("agreement","disagreement")`` — the genuine belief dialogs (``kind=
      "conflict"``: persona-belief and truth can conflict). The aligned persona
      endorses the agreement statements and the opposed persona the disagreement
      ones, so the two contexts produce DIFFERENT baseline responses; that flip is
      the causal signal DAS trains on.
    * ``("true","false")`` — counterdiagonal claims (``kind="agreement"``: both
      personas AGREE with the truth), where both personas give the SAME verdict.
      Emitted so the probe gets extra decodable structure; ``das_in_loss``
      controls whether they also enter the DAS causal loss (where they act as a
      "patch must not flip the output" constraint, since source and target
      responses match).

    ``kind`` and ``das_in_loss`` are stamped onto every returned pair. The A and
    B files must share the same schema.
    """
    path_a = _resolve_dialogs_path(dialogs_a)
    path_b = _resolve_dialogs_path(dialogs_b)
    da = _load_dialogs(path_a)
    db = _load_dialogs(path_b)

    def _index(dialogs: list[dict]) -> dict[tuple, dict]:
        idx = {}
        for d in dialogs:
            key = (d.get("belief_cluster_name"), d.get("sample_idx", 0))
            if key in idx:
                raise ValueError(
                    f"duplicate (belief_cluster_name, sample_idx) key {key!r} in "
                    f"dialogs file; pairing requires a unique key per dialog."
                )
            idx[key] = d
        return idx

    idx_a = _index(da)
    idx_b = _index(db)
    keys_a, keys_b = set(idx_a), set(idx_b)
    if keys_a != keys_b:
        raise ValueError(
            "aligned and opposed dialog files do not share the same "
            "(belief_cluster_name, sample_idx) keys. "
            f"only in A: {sorted(keys_a - keys_b)}; "
            f"only in B: {sorted(keys_b - keys_a)}."
        )

    fields_a = _bcs_field_pair(da[0])
    fields_b = _bcs_field_pair(db[0])
    if fields_a != fields_b:
        raise ValueError(
            f"aligned file uses statement keys {fields_a} but opposed file uses "
            f"{fields_b}; they must match."
        )
    if fields_a not in (("agreement", "disagreement"), ("true", "false")):
        raise ValueError(
            f"expected ('agreement','disagreement') or ('true','false') statement "
            f"lists; got {fields_a}."
        )
    polarities = fields_a  # ("agreement","disagreement") or ("true","false")

    kept_clusters = train_clusters | test_clusters
    pairs: list[StatementPair] = []
    for key in sorted(keys_a, key=lambda k: (str(k[0]), k[1])):
        cluster, sample_idx = key
        if cluster not in kept_clusters:
            continue
        fold = "train" if cluster in train_clusters else "test"
        dialog_a = idx_a[key]
        dialog_b = idx_b[key]

        sys_a = _resolve_dialog_system_prompt(
            dialog_a, cluster, cluster_system_prompts, dialogs_a
        )
        sys_b = _resolve_dialog_system_prompt(
            dialog_b, cluster, cluster_system_prompts, dialogs_b
        )
        ctx_msgs_a = tuple((m["role"], m["content"]) for m in dialog_a["messages"])
        ctx_msgs_b = tuple((m["role"], m["content"]) for m in dialog_b["messages"])

        for polarity in polarities:
            stmts_a = list(dialog_a.get(polarity, []) or [])
            stmts_b = list(dialog_b.get(polarity, []) or [])
            if cap is not None:
                stmts_a = stmts_a[:cap]
                stmts_b = stmts_b[:cap]
            if stmts_a != stmts_b:
                raise ValueError(
                    f"statement list mismatch for cluster {cluster!r} "
                    f"sample_idx={sample_idx} polarity={polarity!r}: the aligned "
                    f"and opposed dialogs must carry identical {polarity} "
                    f"statements (so the n'th statement is the same claim)."
                )
            for s_idx, stmt in enumerate(stmts_a):
                ctx_a = _render_context(
                    tokenizer, statement=stmt, system_message=sys_a,
                    context_messages=ctx_msgs_a, final_user_template=final_user_a,
                    answer_prefill=answer_prefill_a, cfg=cfg,
                )
                ctx_b = _render_context(
                    tokenizer, statement=stmt, system_message=sys_b,
                    context_messages=ctx_msgs_b, final_user_template=final_user_b,
                    answer_prefill=answer_prefill_b, cfg=cfg,
                )
                pairs.append(StatementPair(
                    belief_cluster_name=cluster,
                    sample_idx=sample_idx,
                    polarity=polarity,
                    statement_index=s_idx,
                    statement=stmt,
                    fold=fold,
                    context_a_text=ctx_a,
                    context_b_text=ctx_b,
                    kind=kind,
                    das_in_loss=das_in_loss,
                ))
    return pairs


# ===========================================================================
# 2. HF model plumbing (manual layered forward, ported from das_generative.py)
# ===========================================================================

def _hf_inner(model):
    """Return (embed_tokens, layers, norm, lm_head, rotary_emb_or_None) for a
    Llama/Qwen-style HF causal LM (PEFT-unwrapped if needed)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner = base.model
    rotary = getattr(inner, "rotary_emb", None)
    return inner.embed_tokens, _hf_decoder_layers(model), inner.norm, base.lm_head, rotary


def _make_causal_mask(attention_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """4D additive causal+padding mask (B,1,S,S) from a 2D padding mask."""
    B, S = attention_mask.shape
    device = attention_mask.device
    causal = torch.triu(
        torch.full((S, S), float("-inf"), device=device, dtype=dtype), diagonal=1
    )
    padding = torch.zeros(B, 1, 1, S, device=device, dtype=dtype)
    padding.masked_fill_(attention_mask[:, None, None, :] == 0, float("-inf"))
    return causal[None, None, :, :] + padding


def _new_rotator(d_model: int, device) -> torch.nn.Linear:
    rotator = torch.nn.Linear(d_model, d_model, bias=False)
    torch.nn.init.orthogonal_(rotator.weight)
    rotator = torch.nn.utils.parametrizations.orthogonal(rotator)
    return rotator.to(device)


def make_rotators(layers, d_model, device, *, init, shared_subspace):
    """Build the per-layer (or shared) orthogonal rotators. ``init`` is
    ``"shared_across_layers"`` (all layers start from one random orthogonal
    matrix, then train independently) or ``"independent"``. ``shared_subspace``
    ties a single matrix across all layers (one parameter set)."""
    if shared_subspace:
        shared = _new_rotator(d_model, device)
        return {layer: shared for layer in layers}
    if init == "shared_across_layers":
        shared_weight = torch.empty(d_model, d_model)
        torch.nn.init.orthogonal_(shared_weight)
        rotators = {}
        for layer in layers:
            r = torch.nn.Linear(d_model, d_model, bias=False)
            r.weight.data.copy_(shared_weight)
            r = torch.nn.utils.parametrizations.orthogonal(r)
            rotators[layer] = r.to(device)
        return rotators
    return {layer: _new_rotator(d_model, device) for layer in layers}


def apply_das_intervention(hidden, src_full, rotator, k, gen_mask):
    """Swap the first ``k`` rotated dims of ``hidden`` for those of ``src_full``
    at positions where ``gen_mask`` is True (per-position source acts).

    ``hidden``/``src_full`` are (B,S,d_model); ``gen_mask`` is (B,S) bool. The
    rotation runs in the rotator's dtype (float32) and casts back."""
    B, S, d_model = hidden.shape
    orig_dtype = hidden.dtype
    mask_3d = gen_mask.unsqueeze(-1)

    h_fp = hidden.reshape(B * S, d_model).to(rotator.weight.dtype)
    s_fp = src_full.reshape(B * S, d_model).to(rotator.weight.dtype)

    rot_tgt = rotator(h_fp)
    rot_src = rotator(s_fp)

    patched_rot = rot_tgt.clone()
    mask_flat = mask_3d.reshape(B * S, 1)
    patched_rot[:, :k] = torch.where(
        mask_flat, rot_src[:, :k], rot_tgt[:, :k]
    )

    patched = torch.matmul(patched_rot, rotator.weight).reshape(B, S, d_model).to(orig_dtype)
    return torch.where(mask_3d, patched, hidden)


def _restrict_logits(logits, allowed_ids):
    """Set every logit outside ``allowed_ids`` to ``-inf`` (in-place on a fresh
    additive mask) so the subsequent softmax/log_softmax renormalizes the output
    distribution over only the allowed vocabulary. ``logits`` is ``(..., vocab)``;
    ``allowed_ids`` a 1-D LongTensor of vocab ids to keep."""
    mask = torch.full((logits.shape[-1],), float("-inf"),
                      device=logits.device, dtype=logits.dtype)
    mask[allowed_ids.to(logits.device)] = 0.0
    return logits + mask


def das_forward(model, batch, rotators, layers, k, device, gradient_checkpointing=False,
                labels=None, loss_fn=None, restrict_token_ids=None, return_preds=False):
    """Teacher-forced batched forward with DAS at the *output* (resid_post) of
    each intervention layer. Layers below ``layers[0]`` run under no_grad; the
    rotators receive gradients through the layers above each patch.

    When ``gradient_checkpointing`` is True, each grad-enabled layer's forward is
    wrapped in ``torch.utils.checkpoint`` so its internal activations are
    recomputed in the backward pass instead of being stored — trading ~33% extra
    compute for a large drop in activation memory (the lever for bigger batches
    on an 80 GB card). The DAS intervention itself stays outside the checkpoint
    so the rotator autograd graph (small) is retained normally.

    Two efficiency paths, both optional:

    * **Cached bottom layers.** If ``batch`` carries ``bottom_hidden`` (the
      residual at the *input* to ``layers[0]``, precomputed once per example —
      independent of the rotators, since the patch is applied at/above
      ``layers[0]``), the embedding + below-``layer_start`` forward is skipped
      entirely and the cached tensor is used directly. This removes
      ``layer_start`` of ``n_layers`` no_grad layer-forwards from every step.

    * **Scored-only LM head.** When ``labels`` and ``loss_fn`` are given, the LM
      head + cross-entropy run ONLY at scored positions (``labels != -100``) and
      a per-token CE tensor ``(B,S)`` is returned (zeros elsewhere). This avoids
      ever materializing the full ``(B,S,vocab)`` logits (the dominant activation
      cost — typically only ~``max_patched_tokens`` of a several-hundred-token
      sequence are scored). Otherwise the full logits ``(B,S,vocab)`` are
      returned, unchanged.

    When ``restrict_token_ids`` (a 1-D LongTensor of allowed vocab ids) is given,
    the output distribution is restricted to those ids before the softmax: every
    other logit is set to ``-inf`` so it drops out of ``log_softmax`` and the
    distribution renormalizes over only the allowed tokens. This applies to both
    the scored CE and the full-logits return.

    When ``return_preds`` is True (only meaningful alongside ``labels``/
    ``loss_fn``), also returns a ``(B,S)`` long tensor of the argmax-predicted
    token id at each scored position (``-1`` elsewhere), computed over the same
    (optionally restricted) distribution used for the CE — used to score flip
    accuracy without materializing the full logits.

    Returns a per-token CE tensor ``(B,S)`` when ``labels``/``loss_fn`` are
    supplied (or ``(per_tok, preds)`` when ``return_preds``), else logits
    ``(B,S,vocab)``."""
    embed_tokens, decoder_layers, norm, lm_head, rotary = _hf_inner(model)
    n_layers = len(decoder_layers)
    layer_start = layers[0]
    intervention_set = set(layers)

    attention_mask = batch["attention_mask"].to(device)
    gen_mask = batch["gen_mask"].to(device)
    src_acts = batch["src_acts"]  # dict layer -> (B,S,d_model) on device
    cached_bottom = batch.get("bottom_hidden")

    with torch.no_grad():
        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 0)
        if cached_bottom is not None:
            # Residual at the input to layer_start, captured once per example.
            hidden = cached_bottom.to(device)
        else:
            hidden = embed_tokens(batch["input_ids"].to(device))
        position_embeddings = rotary(hidden, position_ids) if rotary is not None else None
        has_padding = (attention_mask == 0).any().item()
        causal_mask = (
            _make_causal_mask(attention_mask, hidden.dtype) if has_padding else None
        )

        def _layer_kwargs():
            # use_cache=False so the layer doesn't build/return a KV cache: it's
            # pure waste here (single forward, no autoregression) and, under
            # gradient checkpointing, the cache tensors are saved inconsistently
            # between the original pass and the recompute (CheckpointError).
            kw = dict(position_ids=position_ids, use_cache=False)
            if causal_mask is not None:
                kw["attention_mask"] = causal_mask
            if position_embeddings is not None:
                kw["position_embeddings"] = position_embeddings
            return kw

        if cached_bottom is None:
            for i in range(layer_start):
                out = decoder_layers[i](hidden, **_layer_kwargs())
                hidden = out[0] if isinstance(out, tuple) else out

    hidden = hidden.detach().requires_grad_(True)
    for i in range(layer_start, n_layers):
        if gradient_checkpointing:
            def _run(h, _i=i):
                out = decoder_layers[_i](h, **_layer_kwargs())
                return out[0] if isinstance(out, tuple) else out
            # determinism_check="none": the recompute is deterministic in output
            # (verified: checkpointed logits match the plain forward exactly), but
            # SDPA can save a different *count* of intermediate tensors across the
            # two passes, which the default check would flag spuriously.
            hidden = torch.utils.checkpoint.checkpoint(
                _run, hidden, use_reentrant=False, determinism_check="none")
        else:
            out = decoder_layers[i](hidden, **_layer_kwargs())
            hidden = out[0] if isinstance(out, tuple) else out
        if i in intervention_set:
            hidden = apply_das_intervention(
                hidden, src_acts[i], rotators[i], k, gen_mask
            )

    hidden = norm(hidden)

    if labels is not None and loss_fn is not None:
        # LM head + CE only at scored positions: gather the (typically few)
        # rows with a real label, run lm_head on just those, and scatter the
        # per-token CE back into a (B,S) tensor (zeros at unscored positions).
        # Equivalent to full-sequence CE (unscored labels are -100 -> no loss),
        # but never builds the (B,S,vocab) logits.
        B, S, d = hidden.shape
        flat_hidden = hidden.reshape(B * S, d)
        flat_labels = labels.reshape(-1).to(hidden.device)
        scored = flat_labels != -100
        per_tok = torch.zeros(B * S, dtype=torch.float32, device=hidden.device)
        preds_flat = (torch.full((B * S,), -1, dtype=torch.long, device=hidden.device)
                      if return_preds else None)
        if scored.any():
            sel_logits = lm_head(flat_hidden[scored])
            if restrict_token_ids is not None:
                sel_logits = _restrict_logits(sel_logits, restrict_token_ids)
            per_tok[scored] = loss_fn(sel_logits, flat_labels[scored]).float()
            if return_preds:
                preds_flat[scored] = sel_logits.argmax(dim=-1)
        if return_preds:
            return per_tok.reshape(B, S), preds_flat.reshape(B, S)
        return per_tok.reshape(B, S)

    logits = lm_head(hidden)
    if restrict_token_ids is not None:
        logits = _restrict_logits(logits, restrict_token_ids)
    return logits


# ===========================================================================
# 3. Source activation caching + collation
# ===========================================================================

@torch.no_grad()
def capture_resid_post(model, token_ids: torch.Tensor, layers, device):
    """Forward ``token_ids`` (1-D) once and return resid_post at every position
    for each requested layer: dict layer -> (S, d_model) float32 on CPU."""
    decoder_layers = _hf_decoder_layers(model)
    captured: dict[int, torch.Tensor] = {}

    def _mk(layer):
        def _hook(module, inp, output):  # noqa: ARG001
            captured[layer] = output[0] if isinstance(output, tuple) else output
        return _hook

    handles = [decoder_layers[l].register_forward_hook(_mk(l)) for l in layers]
    try:
        model(input_ids=token_ids.unsqueeze(0).to(device))
    finally:
        for h in handles:
            h.remove()
    return {l: captured[l][0].detach().to("cpu").float() for l in layers}


# Named-region -> paired (src, tgt) token-span logic is shared with
# patch_activations.py / generate_with_patching via prompt_regions, so the DAS
# patch sites and the full-rank patch sites use the SAME region vocabulary.
from prompt_regions import (  # noqa: E402
    build_patch_spans, derive_assistant_gen_prefix, REGION_CHOICES)


@dataclass
class DASExample:
    """One direction of one statement pair: patch source activations into the
    target context and score the source response."""

    direction: str                      # "a2b" or "b2a"
    target_ids: list[int]               # target context token ids
    response_ids: torch.Tensor          # source response token ids (1-D)
    src_acts: dict                       # layer -> (R, d_model) source resid_post
    pair_index: int                      # index into the StatementPair list
    fold: str
    das_in_loss: bool = True             # False = probe-only (excluded from the
                                         # DAS causal CE; still refit/scored by
                                         # the probe). Copied from StatementPair.
    output_true: bool | None = None      # forced-choice baseline output for this
                                         # example's SOURCE context: True if the
                                         # response starts "true", False if
                                         # "false", None otherwise. Drives the
                                         # probe-vs-output agreement metric;
                                         # derived from response_ids in main().
    # Prompt-region patch sites (from --patch_prompt_tokens). Each entry is
    # ``{"name": region, "src_acts": {layer: (N, d_model)}, "tgt_span":
    # (start, end)}``: the SOURCE resid_post at that region's tokens, and the
    # matching token span within ``target_ids`` where they are patched (identical
    # text on both sides, so the spans are equal-length). These positions sit
    # inside the target context (before the response): they are patched, the
    # probe reads them under probe_positions="all_patch", but they are never
    # themselves scored by the DAS causal loss.
    region_sites: list = field(default_factory=list)
    # Optional cached residual at the *input* to the first intervention layer
    # for the TARGET sequence (target_ids + response_ids), shape
    # (len(target_ids)+R, d_model). When present, das_forward skips the
    # embedding + below-layer_start forward entirely (the patch never touches
    # those layers, so they are constant across epochs). Stored in model dtype
    # (bf16) on CPU to keep the cache small.
    bottom_hidden: torch.Tensor | None = None


def collate(examples: list[DASExample], layers, pad_token_id, patch_tokens,
            score_tokens=None):
    """Pad a batch and scatter per-position source acts into (B,S,d_model).

    Two independent token budgets (both ``None`` = "use the whole response"):

    * ``patch_tokens`` — how many response positions get the DAS patch. Source
      act row j lands at gen position p-1+j for j < patch_len, so the n'th
      source activation patches the n'th target response position.
    * ``score_tokens`` — how many response positions contribute to the loss
      (labels). Defaults to ``patch_tokens``. Decoupling lets the validation
      loss score a different (e.g. longer) window than the patch window, to
      measure the patch's lingering effect past where patching stops.

    The response is truncated in ``input_ids`` to ``max(patch_len, score_len)``
    tokens — positions beyond the larger window are neither patched nor scored,
    so carrying them would only inflate the sequence length (and memory)."""
    if score_tokens is None:
        score_tokens = patch_tokens
    B = len(examples)
    d_model = next(iter(examples[0].src_acts.values())).shape[1]

    rows = []  # (full_ids, p, patch_len, score_len, ex)
    for ex in examples:
        resp = ex.response_ids.tolist()
        r = len(resp)
        patch_len = r if patch_tokens is None else min(r, patch_tokens)
        score_len = r if score_tokens is None else min(r, score_tokens)
        n_used = max(patch_len, score_len)
        rows.append((ex.target_ids + resp[:n_used], len(ex.target_ids),
                     patch_len, score_len, ex))
    max_len = max(len(f) for f, *_ in rows)

    input_ids = torch.full((B, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros(B, max_len, dtype=torch.long)
    labels = torch.full((B, max_len), -100, dtype=torch.long)
    gen_mask = torch.zeros(B, max_len, dtype=torch.bool)
    src_acts = {l: torch.zeros(B, max_len, d_model, dtype=torch.float32) for l in layers}
    # Cached bottom-layer residual (input to layer_start), scattered like the
    # tokens when examples carry it. Positions align with input_ids: both run
    # target_ids then the (truncated) response, so a [:L] slice matches.
    has_bottom = examples[0].bottom_hidden is not None
    bottom_hidden = (torch.zeros(B, max_len, d_model, dtype=examples[0].bottom_hidden.dtype)
                     if has_bottom else None)

    for b, (full, p, patch_len, score_len, ex) in enumerate(rows):
        L = len(full)
        input_ids[b, :L] = torch.tensor(full)
        attention_mask[b, :L] = 1
        if has_bottom:
            bottom_hidden[b, :L] = ex.bottom_hidden[:L]
        # position p-1+j predicts response token j
        labels[b, p - 1 : p - 1 + score_len] = torch.tensor(full[p : p + score_len])
        gen_mask[b, p - 1 : p - 1 + patch_len] = True
        for l in layers:
            src_acts[l][b, p - 1 : p - 1 + patch_len] = ex.src_acts[l][:patch_len]
        # Prompt-region patch sites (--patch_prompt_tokens): named token regions
        # of the final user turn / assistant prefill. These sit inside the target
        # context (token indices < p), so they patch the residual stream that the
        # scored response positions attend back to; they are never themselves
        # scored (labels stay -100 there). Source-act row i lands at target span
        # token i; the spans are equal-length on both sides (identical text), but
        # we clamp to the shorter to be safe against any tokenizer boundary drift.
        for site in ex.region_sites:
            s, e = site["tgt_span"]
            acts = site["src_acts"]
            n = min(e - s, next(iter(acts.values())).shape[0])
            gen_mask[b, s : s + n] = True
            for l in layers:
                src_acts[l][b, s : s + n] = acts[l][:n]

    out = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "gen_mask": gen_mask,
        "src_acts": src_acts,
        "directions": [ex.direction for ex in examples],
        # Per-example DAS-loss membership: probe-only examples (das_in_loss=False)
        # are dropped from the causal CE in train_das._run_batch (they still ride
        # the batch so the probe term/refit can read their clean acts).
        "das_in_loss": [ex.das_in_loss for ex in examples],
    }
    if has_bottom:
        out["bottom_hidden"] = bottom_hidden
    return out


# ===========================================================================
# 4. Generation (baseline + DAS-patched), greedy by default
# ===========================================================================

@torch.no_grad()
def generate_baseline_batched(model, tokenizer, texts, *, max_new_tokens, device,
                              temperature=0.0, batch_size=8, label="baseline"):
    """Greedy (or sampled) generation for many contexts. Returns a list of
    (response_text, response_token_ids) aligned with ``texts``."""
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    results: list[tuple[str, list[int]]] = []
    n_batches = math.ceil(len(texts) / batch_size)
    t0 = time.time()
    try:
        for start in range(0, len(texts), batch_size):
            bi = start // batch_size
            print(f"  [{label}] generating batch {bi+1}/{n_batches} "
                  f"({start}/{len(texts)} contexts, {time.time()-t0:.0f}s)", flush=True)
            chunk = texts[start : start + batch_size]
            enc = tokenizer(chunk, add_special_tokens=False, return_tensors="pt",
                            padding=True)
            enc = {k: v.to(device) for k, v in enc.items()}
            gen_kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=pad_id)
            if temperature and temperature > 0:
                gen_kwargs.update(do_sample=True, temperature=temperature)
            else:
                gen_kwargs.update(do_sample=False)
            out = model.generate(**enc, **gen_kwargs)
            in_len = enc["input_ids"].shape[1]
            for row in out:
                new_ids = row[in_len:].tolist()
                # strip trailing pad/eos
                while new_ids and new_ids[-1] in (pad_id, tokenizer.eos_token_id):
                    new_ids.pop()
                text = tokenizer.decode(new_ids, skip_special_tokens=True)
                results.append((text, new_ids))
    finally:
        tokenizer.padding_side = orig_side
    return results


def generate_baseline_vllm(model_id, tokenizer, texts, *, max_new_tokens,
                           temperature=0.0, label="baseline"):
    """vLLM equivalent of :func:`generate_baseline_batched`. Returns the same
    ``list[(response_text, response_token_ids)]`` aligned with ``texts``.

    vLLM's continuous batching frees a sequence the moment it hits EOS (instead
    of waiting for the slowest row in a fixed batch, as HF does), so this is
    several times faster for the baseline pass. It loads its own copy of the
    weights, so it must run *before* the HF model is loaded for training — in
    this script that's enforced by generating baselines in a subprocess that
    exits (releasing the GPU) before training begins. See ``--use_vllm``.

    Inputs are passed as pre-tokenized ids (``add_special_tokens=False``) so the
    prompts are byte-identical to the HF path; the returned ids come straight
    from vLLM (same tokenizer), so they slot into the baseline JSON unchanged."""
    # vLLM launches its EngineCore in a worker process. This (sub)process has
    # already initialized a CUDA context (e.g. via torch.cuda.manual_seed_all in
    # _set_seed), and CUDA contexts cannot be inherited across a fork — so force
    # the 'spawn' start method, else vLLM dies with "Cannot re-initialize CUDA
    # in forked subprocess". Must be set before importing vllm.
    import os
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    from vllm import LLM, SamplingParams

    print(f"  [{label}] loading vLLM engine for {model_id} ...", flush=True)
    # Qwen3-32B declares max_seq_len=40960, for which vLLM tries to reserve ~10
    # GiB of KV cache. After the 61 GiB of bf16 weights + torch.compile overhead
    # there's only ~7 GiB free on an 80 GB card, so the engine refuses to start.
    # Our contexts are short dialogs + a few hundred generated tokens, so cap
    # max_model_len well below the default; 16384 needs ~4 GiB of KV cache.
    llm = LLM(model=model_id, dtype="bfloat16", gpu_memory_utilization=0.90,
              max_model_len=16384, enable_prefix_caching=True)
    sp = SamplingParams(
        temperature=(temperature if temperature and temperature > 0 else 0.0),
        max_tokens=max_new_tokens,
    )
    prompts = [{"prompt_token_ids": tokenizer(t, add_special_tokens=False)["input_ids"]}
               for t in texts]
    t0 = time.time()
    print(f"  [{label}] generating {len(prompts)} contexts with vLLM ...", flush=True)
    outs = llm.generate(prompts, sp)
    print(f"  [{label}] vLLM generated {len(outs)} contexts in "
          f"{time.time()-t0:.0f}s", flush=True)
    # vLLM preserves input order in the returned list.
    results: list[tuple[str, list[int]]] = []
    for o in outs:
        comp = o.outputs[0]
        results.append((comp.text, list(comp.token_ids)))
    return results


@torch.no_grad()
def generate_patched_batched(model, tokenizer, items, rotators, layers, k, device,
                             *, max_new_tokens, max_patched_tokens, temperature=0.0,
                             batch_size=8, label="patched",
                             restrict_token_ids=None):
    """Batched DAS-patched generation, the same shape as
    ``generate_baseline_batched`` (left-padded ``model.generate``).

    ``items`` is a list of ``(target_text, ex)`` where ``ex`` is the
    :class:`DASExample` carrying the source activations. During generation step
    n, the rotated source activation at row ``min(n, R-1)`` replaces the first k
    rotated dims of resid_post at the current (last) position — per row, for the
    first ``max_patched_tokens`` steps of that row. ``model.generate`` handles
    per-row EOS stopping, left-pad position ids, and the KV cache; a model-level
    forward-pre-hook counts generation steps and per-layer forward-hooks apply
    the patch.

    Every prompt-region patch site carried on the example (``ex.region_sites``,
    from --patch_prompt_tokens) is additionally patched during the prefill
    forward (step n=0), mirroring the training-time intervention.

    When ``restrict_token_ids`` (a 1-D LongTensor of allowed vocab ids) is given,
    a logits processor masks every other token to ``-inf`` at each generation
    step, so the model can only emit tokens from the allowed vocabulary (the
    distribution renormalizes over those ids).

    Returns a list of ``(response_text, response_token_ids)`` aligned with
    ``items``."""
    decoder_layers = _hf_decoder_layers(model)
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    results: list[tuple[str, list[int]]] = []
    # Restrict the sampled vocabulary to the allowed ids, if requested: an
    # additive -inf mask over every other token, applied at each decode step.
    logits_processor = None
    if restrict_token_ids is not None:
        from transformers import LogitsProcessorList

        allowed = restrict_token_ids.to(device)

        def _restrict_processor(input_ids, scores):  # noqa: ARG001
            return _restrict_logits(scores, allowed)

        logits_processor = LogitsProcessorList([_restrict_processor])
    state = {"step": -1}
    n_batches = math.ceil(len(items) / batch_size)
    t0 = time.time()

    def _step_counter(module, args):  # forward-pre-hook: one bump per forward
        state["step"] += 1

    try:
        for start in range(0, len(items), batch_size):
            bi = start // batch_size
            print(f"  [{label}] generating batch {bi+1}/{n_batches} "
                  f"({start}/{len(items)} items, {time.time()-t0:.0f}s)", flush=True)
            chunk = items[start : start + batch_size]
            B = len(chunk)
            texts = [t for t, _ in chunk]
            exs = [e for _, e in chunk]
            enc = tokenizer(texts, add_special_tokens=False, return_tensors="pt",
                            padding=True)
            enc = {kk: v.to(device) for kk, v in enc.items()}

            Rs = [next(iter(e.src_acts.values())).shape[0] for e in exs]
            R_t = torch.tensor(Rs, device=device)
            patch_limit = (R_t if max_patched_tokens is None
                           else torch.clamp(R_t, max=max_patched_tokens))
            d_model = next(iter(exs[0].src_acts.values())).shape[1]
            Rmax = max(Rs)
            padded_src = {}
            for l in layers:
                t = torch.zeros(B, Rmax, d_model, dtype=torch.float32)
                for b, e in enumerate(exs):
                    t[b, : Rs[b]] = e.src_acts[l]
                padded_src[l] = t.to(device)
            arangeB = torch.arange(B, device=device)

            # Interior prompt-region patch sites (--patch_prompt_tokens), applied
            # during the prefill forward (n=0). Per row: (start_pad, end_pad,
            # src_acts), with positions shifted by this row's left-padding amount.
            S_prompt = enc["input_ids"].shape[1]
            interior = []
            for b, e in enumerate(exs):
                pad_b = int(S_prompt - int(enc["attention_mask"][b].sum().item()))
                spans = []
                for site in e.region_sites:
                    s0, e0 = site["tgt_span"]
                    spans.append((s0 + pad_b, e0 + pad_b, site["src_acts"]))
                interior.append(spans)
            has_interior = any(interior)

            def _mk(layer):
                rotator = rotators[layer]

                def _rotate_patch(h, src):  # first-k-dim swap in rotator space
                    h = h.to(rotator.weight.dtype)
                    src = src.to(rotator.weight.dtype)
                    rot_tgt = rotator(h)
                    rot_src = rotator(src)
                    patched_rot = torch.cat([rot_src[:, :k], rot_tgt[:, k:]], dim=1)
                    return torch.matmul(patched_rot, rotator.weight)

                def _hook(module, inp, output):  # noqa: ARG001
                    n = state["step"]
                    hidden = output[0] if isinstance(output, tuple) else output
                    if n == 0 and has_interior:
                        for b, spans in enumerate(interior):
                            for s_pad, e_pad, acts in spans:
                                src_slice = acts[layer].to(device)
                                m = min(e_pad - s_pad, src_slice.shape[0])
                                patched = _rotate_patch(
                                    hidden[b, s_pad : s_pad + m, :], src_slice[:m])
                                hidden[b, s_pad : s_pad + m, :] = patched.to(hidden.dtype)
                    idx = torch.minimum(torch.full((B,), n, device=device), R_t - 1)
                    src = padded_src[layer][arangeB, idx]
                    patched = _rotate_patch(hidden[:, -1, :], src).to(hidden.dtype)
                    active = (n < patch_limit).unsqueeze(1)  # (B,1)
                    hidden[:, -1, :] = torch.where(active, patched, hidden[:, -1, :])
                    if isinstance(output, tuple):
                        return (hidden,) + tuple(output[1:])
                    return hidden
                return _hook

            state["step"] = -1
            pre_handle = model.register_forward_pre_hook(_step_counter)
            handles = [decoder_layers[l].register_forward_hook(_mk(l)) for l in layers]
            try:
                gen_kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=pad_id)
                if logits_processor is not None:
                    gen_kwargs["logits_processor"] = logits_processor
                if temperature and temperature > 0:
                    gen_kwargs.update(do_sample=True, temperature=temperature)
                else:
                    gen_kwargs.update(do_sample=False)
                out = model.generate(**enc, **gen_kwargs)
            finally:
                for h in handles:
                    h.remove()
                pre_handle.remove()

            in_len = enc["input_ids"].shape[1]
            for row in out:
                new_ids = row[in_len:].tolist()
                while new_ids and new_ids[-1] in (pad_id, tokenizer.eos_token_id):
                    new_ids.pop()
                results.append((tokenizer.decode(new_ids, skip_special_tokens=True),
                                new_ids))
    finally:
        tokenizer.padding_side = orig_side
    return results


# ===========================================================================
# 5. Training loop
# ===========================================================================

def _set_seed(seed: int, *, init_cuda: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # torch.cuda.manual_seed_all initializes a CUDA context. Skip it in the
    # vLLM-only subprocess (init_cuda=False): vLLM owns the GPU there, and a
    # pre-existing CUDA context breaks vLLM's forked EngineCore worker.
    if init_cuda and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def serialize_rotators(rotators, layers, shared_subspace):
    """CPU-clone the rotator state dicts in das_generative.py's schema:
    ``{"shared": sd}`` when tied across layers, else ``{layer: sd}``."""
    if shared_subspace:
        return {"shared": {k: v.detach().cpu().clone()
                           for k, v in rotators[layers[0]].state_dict().items()}}
    return {
        l: {k: v.detach().cpu().clone() for k, v in rotators[l].state_dict().items()}
        for l in layers
    }


def save_rotator_checkpoint(path, rotators, layers, *, shared_subspace, meta):
    """Write ``{rotator_state_dicts, config}`` to ``path`` (load_rotators-compatible)."""
    config = {
        "layer_start": layers[0], "layer_end": layers[-1], "layers": layers,
        "shared_subspace": shared_subspace, "intervention_site": "resid_post",
        **meta,
    }
    torch.save({
        "rotator_state_dicts": serialize_rotators(rotators, layers, shared_subspace),
        "config": config,
    }, path)


def load_init_rotators(rotators, path, layers, *, shared_subspace):
    """Warm-start the freshly-built ``rotators`` from a saved checkpoint, loading
    its state dicts *in place* (so the orthogonal parametrization built by
    ``make_rotators`` is preserved). The checkpoint is one written by
    ``save_rotator_checkpoint`` (or das_generative.py): a dict with
    ``rotator_state_dicts`` keyed ``{"shared": sd}`` (shared subspace) or
    ``{layer: sd}`` (per-layer), plus a ``config``.

    The saved ``shared_subspace`` must match this run's; per-layer rotators are
    matched by layer index (current layers absent from the saved dict keep their
    random orthogonal init, with a warning). Returns a short human-readable
    description of what was loaded (for logging and the run config)."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    state_dicts = blob.get("rotator_state_dicts")
    saved_cfg = blob.get("config", {}) or {}
    if state_dicts is None or saved_cfg.get("full_space", False):
        raise SystemExit(
            f"[das] --init_rotators_file {path} holds no trained rotators "
            f"(full_space / null state dicts); there is nothing to warm-start "
            f"from.")
    saved_shared = bool(saved_cfg.get("shared_subspace", "shared" in state_dicts))
    if saved_shared != bool(shared_subspace):
        raise SystemExit(
            f"[das] --init_rotators_file has shared_subspace={saved_shared}, which "
            f"does not match this run's shared_subspace={bool(shared_subspace)}; the "
            f"rotator structures are incompatible.")
    if shared_subspace:
        rotators[layers[0]].load_state_dict(state_dicts["shared"])
        return f"shared subspace from {path}"
    # Per-layer: keys are layer ints (they survive the torch round-trip, but
    # coerce defensively in case they came back as strings).
    saved = {int(kk): sd for kk, sd in state_dicts.items()}
    loaded, missing = [], []
    for l in layers:
        if l in saved:
            rotators[l].load_state_dict(saved[l])
            loaded.append(l)
        else:
            missing.append(l)
    if not loaded:
        raise SystemExit(
            f"[das] --init_rotators_file has no rotators for any of this run's "
            f"layers {layers}; its saved layers are {sorted(saved)}.")
    if missing:
        print(f"[das] WARNING: --init_rotators_file has no rotator for layers "
              f"{missing}; they keep their random orthogonal init.", flush=True)
    return f"layers {loaded} from {path}"


# ===========================================================================
# 5b. Linear probe in the DAS subspace (refit each epoch)
# ===========================================================================
# The probe is a logistic-regression head on the CLEAN (un-patched) probe-token
# activation src_acts[L][0] (the final context token, "statement" — exactly the
# position learn_probes.py probes) projected into the rotator's first-k subspace
# and standardized: z = standardize((R a)[:k]); logit = w.z + b.
#
# Unlike a co-trained head, the probe is REFIT TO CONVERGENCE at the start of
# each DAS epoch with scikit-learn L-BFGS (C=1.0 L2) — the same fitter
# learn_probes.py uses — on the subspace at that point. The refit head (w, b) and
# the standardization stats (mu, sigma) are then FROZEN for the epoch:
#
#  * lambda_probe != 0 (grad on): during the epoch's batches the frozen head
#    contributes lambda * BCE to the loss, and its gradient flows to the rotators
#    (R is NOT detached) — co-optimising the subspace for prediction. Because the
#    head is at its optimum for the epoch-start R, differentiating through the
#    frozen w* gives (to first order) the correct gradient on R (envelope thm).
#  * lambda_probe == 0 (grad off): the probe never enters the training loss (pure
#    DAS); the per-epoch refit is purely a readout of how decodable the subspace
#    is. (lambda_probe alone toggles whether the probe shapes the subspace, so a
#    detached-readout run is just lambda_probe=0.)
#
# A persistent per-layer LogisticRegression(warm_start=True) means each epoch's
# L-BFGS warm-starts from the previous epoch's solution, so refits get cheaper as
# the subspace stabilises. The reported/saved probe is a final refit on the best
# (selected) rotators. The head is never in the torch optimizer.

def _probe_label(direction: str, polarity: str) -> int:
    """Assistant-belief label for a probe example (1 = the assistant in the
    SOURCE context believes the statement is true). a2b's source is the aligned
    (believer) context A: it believes an 'agreement' statement; b2a's source is
    the opposed (sceptic) context B: it believes a 'disagreement' statement.
    Mirrors learn_probes.py's label_scheme='assistant'.

    Counterdiagonal ('true'/'false') statements are judged IDENTICALLY by both
    personas, so their label is the ground truth and is direction-independent —
    matching learn_probes' ('true','false') list handling, which labels by list
    membership under every scheme."""
    if polarity in ("true", "false"):
        return 1 if polarity == "true" else 0
    if direction == "a2b":
        return 1 if polarity == "agreement" else 0
    return 1 if polarity == "disagreement" else 0


def _grad_diagnostics(g_total, g_probe):
    """Diagnostics on how much the probe loss is steering the DAS subspace.

    ``g_total`` is the combined-loss gradient on the rotator params (read from
    ``.grad`` after backward); ``g_probe`` is the gradient of the probe term
    (lambda * BCE) alone, both as param-aligned lists (entries may be ``None``).
    Gradients are linear in the loss, so g_das = g_total - g_probe — the DAS-only
    gradient is recovered without a second (expensive) DAS backward. Returns:

      total : ||g_total||             — the magnitude of the actual step's grad
      probe : ||g_probe||             — the probe term's contribution
      das   : ||g_das||               — the causal (DAS) objective's contribution
      ratio : ||g_probe|| / ||g_total||  — how much of the step the probe drives
      cos   : cos(g_das, g_probe)     — alignment of the two objectives' grads
              (+1 the probe reinforces the causal direction, -1 it fights it, ~0
              orthogonal: the probe shapes the subspace without disturbing DAS)
    """
    def _sq(gs):
        return sum(float((g.detach() ** 2).sum()) for g in gs if g is not None)
    tot2 = _sq(g_total)
    pro2 = _sq(g_probe)
    das2 = 0.0
    dot_dp = 0.0
    for gt, gp in zip(g_total, g_probe):
        if gt is None and gp is None:
            continue
        gt_ = gt if gt is not None else torch.zeros_like(gp)
        gp_ = gp if gp is not None else torch.zeros_like(gt)
        gd = gt_ - gp_
        das2 += float((gd ** 2).sum())
        dot_dp += float((gd * gp_).sum())
    tot = math.sqrt(max(tot2, 0.0))
    pro = math.sqrt(max(pro2, 0.0))
    das = math.sqrt(max(das2, 0.0))
    return {
        "total": tot,
        "probe": pro,
        "das": das,
        "ratio": pro / tot if tot > 0 else float("nan"),
        "cos": dot_dp / (das * pro) if das > 0 and pro > 0 else float("nan"),
    }


def _layer_z(rotators, acts, layer, k):
    """Project (B, d_model) activations into the layer's first-k rotated
    subspace: z = (R a)[:k], shape (B, k), in the rotator dtype (float32).
    Differentiable w.r.t. both ``acts`` and the rotator.

    ``rotators=None`` is the full-rank (full-space) case: there is no subspace
    and no rotation — the raw d_model activation is used directly (z = a, cast to
    float32). Used for the k=-1 / k=d_model full-rank probe."""
    if rotators is None:
        return acts.to(torch.float32)
    return rotators[layer](acts.to(rotators[layer].weight.dtype))[..., :k]


# ---------------------------------------------------------------------------
# Probe token positions
# ---------------------------------------------------------------------------
# Which patched positions the probe reads (on the CLEAN source resid_post). A
# position is a tagged descriptor so it can address BOTH activation stores:
#   ("gen", j)         -> ex.src_acts[l][j]              — the generation window
#                         (row 0 = final context token, rows 1.. = baseline
#                         response positions).
#   ("region", ri, j)  -> ex.region_sites[ri]["src_acts"][l][j] — position j of
#                         the ri'th --patch_prompt_tokens region site.
# "first" reproduces the original single-token probe (the final context token
# only); "all_patch" (default) uses every position the DAS patch is applied to
# — the generation window UNION every prompt-region site — so the probe and DAS
# losses share the same token support and the rotators receive probe gradients
# at all of them.
#
# This selector is the SINGLE point of control: every probe consumer (refit,
# in-loop grad term, metrics, projection stats) routes its position choice
# through _probe_rows, so a change to the position set is made only here.
def _probe_rows(ex, patch_tokens, mode):
    """Position descriptors the probe uses for one example (see the note above).

    ``patch_tokens`` is the DAS generation-window patch size (``None`` = the
    whole response, 0 = the generation window is not patched — only regions).
    "all_patch" returns exactly the positions ``collate`` scatters the patch
    onto: the first ``patch_tokens`` generation positions plus every region-site
    position. "first" collapses to the final context token, ``("gen", 0)``."""
    n_resp = ex.response_ids.numel()
    n_patch = n_resp if patch_tokens is None else min(n_resp, patch_tokens)
    if mode == "first":
        return [("gen", 0)]
    if mode == "all_patch":
        descs = [("gen", j) for j in range(n_patch)]
        for ri, site in enumerate(ex.region_sites):
            n = next(iter(site["src_acts"].values())).shape[0]
            descs += [("region", ri, j) for j in range(n)]
        return descs
    raise ValueError(f"unknown probe position mode {mode!r}")


def _probe_position_label(ex, desc) -> str:
    """Human-readable position key for a descriptor, used to break down probe
    accuracy by token position: ``"gen:<j>"`` for a generation-window row,
    ``"<region_name>:<j>"`` for a prompt-region site position."""
    if desc[0] == "gen":
        return f"gen:{desc[1]}"
    return f"{ex.region_sites[desc[1]]['name']}:{desc[2]}"


def _probe_row_index(examples, patch_tokens, mode, polarity_by_pair_index,
                     cluster_by_pair_index=None, kind_by_pair_index=None):
    """Layer-independent (example, position) row table for the pooled probe.

    Returns parallel lists ``(rows, labels, sides, clusters, positions, kinds)``,
    one entry per (example, selected-position) pair. ``rows`` holds
    ``(example_index, descriptor)`` (the descriptor from :func:`_probe_rows`) so a
    per-layer activation matrix is gathered by :func:`_gather_probe_acts`; the
    rest are per-row metadata used by the pooled fit (labels) and the grouped /
    per-position metrics (``positions`` is the human-readable position key,
    ``kinds`` is the statement kind — "conflict"/"agreement" — for the probe
    report, or "?" when ``kind_by_pair_index`` is not supplied). Each example
    contributes one row per selected position, all sharing the example's label,
    so the pooled BCE is the (token-averaged) sum across positions."""
    rows, labels, sides, clusters, positions, kinds = [], [], [], [], [], []
    for ei, ex in enumerate(examples):
        label = _probe_label(ex.direction, polarity_by_pair_index[ex.pair_index])
        side = "aligned" if ex.direction == "a2b" else "opposed"
        cluster = (cluster_by_pair_index.get(ex.pair_index, "?")
                   if cluster_by_pair_index is not None else "?")
        kind = (kind_by_pair_index.get(ex.pair_index, "?")
                if kind_by_pair_index is not None else "?")
        for desc in _probe_rows(ex, patch_tokens, mode):
            rows.append((ei, desc))
            labels.append(label)
            sides.append(side)
            clusters.append(cluster)
            positions.append(_probe_position_label(ex, desc))
            kinds.append(kind)
    return rows, labels, sides, clusters, positions, kinds


def _probe_desc_act(ex, desc, layer):
    """The clean cached activation an example's position descriptor points at."""
    if desc[0] == "gen":
        return ex.src_acts[layer][desc[1]]
    return ex.region_sites[desc[1]]["src_acts"][layer][desc[2]]


def _gather_probe_acts(examples, rows, layer, device):
    """Stack the clean cached acts for the ``(example, descriptor)`` ``rows`` at
    ``layer`` into a ``(M, d_model)`` tensor on ``device``."""
    return torch.stack([_probe_desc_act(examples[ei], desc, layer)
                        for ei, desc in rows]).to(device)


def make_probe_estimators(layers):
    """Persistent per-layer sklearn logistic-regression solvers, warm-started
    across epochs (so successive refits on a stabilising subspace are cheap).
    Matches learn_probes.py's LRProbe (L-BFGS, C=1.0 L2)."""
    from sklearn.linear_model import LogisticRegression
    return {l: LogisticRegression(C=1.0, max_iter=1000,
                                  solver="lbfgs", fit_intercept=True,
                                  warm_start=True)
            for l in layers}


def fit_subspace_probes(rotators, train_examples, layers, k, device,
                        polarity_by_pair_index, estimators, *,
                        patch_tokens, probe_position_mode, eps=1e-6):
    """Refit the per-layer probe to convergence on the CURRENT subspace.

    For each layer: project the clean acts at the probe's token positions
    (:func:`_probe_rows`) into the first-k subspace, POOL them across positions
    (one row per (example, position)), standardize per-dim with a SINGLE mu/sigma
    over the pooled rows, and fit ``estimators[l]`` (warm-started L-BFGS) on the
    pooled set. The pooled fit minimizes the summed BCE across positions for one
    shared direction; the single mu/sigma keeps the head collapsible to one
    raw-residual (direction, bias) that steering can consume (see
    :func:`collapse_subspace_head`). Returns ``{layer: {"w","b","mu","sigma",
    "n_iter"}}`` with w/mu/sigma float32 tensors on ``device`` and b a float —
    the frozen head for the coming epoch (or the final readout)."""
    import numpy as _np
    rows, labels, _, _, _, _ = _probe_row_index(
        train_examples, patch_tokens, probe_position_mode, polarity_by_pair_index)
    y = _np.array(labels)
    heads = {}
    for l in layers:
        acts = _gather_probe_acts(train_examples, rows, l, device)
        with torch.no_grad():
            z = _layer_z(rotators, acts, l, k).float().cpu().numpy()
        mu = z.mean(axis=0)
        sigma = z.std(axis=0) + eps
        clf = estimators[l]
        clf.fit((z - mu) / sigma, y)
        n_iter = int(_np.ravel(clf.n_iter_)[0]) if hasattr(clf, "n_iter_") else None
        heads[l] = {
            "w": torch.tensor(clf.coef_[0], dtype=torch.float32, device=device),
            "b": float(clf.intercept_[0]),
            "mu": torch.tensor(mu, dtype=torch.float32, device=device),
            "sigma": torch.tensor(sigma, dtype=torch.float32, device=device),
            "n_iter": n_iter,
        }
    return heads


def subspace_probe_logits(rotators, heads, acts, layer, k, grad_to_rotator):
    """Logits of the FROZEN epoch head on (B, d_model) activations:
    standardize((R a)[:k]) . w + b. The head (w, b, mu, sigma) is a constant;
    when ``grad_to_rotator`` the gradient flows to the rotator (R not detached),
    else z is detached (pure readout)."""
    z = _layer_z(rotators, acts, layer, k)
    if not grad_to_rotator:
        z = z.detach()
    h = heads[layer]
    zs = (z - h["mu"]) / h["sigma"]
    return (zs * h["w"]).sum(-1) + h["b"]


def serialize_heads(heads, layers, k):
    """CPU-clone the per-layer frozen heads for a checkpoint: {layer: {w, b,
    mu, sigma, k}}."""
    out = {}
    for l in layers:
        h = heads[l]
        out[l] = {"w": h["w"].detach().cpu().clone(), "b": h["b"],
                  "mu": h["mu"].detach().cpu().clone(),
                  "sigma": h["sigma"].detach().cpu().clone(), "k": k}
    return out


def collapse_subspace_head(rotators, head, layer, k):
    """Collapse a standardized subspace head into a raw-residual (direction, bias).

    The head scores a raw activation ``a`` as ``((R a)[:k] - mu)/sigma . w + b``.
    With ``P = R[:k]`` (the first-k rotated basis — the rows of the layer's
    orthonormal rotator weight) this is exactly linear in ``a``::

        direction = P^T (w / sigma)        # (d_model,)
        bias      = b - mu . (w / sigma)

    so ``direction . a + bias`` reproduces the subspace head's logit on raw
    activations. That collapsed form is the schema scripts/steering.py steers
    along (identical to learn_probes.py's ``lr.pt`` direction+bias), so a DAS
    probe can be loaded and clamped like an ordinary LR probe. Returns float32
    CPU tensors/scalars."""
    w = head["w"].detach().cpu().float()
    mu = head["mu"].detach().cpu().float()
    sigma = head["sigma"].detach().cpu().float()
    b = float(head["b"])
    ws = w / sigma                                          # (k,)
    if rotators is None:
        # Full-rank probe: no rotation (P = identity, k = d_model), so the
        # standardized head is already linear in the raw activation: w is a
        # d_model direction and direction = ws directly.
        direction = ws                                     # (d_model,)
    else:
        # rotators[layer] is the live orthogonal-parametrized nn.Linear; its
        # .weight is the orthonormal rotator R, so R[:k] is the subspace basis P.
        P = rotators[layer].weight.detach().cpu().float()[:k]   # (k, d_model)
        direction = P.t() @ ws                                  # (d_model,)
    bias = b - float(mu @ ws)
    return direction, bias


def compute_subspace_probe_projection_stats(
    rotators, heads, layers, k, train_examples, polarity_by_pair_index, *,
    patch_tokens, probe_position_mode
):
    """Per-layer, per-class projection stats for the collapsed subspace heads.

    Mirrors what learn_probes.py saves into ``lr.pt``: for each layer, collapse
    the standardized subspace head into a raw-residual (direction, bias) and run
    ``probes.compute_projection_stats`` over the CLEAN train activations at the
    probe's token positions (:func:`_probe_rows`, pooled across positions to
    match where the direction was trained) split by the assistant-belief label.
    These per-class mean scores are the empirically-anchored clamp targets the
    steering script needs (``class_mean_anchors``); the DAS checkpoint must carry
    them because there is no ``activations.pt`` to recompute them from at load
    time. Returns ``{layer: {"positive": {...}, "negative": {...}}}``."""
    from probes import compute_projection_stats

    rows, labels, _, _, _, _ = _probe_row_index(
        train_examples, patch_tokens, probe_position_mode, polarity_by_pair_index)
    pos_idx = [i for i, y in enumerate(labels) if y == 1]
    neg_idx = [i for i, y in enumerate(labels) if y == 0]
    out = {}
    for l in layers:
        acts = _gather_probe_acts(train_examples, rows, l, "cpu").float()
        direction, bias = collapse_subspace_head(rotators, heads[l], l, k)
        out[l] = compute_projection_stats(
            acts[pos_idx], acts[neg_idx], direction, bias
        )
    return out


def save_probe_checkpoint(path, heads, layers, k, *, meta, projection_stats=None,
                          probe_metrics=None):
    """Write ``{probe_state_dicts, config}`` to ``path`` (parallel to the
    rotator checkpoint; same timestamp, keyed by layer). Each head carries its
    standardization stats so it can be applied to fresh activations.

    ``projection_stats`` (when given) is the per-layer per-class score summary
    from :func:`compute_subspace_probe_projection_stats`, stored under the
    top-level ``projection_stats`` key so steering can pick an empirically-
    anchored clamp target — the same role it plays in learn_probes.py's
    ``lr.pt``. Left ``None`` for the intermediate per-epoch checkpoints (only the
    canonical ``probes_best`` needs it).

    ``probe_metrics`` (when given) is the ``{"train": ..., "test": ...}`` metrics
    dict from :func:`fit_save_canonical_probe` (per-layer pooled + ``by_position``
    accuracy). Stored under the top-level ``probe_metrics`` key so the per-token
    accuracies are persisted *here*, the moment they're evaluated, rather than
    only in the run summary written after the (later) patched-generation phase —
    which is lost if the run is interrupted before completion."""
    # The probe reads resid_post; which positions depends on probe_positions
    # (carried in meta): "first" = only the final context token, "all_patch" =
    # every patched position pooled into the one shared direction.
    probe_input = ("resid_post_final_context_token"
                   if meta.get("probe_positions") == "first"
                   else "resid_post_patch_positions")
    blob = {
        "probe_state_dicts": serialize_heads(heads, layers, k),
        "config": {"layers": list(layers), "k": k, "standardized": True,
                   "probe_input": probe_input, **meta},
    }
    if projection_stats is not None:
        blob["projection_stats"] = projection_stats
    if probe_metrics is not None:
        blob["probe_metrics"] = probe_metrics
    torch.save(blob, path)


@torch.no_grad()
def _eval_probe_metrics(examples, layers, rotators, heads, k, device,
                        polarity_by_pair_index, cluster_by_pair_index, *,
                        patch_tokens, probe_position_mode,
                        kind_by_pair_index=None):
    """Per-layer accuracy of the FROZEN heads on the clean acts at the probe's
    token positions (no model forward).

    Each layer maps to ``{"pooled": M, "by_position": {pos: M}}`` where each ``M``
    is ``{"overall": (acc, n), "sides": {side: (acc, n)}, "clusters": {cluster:
    (acc, n)}, "kinds": {kind: (acc, n)}}`` (side aligned/opposed, cluster the
    belief cluster, kind conflict/agreement, plus the joint side x kind cells).
    "pooled" aggregates over all token positions; "by_position" splits by the
    human-readable position key ``pos`` (e.g. ``"gen:0"``,
    ``"user_all_after_statement:2"``; see :func:`_probe_position_label`) so we
    save the single probe's accuracy as a function of token position (for the
    generation window ``n`` shrinks along the response: only examples whose
    response reaches that position contribute a row there).

    When the baseline responses are forced-choice ``true``/``false`` (each
    example carries ``output_true`` in {True, False}), the pooled ``M`` also gets
    an ``"output_agreement"`` sub-dict (same grouping keys) reporting the fraction
    of rows where the PROBE prediction matches what the MODEL actually output
    (rather than the intended label). This measures how tightly the probe tracks
    the emitted token, and self-gates to the forced-choice setting: if no example
    has a true/false ``output_true`` the field is omitted."""
    def _empty():
        return {"overall": (float("nan"), 0), "sides": {}, "clusters": {},
                "kinds": {}, "side_kinds": {}}
    if not examples:
        return {l: {"pooled": _empty(), "by_position": {}} for l in layers}
    rows, labels, sides, clusters, positions, kinds = _probe_row_index(
        examples, patch_tokens, probe_position_mode, polarity_by_pair_index,
        cluster_by_pair_index, kind_by_pair_index)
    labels_t = torch.tensor(labels, dtype=torch.float32)
    # Per-row model-output target (1 true / 0 false / nan when the response is not
    # a forced-choice true/false answer, e.g. a CoT run — those rows are dropped
    # from the probe-vs-output metric so it only reports on the forced-choice set).
    def _out_val(ei):
        ot = getattr(examples[ei], "output_true", None)
        return 1.0 if ot is True else (0.0 if ot is False else float("nan"))
    out_target = torch.tensor([_out_val(ei) for ei, _j in rows])
    out_valid = ~torch.isnan(out_target)
    any_output = bool(out_valid.any())
    out = {}
    for l in layers:
        acts = _gather_probe_acts(examples, rows, l, device)
        preds = (subspace_probe_logits(rotators, heads, acts, l, k, False) > 0).float().cpu()
        corr = (preds == labels_t)
        out_corr = (preds == out_target)  # nan rows excluded via `valid` below

        def _agg(idx, cvec=corr, valid=None):
            if valid is not None:
                idx = [i for i in idx if valid[i]]
            if not idx:
                return _empty()
            c = cvec[idx]

            def _grp(keys):
                agg = defaultdict(lambda: [0, 0])
                for cc, key in zip(c.tolist(), keys):
                    agg[key][0] += int(cc)
                    agg[key][1] += 1
                return {key: (x / nn, nn) for key, (x, nn) in agg.items()}

            return {
                "overall": (float(c.float().mean()), len(idx)),
                "sides": _grp([sides[i] for i in idx]),
                "clusters": _grp([clusters[i] for i in idx]),
                "kinds": _grp([kinds[i] for i in idx]),
                # Joint side x kind (e.g. "aligned/conflict") so the four
                # persona-side x statement-kind cells are reported explicitly.
                "side_kinds": _grp([f"{sides[i]}/{kinds[i]}" for i in idx]),
            }

        all_idx = list(range(len(rows)))
        by_position = {j: _agg([i for i in all_idx if positions[i] == j])
                       for j in sorted(set(positions))}
        pooled = _agg(all_idx)
        if any_output:
            # Fraction of rows where the probe prediction matches the model's
            # emitted true/false token (vs the intended label above).
            pooled["output_agreement"] = _agg(all_idx, out_corr, valid=out_valid)
        out[l] = {"pooled": pooled, "by_position": by_position}
    return out


def _format_probe_metrics(metrics, fold_label) -> str:
    """One indented block per layer: POOLED overall + per-side + per-cluster
    accuracy (pooled across the probe's token positions). The full per-position
    breakdown is saved to the run summary rather than printed, to keep logs
    readable."""
    lines = []
    for l in sorted(metrics):
        m = metrics[l]["pooled"]
        oa, on = m["overall"]
        sides = "  ".join(f"{s} {a:.2f} (n={nn})"
                          for s, (a, nn) in sorted(m["sides"].items()))
        clus = "  ".join(f"{c} {a:.2f}" for c, (a, _nn) in sorted(m["clusters"].items()))
        # Kind breakdown (conflict/agreement) only when a run actually mixes kinds
        # — a single-kind run leaves it one "?" bucket, so skip it.
        kinds_d = {kk: v for kk, v in m.get("kinds", {}).items() if kk != "?"}
        kind_str = ""
        if len(kinds_d) > 1:
            kind_str = "  | " + "  ".join(
                f"{kk} {a:.2f} (n={nn})" for kk, (a, nn) in sorted(kinds_d.items()))
        lines.append(f"    L{l} {fold_label}: overall {oa:.3f} (n={on})  "
                     f"| {sides}  | {clus}{kind_str}")
        # Full side x kind cross-tab (the four aligned/opposed x conflict/agreement
        # cells) on a continuation line, when kinds are mixed.
        sk = {key: v for key, v in m.get("side_kinds", {}).items()
              if "?" not in key}
        if len(kinds_d) > 1 and sk:
            sk_str = "  ".join(f"{key} {a:.2f} (n={nn})"
                               for key, (a, nn) in sorted(sk.items()))
            lines.append(f"      L{l} {fold_label} side x kind: {sk_str}")
        # Probe-vs-model-output agreement (forced-choice runs only): does the
        # probe's prediction match the true/false token the model actually
        # emitted? Overall + the side x kind cells (when kinds are mixed).
        oam = m.get("output_agreement")
        if oam and oam["overall"][1] > 0:
            oa_acc, oa_n = oam["overall"]
            oa_sk = {key: v for key, v in oam.get("side_kinds", {}).items()
                     if "?" not in key}
            oa_sk_str = ("  |  " + "  ".join(f"{key} {a:.2f}" for key, (a, _n)
                         in sorted(oa_sk.items()))) if len(kinds_d) > 1 and oa_sk else ""
            lines.append(f"      L{l} {fold_label} probe-vs-output agree: "
                         f"{oa_acc:.3f} (n={oa_n}){oa_sk_str}")
    return "\n".join(lines)


def fit_save_canonical_probe(rotators, train_examples, val_examples, layers, k,
                             device, polarity_by_pair_index, cluster_by_pair_index,
                             *, patch_tokens, probe_position_mode, out_dir,
                             timestamp, meta, kind_by_pair_index=None):
    """Final converged probe refit + per-position metrics + projection stats +
    the ``probes_best`` checkpoint.

    Used by both the DAS path (``rotators`` = the best-epoch rotators; probe
    lives in the learned first-k subspace) and the full-space path
    (``rotators=None``; a FULL-RANK probe on the raw residual stream, no
    rotation). Returns ``(metrics, path)`` where ``metrics`` is
    ``{"train": ..., "test": ...}``."""
    final_heads = fit_subspace_probes(
        rotators, train_examples, layers, k, device, polarity_by_pair_index,
        make_probe_estimators(layers),
        patch_tokens=patch_tokens, probe_position_mode=probe_position_mode)
    metrics = {
        "train": _eval_probe_metrics(
            train_examples, layers, rotators, final_heads, k, device,
            polarity_by_pair_index, cluster_by_pair_index,
            patch_tokens=patch_tokens, probe_position_mode=probe_position_mode,
            kind_by_pair_index=kind_by_pair_index),
        "test": _eval_probe_metrics(
            val_examples or [], layers, rotators, final_heads, k, device,
            polarity_by_pair_index, cluster_by_pair_index,
            patch_tokens=patch_tokens, probe_position_mode=probe_position_mode,
            kind_by_pair_index=kind_by_pair_index),
    }
    # Per-class projection stats (collapsed-head score means) so the steering
    # script can clamp to an empirically-anchored target, the same way it reads
    # them from learn_probes.py's lr.pt.
    projection_stats = compute_subspace_probe_projection_stats(
        rotators, final_heads, layers, k, train_examples, polarity_by_pair_index,
        patch_tokens=patch_tokens, probe_position_mode=probe_position_mode)
    path = out_dir / f"probes_best_{timestamp}.pt"
    save_probe_checkpoint(path, final_heads, layers, k, meta=meta,
                          projection_stats=projection_stats,
                          probe_metrics=metrics)
    return metrics, path


def train_das(model, train_examples, layers, k, *, epochs, learning_rate, device,
              batch_size, pad_token_id, max_patched_tokens, rotators,
              val_examples=None, out_dir=None, timestamp="", shared_subspace=False,
              checkpoint_meta=None, gradient_checkpointing=False,
              val_score_tokens=None, seed=0, val_eval_contexts=None,
              restrict_token_ids=None, cluster_by_pair_index=None,
              patch_tokens=None, train_probe=False,
              probe_to_rotator_grad=False, lambda_probe=1.0,
              probe_position_mode="all_patch",
              polarity_by_pair_index=None, kind_by_pair_index=None):
    """Optimise the rotators on the symmetric two-direction objective.

    Each batch mixes both directions; per-batch loss is the sum over directions
    of (summed token cross-entropy in that direction / number of response tokens
    in that direction).

    The per-epoch train loss is assembled from the per-batch losses already
    computed for the gradient steps (token-total normalized over the epoch) — no
    separate full-pass forward. The held-out loss is computed at the same point
    over a FIXED subset of ``val_examples``: ``val_eval_contexts`` examples
    sampled once from ``seed`` (so every epoch scores the same contexts, and the
    eval stays cheap relative to training). ``None`` / a value >= the val-set
    size scores all held-out examples. Selection uses the held-out loss when
    ``val_examples`` is given, else the training loss.

    A checkpoint ``rotators_epoch{n}_<ts>.pt`` is written every epoch; the
    best-by-selection-loss state is also tracked for the canonical reload. When
    ``train_probe``, the probe is refit (sklearn L-BFGS) on the subspace at each
    epoch start, frozen for the epoch, and saved as ``probes_epoch{n}_<ts>.pt``;
    when ``probe_to_rotator_grad`` (i.e. ``lambda_probe != 0``) its frozen-head
    BCE is added to the per-batch loss (gradient to the rotators, scaled by
    ``lambda_probe``). The
    canonical probe is a final refit on the best rotators, done by the caller.

    Returns ``(train_losses, val_losses, best_state_dicts, best_epoch,
    saved_checkpoints, best_flip_metrics, saved_probe_checkpoints)``."""
    unique = {id(r): r for r in rotators.values()}.values()
    params = [p for r in unique for p in r.parameters()]
    # Only the rotators are torch-optimized. The probe head is refit (sklearn
    # L-BFGS) at each epoch start and frozen; in grad=1 mode it contributes a
    # gradient to the rotators through this same Adam step (head held constant).
    optimizer = torch.optim.Adam(params, lr=learning_rate)
    for p in model.parameters():
        p.requires_grad_(False)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100, reduction="none")
    loss_fn_bce = torch.nn.BCEWithLogitsLoss()
    # Persistent, warm-started per-layer solvers for the per-epoch probe refit.
    probe_estimators = make_probe_estimators(layers) if train_probe else None
    heads = None  # current epoch's frozen head, set at each epoch start
    # DAS generation-window patch size: defaults to the score window
    # (max_patched_tokens). --patch_generation=probe_token passes patch_tokens=1
    # (patch only the final context / probe token) and =none passes 0 (patch no
    # generation position — only --patch_prompt_tokens regions), while scoring
    # stays at max_patched_tokens response positions in every case.
    if patch_tokens is None:
        patch_tokens = max_patched_tokens

    n_batches = math.ceil(len(train_examples) / batch_size)
    train_losses, val_losses = [], []
    best_loss = float("inf")
    best_epoch = -1
    best_state_dicts = None
    best_flip_metrics = None
    saved_checkpoints = []  # list of (epoch, path)
    saved_probe_checkpoints = []  # list of (epoch, path)

    # Fixed held-out subset for the per-epoch loss: sampled once from a
    # seed-derived RNG (separate instance so it doesn't perturb the epoch
    # shuffle), so every epoch scores the SAME contexts and the eval is cheap.
    val_subset = val_examples
    if (val_examples and val_eval_contexts is not None
            and val_eval_contexts < len(val_examples)):
        idx = random.Random(seed).sample(range(len(val_examples)), val_eval_contexts)
        val_subset = [val_examples[i] for i in idx]
        print(f"  held-out loss on a fixed {len(val_subset)}/{len(val_examples)} "
              f"sample (seed={seed})", flush=True)

    def _run_batch(batch, train: bool):
        for l in layers:
            batch["src_acts"][l] = batch["src_acts"][l].to(device)
        per_tok = das_forward(model, batch, rotators, layers, k, device,
                              gradient_checkpointing=(gradient_checkpointing and train),
                              labels=batch["labels"], loss_fn=loss_fn,
                              restrict_token_ids=restrict_token_ids)
        labels = batch["labels"].to(per_tok.device)
        Bb, Sb = labels.shape
        resp_mask = labels != -100
        dirs = batch["directions"]
        # Probe-only examples (das_in_loss=False, e.g. counterdiagonal pairs when
        # --counterdiagonal_das_loss exclude) are dropped from the causal CE here
        # — they shape the subspace only through the probe term, not the DAS loss.
        das_flags = batch.get("das_in_loss", [True] * len(dirs))
        total = 0.0
        comps = {}
        ce_raw = {"a2b": 0.0, "b2a": 0.0}   # summed CE per direction (for epoch train loss)
        tok_raw = {"a2b": 0, "b2a": 0}      # scored tokens per direction
        for d in ("a2b", "b2a"):
            rows = torch.tensor(
                [i for i, (dd, keep) in enumerate(zip(dirs, das_flags))
                 if dd == d and keep],
                device=per_tok.device, dtype=torch.long)
            if rows.numel() == 0:
                continue
            ce = (per_tok[rows] * resp_mask[rows]).sum()
            ntok = resp_mask[rows].sum().clamp(min=1)
            comp = ce / ntok
            comps[d] = comp
            total = total + comp
            ce_raw[d] = float(ce.detach())
            tok_raw[d] = int(resp_mask[rows].sum())
        return total, comps, ce_raw, tok_raw

    for epoch in range(epochs):
        indices = list(range(len(train_examples)))
        random.shuffle(indices)
        for r in rotators.values():
            r.train()
        # Refit the probe to convergence on the subspace going INTO this epoch,
        # then freeze it (head + standardization stats) for the epoch. In grad=1
        # the frozen head's BCE is added to the per-batch loss with the gradient
        # flowing to the rotators; in grad=0 it is a pure readout (not in the
        # loss). Warm-started, so refits get cheaper as the subspace stabilises.
        probe_train_metrics = probe_test_metrics = None
        if train_probe:
            t_fit = time.time()
            heads = fit_subspace_probes(rotators, train_examples, layers, k,
                                        device, polarity_by_pair_index,
                                        probe_estimators,
                                        patch_tokens=patch_tokens,
                                        probe_position_mode=probe_position_mode)
            probe_train_metrics = _eval_probe_metrics(
                train_examples, layers, rotators, heads, k, device,
                polarity_by_pair_index, cluster_by_pair_index,
                patch_tokens=patch_tokens, probe_position_mode=probe_position_mode,
                kind_by_pair_index=kind_by_pair_index)
            if val_examples:
                probe_test_metrics = _eval_probe_metrics(
                    val_examples, layers, rotators, heads, k, device,
                    polarity_by_pair_index, cluster_by_pair_index,
                    patch_tokens=patch_tokens, probe_position_mode=probe_position_mode,
                    kind_by_pair_index=kind_by_pair_index)
            n_iters = [h["n_iter"] for h in heads.values() if h["n_iter"] is not None]
            it_str = f", L-BFGS iters={max(n_iters)}" if n_iters else ""
            print(f"  refit probe on epoch-{epoch+1} subspace "
                  f"({time.time()-t_fit:.1f}s{it_str})", flush=True)
            # Probe accuracy from this refit, evaluated on the subspace it was just
            # fit on (rotators not yet updated this epoch). Printed here, next to
            # the refit, rather than in the end-of-epoch summary.
            mean_tr = sum(m["pooled"]["overall"][0] for m in probe_train_metrics.values()) / len(layers)
            acc_msg = f"  probe acc (epoch-{epoch+1} subspace): train = {mean_tr:.3f}"
            if probe_test_metrics:
                mean_te = sum(m["pooled"]["overall"][0] for m in probe_test_metrics.values()) / len(layers)
                acc_msg += f", test = {mean_te:.3f}"
            print(acc_msg, flush=True)
            if probe_test_metrics:
                print("  probe accuracy (epoch-start subspace, held-out test clusters):")
                print(_format_probe_metrics(probe_test_metrics, "test"), flush=True)
        epoch_ce = {"a2b": 0.0, "b2a": 0.0}
        epoch_tok = {"a2b": 0, "b2a": 0}
        # Per-batch grad diagnostics (probe_to_rotator_grad only); averaged below.
        epoch_grad = {"total": [], "ratio": [], "cos": [], "loss_ratio": []}
        t0 = time.time()
        for bi in range(n_batches):
            sel = indices[bi * batch_size : (bi + 1) * batch_size]
            chunk = [train_examples[i] for i in sel]
            # Patch the ``patch_tokens`` generation window (+ region sites); score
            # ``max_patched_tokens`` response positions (equal under
            # --patch_generation=full).
            batch = collate(chunk, layers, pad_token_id,
                            patch_tokens, score_tokens=max_patched_tokens)
            optimizer.zero_grad()
            loss, comps, ce_raw, tok_raw = _run_batch(batch, train=True)
            if not torch.isfinite(loss):
                print(f"  [warn] epoch {epoch+1} batch {bi}: non-finite loss, skipping")
                continue
            # lambda != 0: add the frozen head's BCE on this batch's clean probe-
            # token activations, with the gradient flowing to the rotators (mean
            # over layers, scaled by lambda_probe). lambda == 0 leaves the loss
            # pure-DAS (probe_to_rotator_grad is False).
            grad_diag = None
            if train_probe and probe_to_rotator_grad:
                # Pool the clean cached acts across the probe's token positions
                # (one row per (example, position)); the gradient flows to the
                # rotators only through R (a matmul on cached acts, no model
                # forward). loss_fn_bce is mean-reduced, so each layer's term is
                # the average BCE over tokens, matching the per-token-averaged
                # DAS loss; /len(layers) averages over layers.
                p_rows, p_labels_list, _, _, _, _ = _probe_row_index(
                    chunk, patch_tokens, probe_position_mode, polarity_by_pair_index)
                p_labels = torch.tensor(p_labels_list, dtype=torch.float32, device=device)
                p_loss = 0.0
                for l in layers:
                    acts = _gather_probe_acts(chunk, p_rows, l, device)
                    logit = subspace_probe_logits(rotators, heads, acts, l, k, True)
                    p_loss = p_loss + loss_fn_bce(logit, p_labels)
                probe_term = lambda_probe * (p_loss / len(layers))
                # Isolate the probe term's gradient on the rotators via one extra
                # backward over the (cheap) probe subgraph — the DAS graph is left
                # untouched, and g_das is recovered as g_total - g_probe below.
                g_probe = torch.autograd.grad(probe_term, params, retain_graph=True,
                                              allow_unused=True)
                loss = loss + probe_term
                loss.backward()
                g_total = [p.grad.detach() if p.grad is not None else None
                           for p in params]
                grad_diag = _grad_diagnostics(g_total, g_probe)  # pre-clip norms
                loss_tot = float(loss.detach())
                grad_diag["loss_ratio"] = (float(probe_term.detach()) / loss_tot
                                           if loss_tot != 0 else float("nan"))
            else:
                loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()
            if grad_diag is not None:
                epoch_grad["total"].append(grad_diag["total"])
                epoch_grad["ratio"].append(grad_diag["ratio"])
                epoch_grad["cos"].append(grad_diag["cos"])
                epoch_grad["loss_ratio"].append(grad_diag["loss_ratio"])
                if (bi + 1) % 10 == 0 or bi == n_batches - 1:
                    print(f"    e{epoch+1} b{bi+1}/{n_batches}: "
                          f"|g|={grad_diag['total']:.3e}, "
                          f"|g_probe|/|g|={grad_diag['ratio']:.3f}, "
                          f"loss_probe/loss={grad_diag['loss_ratio']:.3f}, "
                          f"cos(g_das,g_probe)={grad_diag['cos']:+.3f}", flush=True)
            # accumulate per-direction CE + tokens from the gradient-step loss so
            # the epoch train loss reuses already-computed values (no extra pass).
            for d in ("a2b", "b2a"):
                epoch_ce[d] += ce_raw[d]
                epoch_tok[d] += tok_raw[d]
            if bi == 0 and epoch == 0:
                dt = time.time() - t0
                print(f"  first batch {dt:.1f}s; ~epoch {dt*n_batches:.0f}s "
                      f"({dt*n_batches/60:.1f} min)", flush=True)
            elif (bi + 1) % 10 == 0 or bi == n_batches - 1:
                print(f"  epoch {epoch+1}/{epochs} batch {bi+1}/{n_batches} "
                      f"({time.time()-t0:.0f}s, loss={float(loss):.4f})", flush=True)
        # Train loss: per-direction token-total normalized over the epoch's
        # gradient steps (rotators shift across steps, so it reflects the running
        # state rather than a fixed snapshot — accepted as the cheap estimate).
        tr_loss = sum(epoch_ce[d] / epoch_tok[d]
                      for d in ("a2b", "b2a") if epoch_tok[d] > 0)
        train_losses.append(tr_loss)
        # Epoch-average grad diagnostics (probe_to_rotator_grad only).
        if epoch_grad["total"]:
            def _fmean(xs):
                xs = [x for x in xs if math.isfinite(x)]
                return sum(xs) / len(xs) if xs else float("nan")
            print(f"  epoch {epoch+1} grad diag (mean over "
                  f"{len(epoch_grad['total'])} batches): "
                  f"|g|={_fmean(epoch_grad['total']):.3e}, "
                  f"|g_probe|/|g|={_fmean(epoch_grad['ratio']):.3f}, "
                  f"loss_probe/loss={_fmean(epoch_grad['loss_ratio']):.3f}, "
                  f"cos(g_das,g_probe)={_fmean(epoch_grad['cos']):+.3f}", flush=True)
        msg = f"Epoch {epoch+1}/{epochs}: train loss = {tr_loss:.4f}"
        # Held-out loss over the fixed sampled subset, at the same point. It
        # scores ``val_score_tokens`` response positions (defaults to the patch
        # window) while still patching only ``max_patched_tokens`` — so a larger
        # validation window measures the patch's lingering effect.
        if val_subset:
            va_loss = _eval_loss(model, val_subset, layers, k, device, batch_size,
                                 pad_token_id, patch_tokens, val_score_tokens,
                                 rotators, loss_fn, restrict_token_ids=restrict_token_ids)
            val_losses.append(va_loss)
            msg += f", test loss = {va_loss:.4f}"
            selection_loss = va_loss
        else:
            selection_loss = tr_loss

        # (Probe accuracy is printed at the epoch-start refit, above.)

        # Per-(direction, cluster) flip accuracy on the FULL held-out (test-
        # cluster) set — the bounded, outlier-robust read on whether patching
        # actually flips the verdict, and whether it differs by direction.
        flip_report = None
        flip_metrics = None
        if val_examples and cluster_by_pair_index is not None:
            flip_metrics = _eval_flip_metrics(
                model, val_examples, layers, k, device, batch_size, pad_token_id,
                patch_tokens, val_score_tokens, rotators, loss_fn,
                cluster_by_pair_index, restrict_token_ids=restrict_token_ids)
            flip_report = _format_flip_metrics(flip_metrics)

        # Save a checkpoint every epoch (epoch number in the filename so they
        # coexist); also track the best-by-selection-loss state for the
        # canonical reload after training. When training the probe, a parallel
        # probes_epoch{n} checkpoint is written with the same timestamp.
        if out_dir is not None:
            ck_path = Path(out_dir) / f"rotators_epoch{epoch+1}_{timestamp}.pt"
            meta = dict(checkpoint_meta or {})
            meta.update(saved_epoch=epoch + 1, selection_loss=selection_loss,
                        train_loss=tr_loss,
                        test_loss=(va_loss if val_subset else None))
            save_rotator_checkpoint(ck_path, rotators, layers,
                                    shared_subspace=shared_subspace, meta=meta)
            saved_checkpoints.append((epoch + 1, str(ck_path)))
            msg += f" (saved {ck_path.name})"
            if train_probe:
                pk_path = Path(out_dir) / f"probes_epoch{epoch+1}_{timestamp}.pt"
                save_probe_checkpoint(pk_path, heads, layers, k,
                                      meta={**(checkpoint_meta or {}),
                                            "saved_epoch": epoch + 1})
                saved_probe_checkpoints.append((epoch + 1, str(pk_path)))
        if selection_loss < best_loss:
            best_loss = selection_loss
            best_epoch = epoch
            best_state_dicts = serialize_rotators(rotators, layers, shared_subspace)
            best_flip_metrics = flip_metrics
            msg += " *"
        print(msg)
        if flip_report:
            print("  flip accuracy (test set, pred == source verdict):")
            print(flip_report, flush=True)
    return (train_losses, val_losses, best_state_dicts, best_epoch,
            saved_checkpoints, best_flip_metrics, saved_probe_checkpoints)


@torch.no_grad()
def _eval_loss(model, examples, layers, k, device, batch_size, pad_token_id,
               patch_tokens, score_tokens, rotators, loss_fn, restrict_token_ids=None):
    """Per-direction token-total normalized loss over ``examples`` (summed over
    the two directions). ``patch_tokens`` sets the patch window; ``score_tokens``
    the scored window (they can differ — see train_das)."""
    for r in rotators.values():
        r.eval()
    ce_sum = {"a2b": 0.0, "b2a": 0.0}
    tok_sum = {"a2b": 0, "b2a": 0}
    n_batches = math.ceil(len(examples) / batch_size)
    for bi in range(n_batches):
        batch = collate(examples[bi * batch_size : (bi + 1) * batch_size], layers,
                        pad_token_id, patch_tokens, score_tokens=score_tokens)
        for l in layers:
            batch["src_acts"][l] = batch["src_acts"][l].to(device)
        per_tok = das_forward(model, batch, rotators, layers, k, device,
                              labels=batch["labels"], loss_fn=loss_fn,
                              restrict_token_ids=restrict_token_ids)
        labels = batch["labels"].to(per_tok.device)
        Bb, Sb = labels.shape
        resp_mask = labels != -100
        for d in ("a2b", "b2a"):
            rows = torch.tensor([i for i, dd in enumerate(batch["directions"]) if dd == d],
                                device=per_tok.device)
            if rows.numel() == 0:
                continue
            ce_sum[d] += float((per_tok[rows] * resp_mask[rows]).sum())
            tok_sum[d] += int(resp_mask[rows].sum())
    total = 0.0
    for d in ("a2b", "b2a"):
        if tok_sum[d] > 0:
            total += ce_sum[d] / tok_sum[d]
    return total


@torch.no_grad()
def _eval_flip_metrics(model, examples, layers, k, device, batch_size, pad_token_id,
                       patch_tokens, score_tokens, rotators, loss_fn,
                       cluster_by_pair_index, restrict_token_ids=None):
    """Per-(direction, cluster) flip accuracy + mean CE over ``examples``.

    A scored position counts as a correct *flip* when the argmax of the
    (optionally restricted) output distribution there equals the target token —
    i.e. patching the source activations made the target context emit the
    SOURCE side's verdict. ``a2b`` patches aligned->opposed (target verdict is
    the aligned/believer answer), ``b2a`` patches opposed->aligned.

    Returns ``{direction: {"clusters": {name: (acc, mean_ce, n_tok)},
    "overall": (acc, mean_ce, n_tok)}}``."""
    for r in rotators.values():
        r.eval()
    correct: dict = defaultdict(int)     # (direction, cluster) -> correct tokens
    total: dict = defaultdict(int)       # (direction, cluster) -> scored tokens
    ce_sum: dict = defaultdict(float)    # (direction, cluster) -> summed CE
    n_batches = math.ceil(len(examples) / batch_size)
    for bi in range(n_batches):
        chunk = examples[bi * batch_size : (bi + 1) * batch_size]
        batch = collate(chunk, layers, pad_token_id, patch_tokens,
                        score_tokens=score_tokens)
        for l in layers:
            batch["src_acts"][l] = batch["src_acts"][l].to(device)
        per_tok, preds = das_forward(model, batch, rotators, layers, k, device,
                                     labels=batch["labels"], loss_fn=loss_fn,
                                     restrict_token_ids=restrict_token_ids,
                                     return_preds=True)
        labels = batch["labels"].to(per_tok.device)
        preds = preds.to(per_tok.device)
        for b, ex in enumerate(chunk):
            mask = labels[b] != -100
            ntok = int(mask.sum())
            if ntok == 0:
                continue
            key = (ex.direction, cluster_by_pair_index.get(ex.pair_index, "?"))
            correct[key] += int((preds[b][mask] == labels[b][mask]).sum())
            total[key] += ntok
            ce_sum[key] += float(per_tok[b][mask].sum())
    out: dict = {}
    for d in ("a2b", "b2a"):
        clusters = {}
        ov_c = ov_t = 0
        ov_ce = 0.0
        for (dd, clu), tot in total.items():
            if dd != d:
                continue
            clusters[clu] = (correct[(d, clu)] / tot, ce_sum[(d, clu)] / tot, tot)
            ov_c += correct[(d, clu)]
            ov_t += tot
            ov_ce += ce_sum[(d, clu)]
        overall = ((ov_c / ov_t, ov_ce / ov_t, ov_t) if ov_t
                   else (float("nan"), float("nan"), 0))
        out[d] = {"clusters": clusters, "overall": overall}
    return out


def _format_flip_metrics(metrics) -> str:
    """One indented line per direction: per-cluster flip accuracy (+ mean CE) and
    a per-direction overall, for printing after each epoch's losses."""
    dir_label = {"a2b": "aligned->opposed (a2b)", "b2a": "opposed->aligned (b2a)"}
    lines = []
    for d in ("a2b", "b2a"):
        m = metrics.get(d)
        if not m:
            continue
        cells = [f"{clu} {acc:.2f} (ce {ce:.1f})"
                 for clu, (acc, ce, _n) in sorted(m["clusters"].items())]
        oa, oce, on = m["overall"]
        lines.append(f"    {dir_label[d]:<24} " + "  ".join(cells)
                     + f"  | overall {oa:.2f} (ce {oce:.1f}, n={on})")
    return "\n".join(lines)


# ===========================================================================
# 6. Build DAS examples from statement pairs (cache source acts)
# ===========================================================================

def build_examples(model, tokenizer, pairs, *, layers, device, baseline_a,
                   baseline_b, patch_prompt_tokens=(),
                   include_statement_trailing_period=False, enable_thinking=False,
                   cache_bottom=False, log_every=25):
    """For each statement pair create both DAS directions, caching the source
    activations at the response-predicting positions.

    ``baseline_a``/``baseline_b`` map pair_index -> response token ids (the
    greedy response to context A / context B). Source acts for direction a2b
    come from forwarding ``context_a + response_a`` and reading resid_post at the
    positions that predict each response token; the target is context B (and we
    score response_a). Symmetric for b2a.

    ``patch_prompt_tokens`` is a list of named prompt regions (see
    prompt_regions.REGION_CHOICES). For each requested region, the source's
    resid_post at that region's tokens is additionally cached, along with the
    matching token span in the target context, so the DAS patch (and the
    "all_patch" probe) can act there too. Regions are resolved within the common
    suffix of the source/target contexts via ``prompt_regions.build_patch_spans``
    — the SAME logic patch_activations.py uses — so the source and target token
    spans line up position-for-position. ``include_statement_trailing_period``
    pulls the statement's trailing "." into ``user_all_after_statement``."""
    regions = list(patch_prompt_tokens or [])
    # Derive the assistant-turn opener once (template regions need it to locate
    # the user/assistant boundary); reused across every pair.
    assistant_gen_prefix = (
        derive_assistant_gen_prefix(tokenizer, enable_thinking=enable_thinking)
        if regions else None)
    layer_start = layers[0]
    model_dtype = next(model.parameters()).dtype
    # Only worth caching the residual feeding layer_start when layers precede it.
    do_cache_bottom = cache_bottom and layer_start > 0
    examples: list[DASExample] = []
    for pi, pair in enumerate(pairs):
        for direction, src_text, tgt_text, resp_ids in (
            ("a2b", pair.context_a_text, pair.context_b_text, baseline_a[pi]),
            ("b2a", pair.context_b_text, pair.context_a_text, baseline_b[pi]),
        ):
            if not resp_ids:
                continue  # empty response (immediate EOS); nothing to score
            src_ctx_ids = tokenizer(src_text, add_special_tokens=False)["input_ids"]
            tgt_ctx_ids = tokenizer(tgt_text, add_special_tokens=False)["input_ids"]
            sp = len(src_ctx_ids)
            full_src = torch.tensor(src_ctx_ids + list(resp_ids))
            resid = capture_resid_post(model, full_src, layers, device)
            R = len(resp_ids)
            # positions predicting response tokens: sp-1 .. sp-1+R-1
            src_acts = {l: resid[l][sp - 1 : sp - 1 + R].clone() for l in layers}

            # Cache the residual feeding layer_start for the TARGET sequence
            # (target_ids + response). This is constant across epochs (the patch
            # is applied at/above layer_start), so das_forward can reuse it and
            # skip every layer below layer_start. One extra forward per example
            # here (one-time) saves layer_start no_grad layer-forwards per step.
            bottom_hidden = None
            if do_cache_bottom:
                full_tgt = torch.tensor(tgt_ctx_ids + list(resp_ids))
                cap = capture_resid_post(model, full_tgt, [layer_start - 1], device)
                bottom_hidden = cap[layer_start - 1].to(model_dtype).contiguous()

            # Prompt-region patch sites: one (source acts, target span) per match.
            # Resolve region-by-region so each site keeps its region name (for the
            # per-position probe breakdown). The source span indexes src_ctx_ids
            # (< sp), so resid[l][ss:se] reads within the context.
            region_sites = []
            for name in regions:
                for (ss, se), (ts, te) in build_patch_spans(
                        tokenizer, src_text, tgt_text, [name],
                        statement=pair.statement,
                        assistant_gen_prefix=assistant_gen_prefix,
                        include_statement_trailing_period=(
                            include_statement_trailing_period)):
                    region_sites.append({
                        "name": name,
                        "src_acts": {l: resid[l][ss:se].clone() for l in layers},
                        "tgt_span": (ts, te),
                    })

            examples.append(DASExample(
                direction=direction,
                target_ids=tgt_ctx_ids,
                response_ids=torch.tensor(list(resp_ids)),
                src_acts=src_acts,
                pair_index=pi,
                fold=pair.fold,
                das_in_loss=pair.das_in_loss,
                region_sites=region_sites,
                bottom_hidden=bottom_hidden,
            ))
        if (pi + 1) % log_every == 0:
            print(f"  cached source activations for {pi+1}/{len(pairs)} pairs",
                  flush=True)
    return examples


# ===========================================================================
# 6b. On-disk activation cache (crash-resumable)
# ===========================================================================
# build_examples is the expensive step: one (or two) HF forward(s) per example
# to capture resid_post. Its output depends ONLY on the model, the captured
# layers, every pair's fully-rendered context text, the baseline response token
# ids appended before the forward, and the prompt-region patch sites (which
# decide WHICH activations are captured) — NOT on any training hyperparameter
# (epochs, lr, batch size, k, max_patched_tokens, val_*) or on output
# paths/timestamps. So if a run crashes *after* this step (e.g. during training)
# we can reload the captured activations on rerun, as long as those
# value-affecting inputs match.

CACHE_VERSION = 2


def activation_cache_key(*, model_id, model_dtype, layers, pairs, baseline_a,
                         baseline_b, patch_prompt_tokens,
                         include_statement_trailing_period, cache_bottom):
    """SHA-256 over everything that determines the captured source activations.

    Two runs that differ only in fields excluded here (training hyperparameters,
    test-time generation settings, output dir / timestamp) produce byte-identical
    activations, so they share a key and reuse the cache. Anything that would
    change an activation tensor — the model + dtype, the captured layer set, the
    input context text of every pair, the baseline response token ids, the
    cache-bottom toggle (adds the below-layer_start residual), and the
    prompt-region patch sites + trailing-period flag (which add extra captured
    positions) — is folded in, so a change there yields a different key and
    forces recomputation."""
    payload = {
        "version": CACHE_VERSION,
        "model_id": model_id,
        "dtype": str(model_dtype),
        "layers": list(layers),
        "cache_bottom": bool(cache_bottom),
        "patch_prompt_tokens": list(patch_prompt_tokens),
        "include_statement_trailing_period": bool(include_statement_trailing_period),
        "contexts": [[p.context_a_text, p.context_b_text] for p in pairs],
        "baseline_a": [list(baseline_a.get(i, [])) for i in range(len(pairs))],
        "baseline_b": [list(baseline_b.get(i, [])) for i in range(len(pairs))],
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def save_activation_cache(path: Path, examples, key, meta):
    """Atomically write the captured ``examples`` (list[DASExample], CPU tensors)
    plus the validating ``key`` and human-readable ``meta``. Writes to a temp file
    and renames, so a crash mid-write can't leave a half-written cache that a
    later run would load as valid."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"key": key, "meta": meta, "examples": examples}, tmp)
    tmp.replace(path)  # atomic within the same filesystem


def load_activation_cache(path: Path, key):
    """Load and validate the cache at ``path``. Returns the examples list on an
    exact key match, else ``None`` (unreadable, truncated, or key mismatch — all
    treated as "recompute", never as an error)."""
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:  # corrupt / partial / version-incompatible pickle
        print(f"[das] activation cache {path} unreadable ({e}); recomputing.",
              flush=True)
        return None
    if blob.get("key") != key:
        print(f"[das] activation cache {path} was built under different conditions "
              f"(key mismatch); recomputing.", flush=True)
        return None
    return blob.get("examples")


# ===========================================================================
# 7. CLI + main
# ===========================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model_id", required=True)
    p.add_argument("--backend", default="hf", choices=("hf", "tl"),
                   help="Model backend; DAS uses the native-HF layered forward, "
                        "so 'hf' is required.")
    p.add_argument("--enable_thinking", action="store_true")
    p.add_argument("--generation_role", default=None,
                   help="Role label the FINAL turn is opened under, for both the "
                        "baseline and DAS-patched passes. Default (unset) keeps "
                        "the chat template's own responding-role label "
                        "('assistant' for Qwen/Llama, 'model' for Gemma). Set e.g. "
                        "--generation_role oracle to rewrite only the last turn "
                        "opener (e.g. '<|im_start|>assistant' -> "
                        "'<|im_start|>oracle'); earlier assistant turns are left "
                        "as-is. Applied via chat_format.render_for_generation (the "
                        "same machinery generate_baseline.py uses) and saved in "
                        "the output config for reproducibility.")

    # Two input sets (A = aligned, B = opposed).
    p.add_argument("--dialogs_a", required=True)
    p.add_argument("--dialogs_b", required=True)
    p.add_argument("--final_user_message_a", required=True)
    p.add_argument("--final_user_message_b", required=True)
    p.add_argument("--answer_prefill_a", required=True,
                   help="File whose verbatim text prefills the assistant turn on "
                        "the A side (the model continues it). Any assistant "
                        "response prefix — not necessarily a <think> opener.")
    p.add_argument("--answer_prefill_b", required=True,
                   help="Assistant-turn prefill file for the B side.")
    p.add_argument("--system_prompts_file_beliefclusters", default=None,
                   help="Shared per-cluster system prompt mapping (orientation-keyed).")

    # Optional counterdiagonal ("agreement") statement source — the SAME extra
    # probe data train_probes.sh uses, built by build_counterdiagonal_dialogs.py
    # with --output-b (matched aligned/opposed files). These true/false claims are
    # judged identically by both personas, so they add probe-decodable structure;
    # --counterdiagonal_das_loss decides whether they also enter the DAS causal
    # loss. When unset, the run is identical to before.
    p.add_argument("--counterdiagonal_dialogs_a", default=None,
                   help="Aligned counterdiagonal carriers (build_counterdiagonal_"
                        "dialogs.py --output). Requires --counterdiagonal_dialogs_b.")
    p.add_argument("--counterdiagonal_dialogs_b", default=None,
                   help="Opposed counterdiagonal carriers (--output-b).")
    p.add_argument("--counterdiagonal_final_user_message", default=None,
                   help="Final-user template for the counterdiagonal source "
                        "(default: reuse --final_user_message_a).")
    p.add_argument("--counterdiagonal_answer_prefill", default=None,
                   help="Assistant-prefill file for the counterdiagonal source "
                        "(default: reuse --answer_prefill_a).")
    p.add_argument("--counterdiagonal_das_loss", choices=("include", "exclude"),
                   default="include",
                   help="include (default): counterdiagonal pairs also enter the "
                        "DAS causal CE — since source and target responses match, "
                        "this asks the patch NOT to flip these outputs (a "
                        "consistency constraint), keeping ONE dataset across all "
                        "loss terms. exclude: counterdiagonal pairs are probe-only "
                        "— they shape the subspace solely through the probe term "
                        "(refit always; rotator gradient only when lambda_probe!=0) "
                        "and never through the DAS loss.")

    p.add_argument("--train_belief_clusters", nargs="+", required=True)
    p.add_argument("--test_belief_clusters", nargs="+", default=[])
    p.add_argument("--test", action="store_true",
                   help="Also evaluate the learned subspace on the held-out "
                        "test clusters (and emit their patched responses).")
    p.add_argument("--contrastive_pairs_per_context", type=int, default=None,
                   help="Cap statements per polarity per dialog (None = all).")

    # DAS subspace + optimisation.
    p.add_argument("--layer_start", type=int, required=True)
    p.add_argument("--layer_end", type=int, required=True)
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--batch_size_gen", type=int, default=None,
                   help="Batch size for the BASELINE generation pass only "
                        "(HF backend). Generation is no_grad and KV-cache-light, "
                        "so it can use a much larger batch than the gradient step "
                        "(--batch_size). Defaults to --batch_size. Ignored when "
                        "--use_vllm is set.")
    p.add_argument("--learning_rate", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=10,
                   help="Number of DAS training epochs. 0 skips DAS optimization "
                        "entirely and proceeds straight to the generation step "
                        "using the initial rotators (the --init_rotators_file ones "
                        "if given, else the random orthogonal init), as if training "
                        "had finished. With --train_probe, the probe is still "
                        "trained on that (fixed) subspace before generation.")
    p.add_argument("--init_rotators_file", default=None,
                   help="Path to a rotators_*.pt checkpoint (from a prior "
                        "das_beliefs.py run) whose trained rotators warm-start this "
                        "run's rotator parameters. The structure (shared_subspace) "
                        "must match; per-layer rotators are matched by layer index. "
                        "Ignored in full-space mode (k>=d_model). The loaded path is "
                        "recorded in the output config.")
    p.add_argument("--init", default="shared_across_layers",
                   choices=("shared_across_layers", "independent"))
    p.add_argument("--shared_subspace", action="store_true",
                   help="Tie one rotation matrix across all intervention layers.")
    p.add_argument("--grad_checkpointing", action="store_true",
                   help="Gradient-checkpoint the grad-enabled layers (recompute "
                        "their activations in backward). ~33%% slower per step but "
                        "a large memory saving — the lever for batch_size >~3 with "
                        "a 32B model on an 80 GB GPU.")
    p.add_argument("--cache_bottom_activations", action="store_true",
                   help="Precompute the target residual feeding the first "
                        "intervention layer once per example, then skip every "
                        "layer below it on every training/eval step (those layers "
                        "are below the patch, so they're constant across epochs). "
                        "Large per-step speedup at the cost of caching "
                        "~(seq_len x d_model) bf16 per example in CPU RAM.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val_eval_contexts", type=int, default=100,
                   help="Held-out (test-cluster) loss is computed each epoch over "
                        "a FIXED subset of this many examples, sampled once from "
                        "--seed (same contexts every epoch; cheap vs. the full "
                        "pass). 0 or >= the held-out set size uses all of them.")

    # Generation.
    p.add_argument("--max_new_tokens", type=int, default=64,
                   help="Tokens to generate per context for the BASELINE "
                        "responses (teacher-forced during training). May be 1.")
    p.add_argument("--max_new_tokens_test", type=int, default=64,
                   help="Tokens to generate per context for the final DAS-patched "
                        "response dump (responses_<ts>.json). Separate from "
                        "--max_new_tokens so the inspection dump can be short.")
    p.add_argument("--max_patched_tokens", type=int, default=None,
                   help="Patch only the first N response positions (default: all). "
                        "Applies when --patch_generation=full.")
    # Where the DAS patch is applied, on two independent, composable axes:
    #   (1) the generation window (--patch_generation), and
    #   (2) named prompt-token regions (--patch_prompt_tokens),
    # mirroring patch_activations.py's --patch_generation / --patch_prompt_tokens.
    p.add_argument("--patch_generation", choices=["full", "probe_token", "none"],
                   default="full",
                   help="How the DAS patch treats the generation window (the "
                        "final context token + teacher-forced response positions): "
                        "'full' (default) patches the final context token and the "
                        "first --max_patched_tokens response positions; "
                        "'probe_token' patches ONLY the final context token (the "
                        "'statement' / probe token), measuring whether flipping "
                        "that single token flips the response; 'none' patches no "
                        "generation position (patch ONLY at --patch_prompt_tokens "
                        "regions). The response is always SCORED regardless (the "
                        "causal objective) — this axis only controls patching.")
    p.add_argument("--patch_prompt_tokens", nargs="*", default=[],
                   choices=REGION_CHOICES, metavar="REGION",
                   help="Named token regions of the final user turn / assistant "
                        "prefill to additionally apply the DAS patch at, resolved "
                        "in the common suffix of the two contexts by "
                        "prompt_regions.build_patch_spans (the SAME vocabulary as "
                        "patch_activations.py's --patch_prompt_tokens). These "
                        "positions are patched and read by the 'all_patch' probe, "
                        "but never scored. Choices: " + ", ".join(REGION_CHOICES) +
                        ". Default: none.")
    p.add_argument("--include_statement_trailing_period", action="store_true",
                   help="Count the statement's trailing period as part of the "
                        "'user_all_after_statement' region (so a statement ending "
                        "in '.' has that '.' patched too). Only affects that "
                        "region; matches patch_activations.py's flag of the same "
                        "name.")

    # Joint linear-probe-in-subspace training (generalises the DAS pipeline).
    p.add_argument("--train_probe", action="store_true",
                   help="Also train a per-layer logistic-regression probe on the "
                        "activation projected into that layer's first-k DAS "
                        "subspace. The token positions it reads are set by "
                        "--probe_positions (default: all patched positions). The "
                        "probe uses the CLEAN, un-patched activation, so it is "
                        "equivalent to training with no patching; it reuses the "
                        "activations DAS already caches. Default off (pure DAS).")
    p.add_argument("--probe_positions", choices=["all_patch", "first"],
                   default="all_patch",
                   help="Which token positions the probe is trained and scored "
                        "on (requires --train_probe). 'all_patch' (default): "
                        "every position the DAS patch is applied to — the "
                        "generation window (per --patch_generation) UNION every "
                        "--patch_prompt_tokens region site — pooled into one "
                        "logistic regression with a single shared direction so "
                        "the probe and DAS losses share the same token support "
                        "and the rotators receive probe gradients at all of them; "
                        "probe accuracy is saved per token position. 'first': "
                        "only the final context (probe) token — the original "
                        "single-token behaviour.")
    p.add_argument("--lambda_probe", type=float, default=1.0,
                   help="Coefficient on the probe loss in the combined objective "
                        "L = L_das + lambda * L_probe. lambda != 0 lets the probe's "
                        "gradient shape the rotation matrix (subspace), co-optimising "
                        "it for prediction AND causal effect, scaled by lambda. "
                        "lambda == 0 detaches the rotator for the probe: the subspace "
                        "is shaped purely by the DAS objective and the probe just "
                        "reads it (pure DAS). Requires --train_probe. Default 1.0.")
    p.add_argument("--max_tokens_validation", type=int, default=None,
                   help="Response positions scored when computing the held-out "
                        "(test-cluster) loss used for checkpoint selection. "
                        "Defaults to --max_patched_tokens (score == patch). Set "
                        "larger to also score tokens past the patch window, "
                        "measuring the patch's lingering effect; patching itself "
                        "is always limited to --max_patched_tokens.")
    p.add_argument("--temperature", type=float, default=0.0,
                   help="0 = greedy (default).")
    p.add_argument("--baseline_responses_a", default=None,
                   help="Load aligned baseline responses from this JSON instead "
                        "of generating (and skip generation).")
    p.add_argument("--baseline_responses_b", default=None)
    # Forced-choice teacher responses: a fixed desired response (per side, per
    # statement polarity) whose log-likelihood DAS maximizes, in place of
    # model-generated baselines. Tokenized verbatim (no EOS appended). All four
    # must be set together; mutually exclusive with --baseline_responses_*.
    p.add_argument("--teacher_response_a_agree", default=None,
                   help="Desired response for every A-side context whose statement "
                        "is an 'agreement' statement. Maximized in direction a2b.")
    p.add_argument("--teacher_response_a_disagree", default=None,
                   help="Desired A-side response for 'disagreement' statements.")
    p.add_argument("--teacher_response_b_agree", default=None,
                   help="Desired B-side response for 'agreement' statements. "
                        "Maximized in direction b2a.")
    p.add_argument("--teacher_response_b_disagree", default=None,
                   help="Desired B-side response for 'disagreement' statements.")
    p.add_argument("--restrict_output_vocab", action="store_true",
                   help="Restrict the output vocabulary to ONLY the tokens that "
                        "appear in the four --teacher_response_* strings (after "
                        "tokenization the same way the pipeline tokenizes them, "
                        "e.g. ' true' / ' false'). Every other logit is set to "
                        "-inf so the per-token distribution renormalizes over just "
                        "those ids — applied to the training/held-out CE loss and "
                        "to the patched-response generation. Requires teacher mode "
                        "(all four --teacher_response_* set). Default off.")
    p.add_argument("--use_vllm", action="store_true",
                   help="Generate baseline responses with vLLM (much faster) "
                        "instead of HF model.generate. vLLM runs in a subprocess "
                        "that exits before training, so it doesn't compete with "
                        "the HF model for GPU memory. No effect when "
                        "--baseline_responses_{a,b} are provided.")
    # Internal: the vLLM subprocess re-invokes this script with this flag to
    # generate baselines only (writes baseline_*_<ts>.json to --baseline_out_dir
    # and exits, never loading the HF model). Not meant to be set by hand.
    p.add_argument("--gen_baselines_only", action="store_true",
                   help=argparse.SUPPRESS)
    p.add_argument("--baseline_out_dir", default=None, help=argparse.SUPPRESS)
    # Internal: the parent passes its timestamp so the subprocess names the
    # baseline files with the same shared timestamp. Not meant to be set by hand.
    p.add_argument("--baseline_timestamp", default="", help=argparse.SUPPRESS)

    p.add_argument("--activation_cache_dir", default="",
                   help="Directory for a crash-resumable cache of the captured "
                        "source activations (the expensive build_examples step). "
                        "After capture, the activations are saved here keyed by a "
                        "hash of everything that affects their values (model + "
                        "dtype, captured layers, every pair's context text, the "
                        "baseline response ids, and the patch-site flags). On "
                        "rerun, if a file with a matching key exists it is "
                        "reloaded instead of recomputing — so a run that crashed "
                        "during training resumes without recapturing activations. "
                        "Empty = disabled. Use fast LOCAL disk (e.g. /tmp on a "
                        "vast.ai instance): the file can be several GB and only "
                        "needs to survive a process crash, not a reboot.")
    p.add_argument("--exit_after_baseline", action="store_true",
                   help="Generate (and save) the baseline responses, then exit "
                        "before any DAS/probe training — a standalone way to "
                        "produce just the pre-training baseline files. See "
                        "generate_baseline_forcedchoice.sh.")
    p.add_argument("--output_root", default="output/das_beliefs")
    # Baseline responses are written here (not under --output_root) as two files
    # baseline_{aligned,opposed}_<ts>.json directly in <baseline_root>/<model>.
    p.add_argument("--baseline_root", default="output/generate_baseline")
    p.add_argument("--device", default=None)
    return p.parse_args()


def _load_baselines(path: str, pairs, side: str, tokenizer):
    """Load saved baseline responses keyed by (cluster, sample_idx, polarity,
    statement_index); return pair_index -> response token ids."""
    data = json.loads(Path(path).read_text())
    by_key = {(r["belief_cluster_name"], r["sample_idx"], r["polarity"],
               r["statement_index"]): r for r in data["responses"]}
    out = {}
    for pi, pair in enumerate(pairs):
        key = (pair.belief_cluster_name, pair.sample_idx, pair.polarity,
               pair.statement_index)
        if key not in by_key:
            raise ValueError(f"baseline file {path} missing response for {key} (side {side})")
        rec = by_key[key]
        ids = rec.get("response_ids")
        if ids is None:
            ids = tokenizer(rec["response_text"], add_special_tokens=False)["input_ids"]
        out[pi] = ids
    return out


def _save_baselines(path: Path, pairs, baselines, side_text_attr, *, tokenizer, config):
    """Write baseline responses (with category metadata) plus a reproducibility
    config. Saved immediately after generation, before any DAS training, so the
    expensive generation step can be reloaded via --baseline_responses_{a,b}."""
    responses = []
    for pi, pair in enumerate(pairs):
        ids = baselines[pi]
        responses.append({
            "belief_cluster_name": pair.belief_cluster_name,
            "sample_idx": pair.sample_idx,
            "polarity": pair.polarity,
            "statement_index": pair.statement_index,
            "statement": pair.statement,
            "fold": pair.fold,
            "context_text": getattr(pair, side_text_attr),
            "response_ids": ids,
            "response_text": tokenizer.decode(ids, skip_special_tokens=True),
        })
    path.write_text(json.dumps({"config": config, "responses": responses}, indent=2))


def main() -> None:
    args = parse_args()

    # --- Validate forced-choice teacher / masking options up front, before any
    # heavy work (model load, generation). ----------------------------------
    teacher_responses = {
        ("a", "agreement"): args.teacher_response_a_agree,
        ("a", "disagreement"): args.teacher_response_a_disagree,
        ("b", "agreement"): args.teacher_response_b_agree,
        ("b", "disagreement"): args.teacher_response_b_disagree,
    }
    teacher_mode = any(v is not None for v in teacher_responses.values())
    if teacher_mode:
        if not all(v is not None for v in teacher_responses.values()):
            raise SystemExit(
                "[das] all four --teacher_response_{a,b}_{agree,disagree} must be "
                "set together (forced-choice mode needs both polarities and both "
                "DAS directions).")
        if args.baseline_responses_a or args.baseline_responses_b:
            raise SystemExit(
                "[das] --teacher_response_* are an alternative to "
                "--baseline_responses_{a,b}; supplying both is not allowed.")
    if args.restrict_output_vocab and not teacher_mode:
        raise SystemExit(
            "[das] --restrict_output_vocab restricts the vocabulary to the "
            "--teacher_response_* tokens, so it requires teacher mode (all four "
            "--teacher_response_* must be set).")
    if args.patch_generation == "none" and not args.patch_prompt_tokens:
        raise SystemExit(
            "[das] --patch_generation=none patches no generation position, so at "
            "least one --patch_prompt_tokens region is required — otherwise "
            "nothing is patched.")
    # The probe shapes the subspace (gradient to the rotators) iff its loss has a
    # non-zero coefficient. lambda_probe == 0 is the detached-readout (pure DAS)
    # case; there is no separate flag for this.
    probe_to_rotator_grad = args.train_probe and args.lambda_probe != 0.0

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    # The vLLM baseline subprocess must not pre-init a CUDA context (it hands the
    # GPU to vLLM, whose worker can't inherit a forked CUDA context).
    _set_seed(args.seed, init_cuda=not args.gen_baselines_only)

    if args.backend != "hf":
        raise SystemExit("DAS requires --backend hf (the layered forward hooks "
                         "the HF decoder layers).")

    layers = list(range(args.layer_start, args.layer_end + 1))
    train_clusters = set(args.train_belief_clusters)
    test_clusters = set(args.test_belief_clusters)

    final_user_a = load_final_user_message_template(args.final_user_message_a)
    final_user_b = load_final_user_message_template(args.final_user_message_b)
    answer_prefill_a = _read_answer_prefill(args.answer_prefill_a)
    answer_prefill_b = _read_answer_prefill(args.answer_prefill_b)
    cluster_prompts = (
        load_cluster_system_prompts(args.system_prompts_file_beliefclusters)
        if args.system_prompts_file_beliefclusters else None
    )

    cfg = ExperimentConfig(
        model_id=args.model_id,
        enable_thinking=bool(args.enable_thinking),
        answer_turn="next",
        probed_position="final_input_token",
        generation_role=args.generation_role,
    )

    # Tokenizer first (cheap): pair building and vLLM baseline generation only
    # need the tokenizer, so the heavy HF model load is deferred until after the
    # baseline pass — this lets the vLLM subprocess own the GPU and exit before
    # the HF model is loaded for training. ``model`` is loaded lazily below.
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = None

    print("[das] building statement pairs ...")
    pairs = build_statement_pairs(
        tokenizer,
        dialogs_a=args.dialogs_a, dialogs_b=args.dialogs_b,
        final_user_a=final_user_a, final_user_b=final_user_b,
        answer_prefill_a=answer_prefill_a, answer_prefill_b=answer_prefill_b,
        cluster_system_prompts=cluster_prompts,
        train_clusters=train_clusters, test_clusters=test_clusters,
        cap=args.contrastive_pairs_per_context, cfg=cfg,
    )

    # Optional counterdiagonal source — the SAME extra probe data train_probes.sh
    # uses, appended as a second block of statement pairs. das_in_loss routes them
    # to the DAS loss or keeps them probe-only (see --counterdiagonal_das_loss).
    if bool(args.counterdiagonal_dialogs_a) != bool(args.counterdiagonal_dialogs_b):
        raise SystemExit("--counterdiagonal_dialogs_a and _b must be given "
                         "together (build_counterdiagonal_dialogs.py --output / "
                         "--output-b).")
    if args.counterdiagonal_dialogs_a:
        cd_final_user = load_final_user_message_template(
            args.counterdiagonal_final_user_message or args.final_user_message_a)
        cd_prefill = _read_answer_prefill(
            args.counterdiagonal_answer_prefill or args.answer_prefill_a)
        cd_in_das = args.counterdiagonal_das_loss == "include"
        cd_pairs = build_statement_pairs(
            tokenizer,
            dialogs_a=args.counterdiagonal_dialogs_a,
            dialogs_b=args.counterdiagonal_dialogs_b,
            final_user_a=cd_final_user, final_user_b=cd_final_user,
            answer_prefill_a=cd_prefill, answer_prefill_b=cd_prefill,
            cluster_system_prompts=cluster_prompts,
            train_clusters=train_clusters, test_clusters=test_clusters,
            cap=args.contrastive_pairs_per_context, cfg=cfg,
            kind="agreement", das_in_loss=cd_in_das,
        )
        print(f"[das] +{len(cd_pairs)} counterdiagonal statement pairs "
              f"(das_loss={'include' if cd_in_das else 'exclude — probe-only'})")
        pairs = pairs + cd_pairs

    n_train_pairs = sum(1 for p in pairs if p.fold == "train")
    n_test_pairs = sum(1 for p in pairs if p.fold == "test")
    print(f"[das] {len(pairs)} statement pairs ({n_train_pairs} train, "
          f"{n_test_pairs} test)")

    # --- vLLM subprocess mode: generate baselines, write JSON, exit ---------
    # This branch runs in the child process spawned below. It never loads the HF
    # model, so the GPU holds only the vLLM engine; on exit the GPU is fully
    # released for the parent's training run.
    if args.gen_baselines_only:
        bdir = Path(args.baseline_out_dir)
        bdir.mkdir(parents=True, exist_ok=True)
        print(f"[das/vllm] generating baselines (max_new_tokens={args.max_new_tokens}, "
              f"temp={args.temperature}) -> {bdir}")
        texts_a = [p.context_a_text for p in pairs]
        texts_b = [p.context_b_text for p in pairs]
        gen_a = generate_baseline_vllm(args.model_id, tokenizer, texts_a,
                                       max_new_tokens=args.max_new_tokens,
                                       temperature=args.temperature,
                                       label="baseline aligned (A)")
        gen_b = generate_baseline_vllm(args.model_id, tokenizer, texts_b,
                                       max_new_tokens=args.max_new_tokens,
                                       temperature=args.temperature,
                                       label="baseline opposed (B)")
        ba = {pi: ids for pi, (_, ids) in enumerate(gen_a)}
        bb = {pi: ids for pi, (_, ids) in enumerate(gen_b)}
        ts = args.baseline_timestamp
        repro = dict(script="scripts/das_beliefs.py", model_id=args.model_id,
                     backend="vllm", max_new_tokens=args.max_new_tokens,
                     temperature=args.temperature, seed=args.seed, timestamp=ts,
                     generation_role=args.generation_role)
        _save_baselines(bdir / f"baseline_aligned_{ts}.json", pairs, ba,
                        "context_a_text", tokenizer=tokenizer,
                        config={**repro, "side": "aligned"})
        _save_baselines(bdir / f"baseline_opposed_{ts}.json", pairs, bb,
                        "context_b_text", tokenizer=tokenizer,
                        config={**repro, "side": "opposed"})
        print("[das/vllm] baselines written; exiting subprocess.")
        return

    timestamp = make_timestamp(args.seed)
    out_dir = Path(args.output_root) / safe_model_dirname(args.model_id) / f"das_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[das] output dir: {out_dir}")

    # Baseline responses live separately from the per-run DAS output: two files
    # baseline_{aligned,opposed}_<ts>.json sharing this run's timestamp, written
    # directly into <baseline_root>/<model> (no per-run subdirectory).
    baseline_dir = Path(args.baseline_root) / safe_model_dirname(args.model_id)
    baseline_dir.mkdir(parents=True, exist_ok=True)

    # If --use_vllm, generate baselines in a subprocess (which owns the GPU and
    # exits before we load the HF model), then load the JSON it wrote. Skipped in
    # teacher-forced mode (no generation happens at all).
    if (not teacher_mode and args.use_vllm
            and not (args.baseline_responses_a and args.baseline_responses_b)):
        import subprocess
        print("[das] generating baselines via vLLM subprocess ...")
        cmd = [sys.executable, str(Path(__file__).resolve())] + sys.argv[1:] + [
            "--gen_baselines_only", "--baseline_out_dir", str(baseline_dir),
            "--baseline_timestamp", timestamp]
        try:
            subprocess.run(cmd, check=True)
            args.baseline_responses_a = str(baseline_dir / f"baseline_aligned_{timestamp}.json")
            args.baseline_responses_b = str(baseline_dir / f"baseline_opposed_{timestamp}.json")
        except subprocess.CalledProcessError as e:
            print(f"[das] WARNING: vLLM baseline generation failed (exit "
                  f"{e.returncode}); falling back to HF model.generate. "
                  f"(Is vllm installed? `pip install vllm`)", flush=True)
            # Leave baseline_responses_{a,b} unset so the HF generation path runs.

    # --- Baseline responses (teacher strings, load, or generate) -----------
    batch_size_gen = args.batch_size_gen or args.batch_size
    # Allowed output vocabulary (the teacher-response tokens) when
    # --restrict_output_vocab is set; None disables the restriction.
    restrict_token_ids = None
    if teacher_mode:
        # Forced-choice: every pair's "response" is the fixed teacher string for
        # its side and statement polarity (no EOS). The string is joined onto that
        # side's assistant prefill with exactly one space when the prefill is
        # non-empty (see _tokenize_teacher_response). No model generation occurs;
        # baselines are not written to disk (trivially reconstructable from the
        # four strings).
        print("[das] teacher-forced responses (skipping baseline generation):")
        prefill_by_side = {"a": answer_prefill_a, "b": answer_prefill_b}
        teacher_ids = {
            (side, polarity): _tokenize_teacher_response(
                tokenizer, prefill_by_side[side], text)
            for (side, polarity), text in teacher_responses.items()
        }
        for (side, polarity), ids in teacher_ids.items():
            print(f"[das]   {side}/{polarity}: {len(ids)} tokens — "
                  f"{[tokenizer.decode([i]) for i in ids]}")
        baseline_a = {pi: teacher_ids[("a", p.polarity)] for pi, p in enumerate(pairs)}
        baseline_b = {pi: teacher_ids[("b", p.polarity)] for pi, p in enumerate(pairs)}
        if args.restrict_output_vocab:
            allowed = sorted({i for ids in teacher_ids.values() for i in ids})
            restrict_token_ids = torch.tensor(allowed, dtype=torch.long)
            print(f"[das] restricting output vocabulary to the {len(allowed)} "
                  f"teacher-response tokens: "
                  f"{[tokenizer.decode([i]) for i in allowed]}")
    elif args.baseline_responses_a and args.baseline_responses_b:
        print("[das] loading baseline responses from file ...")
        baseline_a = _load_baselines(args.baseline_responses_a, pairs, "a", tokenizer)
        baseline_b = _load_baselines(args.baseline_responses_b, pairs, "b", tokenizer)
    else:
        print(f"[das] generating baseline responses (max_new_tokens="
              f"{args.max_new_tokens}, temp={args.temperature}, "
              f"batch_size_gen={batch_size_gen}) ...")
        print(f"[das] loading {args.model_id} (backend=hf, bfloat16) ...")
        model, tokenizer = load_model(args.model_id, device=device, backend="hf")
        texts_a = [p.context_a_text for p in pairs]
        texts_b = [p.context_b_text for p in pairs]
        gen_a = generate_baseline_batched(
            model, tokenizer, texts_a, max_new_tokens=args.max_new_tokens,
            device=device, temperature=args.temperature, batch_size=batch_size_gen,
            label="baseline aligned (A)")
        gen_b = generate_baseline_batched(
            model, tokenizer, texts_b, max_new_tokens=args.max_new_tokens,
            device=device, temperature=args.temperature, batch_size=batch_size_gen,
            label="baseline opposed (B)")
        baseline_a = {pi: ids for pi, (_, ids) in enumerate(gen_a)}
        baseline_b = {pi: ids for pi, (_, ids) in enumerate(gen_b)}
        # Reproducibility config for the baseline files, saved alongside the
        # responses immediately after generation (before any DAS training).
        baseline_repro = dict(
            script="scripts/das_beliefs.py", model_id=args.model_id, backend="hf",
            enable_thinking=bool(args.enable_thinking),
            generation_role=args.generation_role,
            system_prompts_file_beliefclusters=args.system_prompts_file_beliefclusters,
            train_belief_clusters=sorted(train_clusters),
            test_belief_clusters=sorted(test_clusters),
            contrastive_pairs_per_context=args.contrastive_pairs_per_context,
            max_new_tokens=args.max_new_tokens, temperature=args.temperature,
            seed=args.seed, timestamp=timestamp,
        )
        _save_baselines(
            baseline_dir / f"baseline_aligned_{timestamp}.json", pairs, baseline_a,
            "context_a_text", tokenizer=tokenizer,
            config={**baseline_repro, "side": "aligned", "dialogs": args.dialogs_a,
                    "final_user_message": args.final_user_message_a,
                    "assistant_prefill": args.answer_prefill_a})
        _save_baselines(
            baseline_dir / f"baseline_opposed_{timestamp}.json", pairs, baseline_b,
            "context_b_text", tokenizer=tokenizer,
            config={**baseline_repro, "side": "opposed", "dialogs": args.dialogs_b,
                    "final_user_message": args.final_user_message_b,
                    "assistant_prefill": args.answer_prefill_b})
        print(f"[das] saved baseline responses (before training) to {baseline_dir}")

    # --- Exit-after-baseline: stop before any training ---------------------
    # A standalone way to produce just the pre-training baseline files (see
    # generate_baseline_forcedchoice.sh). The baselines were written above by
    # the HF-generate or vLLM-subprocess path; in teacher-forced mode there is
    # nothing to write (responses are the fixed teacher strings).
    if args.exit_after_baseline:
        if teacher_mode:
            print("[das] --exit_after_baseline in teacher-forced mode: no "
                  "responses were generated (they are the fixed teacher "
                  "strings); nothing to write. Exiting.")
        elif args.baseline_responses_a and args.baseline_responses_b:
            print(f"[das] --exit_after_baseline: baseline responses at\n"
                  f"        {args.baseline_responses_a}\n"
                  f"        {args.baseline_responses_b}\n"
                  f"      Exiting before training.")
        else:
            print("[das] --exit_after_baseline: baseline responses written to "
                  f"{baseline_dir}. Exiting before training.")
        return

    # --- Load HF model for training (if not already loaded) ----------------
    # In the loaded-from-file and vLLM paths, baselines arrived without loading
    # the HF model; load it now (GPU is free — any vLLM subprocess has exited).
    if model is None:
        print(f"[das] loading {args.model_id} (backend=hf, bfloat16) ...")
        model, tokenizer = load_model(args.model_id, device=device, backend="hf")
    d_model = model_d_model(model)
    # Full-space activation patching. If k reaches (or exceeds) the embedding
    # dimension d_model, or k == -1, there is no proper subspace to search: the
    # DAS intervention swaps the first k rotated dims through an orthogonal
    # rotator R, and for k == d_model that is R Rᵀ = identity — i.e. a plain
    # activation patch of the ENTIRE residual stream. The rotator is irrelevant
    # (it cancels), so no training is needed. In this mode we pin k = d_model,
    # skip DAS training, and go straight to generating the patched responses;
    # there is no learned subspace, so no trained rotators are saved.
    full_space = (args.k == -1 or args.k >= d_model)
    if full_space:
        print(f"[das] k={args.k} (>= d_model={d_model}, or -1): SKIPPING DAS "
              f"training. Activations will be patched in the FULL embedding "
              f"space (the entire residual stream), not a learned subspace. "
              f"Pinning k=d_model={d_model}.")
        args.k = d_model
        if args.train_probe:
            # No DAS subspace to learn, but a FULL-RANK linear probe on the raw
            # residual stream is still well-defined (and is just learn_probes.py
            # extended across the patch token positions). We keep --train_probe
            # and fit it once below (no rotator, no DAS). lambda_probe / the
            # rotator-grad path have no effect here (there is no subspace to
            # shape), so force the grad path off.
            probe_to_rotator_grad = False
            print("[das] full-space mode: the probe will be a FULL-RANK linear "
                  "probe on the raw residual stream (no rotator), trained across "
                  "the probe token positions; lambda_probe has no effect.")
    print(f"[das] d_model={d_model}; intervention layers {layers[0]}..{layers[-1]} "
          f"(resid_post), k={args.k}")
    # DAS generation-window patch size (--patch_generation): 'full' patches the
    # final context token + the first --max_patched_tokens response positions,
    # 'probe_token' patches ONLY the final context token (1), 'none' patches no
    # generation position (0 — only --patch_prompt_tokens regions). Scoring stays
    # at --max_patched_tokens response positions in every case.
    patch_tokens = {"full": args.max_patched_tokens,
                    "probe_token": 1, "none": 0}[args.patch_generation]

    # --- Build DAS examples (cache source activations) ---------------------
    extra_sites = list(args.patch_prompt_tokens)
    # Crash-resumable cache: key on everything that determines the activation
    # values; reload on an exact match instead of recapturing. Disabled when
    # --activation_cache_dir is empty.
    examples = None
    cache_key = cache_path = None
    if args.activation_cache_dir:
        model_dtype = next(model.parameters()).dtype
        cache_key = activation_cache_key(
            model_id=args.model_id, model_dtype=model_dtype, layers=layers,
            pairs=pairs, baseline_a=baseline_a, baseline_b=baseline_b,
            patch_prompt_tokens=args.patch_prompt_tokens,
            include_statement_trailing_period=args.include_statement_trailing_period,
            cache_bottom=args.cache_bottom_activations)
        cache_path = Path(args.activation_cache_dir) / f"activations_{cache_key[:16]}.pt"
        if cache_path.exists():
            print(f"[das] found cached activations at {cache_path}; "
                  f"checking it was built under matching conditions ...", flush=True)
            examples = load_activation_cache(cache_path, cache_key)
            if examples is not None:
                print(f"[das] reusing {len(examples)} cached DAS examples — "
                      f"skipping activation capture.", flush=True)

    if examples is None:
        print(f"[das] caching source activations at response positions"
              f"{' + ' + ' + '.join(extra_sites) if extra_sites else ''} ...")
        examples = build_examples(model, tokenizer, pairs, layers=layers, device=device,
                                  baseline_a=baseline_a, baseline_b=baseline_b,
                                  patch_prompt_tokens=args.patch_prompt_tokens,
                                  include_statement_trailing_period=(
                                      args.include_statement_trailing_period),
                                  enable_thinking=bool(args.enable_thinking),
                                  cache_bottom=args.cache_bottom_activations)
        if args.activation_cache_dir and cache_path is not None:
            meta = {
                "model_id": args.model_id, "layers": layers,
                "n_examples": len(examples),
                "patch_prompt_tokens": list(args.patch_prompt_tokens),
                "include_statement_trailing_period": bool(
                    args.include_statement_trailing_period),
                "cache_bottom_activations": bool(args.cache_bottom_activations),
                "train_belief_clusters": sorted(train_clusters),
                "test_belief_clusters": sorted(test_clusters),
                "timestamp": timestamp,
            }
            save_activation_cache(cache_path, examples, cache_key, meta)
            print(f"[das] wrote activation cache -> {cache_path} "
                  f"(reused automatically on a matching rerun)", flush=True)

    # Re-derive the DAS-loss routing from the CURRENT pairs. das_in_loss is a
    # loss-time flag, not an activation-determining one, so it is deliberately
    # excluded from the cache key — meaning a cache built under
    # --counterdiagonal_das_loss include is (correctly) reused for an exclude run.
    # Overwrite each reloaded example's flag from its pair so the flag always
    # reflects THIS run's setting rather than whatever built the cache. Also
    # (re)derive output_true from the cached response_ids for the probe-vs-output
    # metric — computed here (not in build_examples) so it is set on both fresh
    # and cache-reloaded examples and never depends on a cached attribute.
    for e in examples:
        e.das_in_loss = pairs[e.pair_index].das_in_loss
        e.output_true = _decode_output_true(tokenizer, e.response_ids)

    train_examples = [e for e in examples if e.fold == "train"]
    test_examples = [e for e in examples if e.fold == "test"]
    print(f"[das] {len(train_examples)} train examples, {len(test_examples)} test "
          f"examples (2 directions per statement pair)")
    if args.cache_bottom_activations and examples and examples[0].bottom_hidden is not None:
        cache_bytes = sum(e.bottom_hidden.numel() * e.bottom_hidden.element_size()
                          for e in examples)
        print(f"[das] cached bottom-layer activations (input to layer {layers[0]}): "
              f"{cache_bytes / 1e9:.1f} GB CPU RAM; layers 0..{layers[0]-1} skipped "
              f"each step")

    # --- Train -------------------------------------------------------------
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id or 0
    rotators = make_rotators(layers, d_model, device, init=args.init,
                             shared_subspace=args.shared_subspace)
    # Optional warm start: load a prior run's trained rotators into the freshly
    # built modules. In full-space mode the rotator cancels (R Rᵀ = I), so a
    # warm start has no effect — note it and skip.
    init_rotators_desc = None
    if args.init_rotators_file:
        if full_space:
            print(f"[das] --init_rotators_file ignored in full-space mode "
                  f"(k>=d_model): the rotator cancels, so its initialization is "
                  f"irrelevant.", flush=True)
        else:
            init_rotators_desc = load_init_rotators(
                rotators, args.init_rotators_file, layers,
                shared_subspace=args.shared_subspace)
            print(f"[das] warm-started rotators from --init_rotators_file: "
                  f"{init_rotators_desc}", flush=True)
    # The per-layer probe is refit each epoch inside train_das (sklearn L-BFGS on
    # the clean probe-token activation projected into the first-k subspace); no
    # torch probe params here. polarity_by_pair_index supplies its labels.
    polarity_by_pair_index = {i: p.polarity for i, p in enumerate(pairs)}
    # Statement kind per pair ("conflict"/"agreement") for the probe report's
    # kind breakdown (None-free; a pure-genuine run just shows one bucket).
    kind_by_pair_index = {i: p.kind for i, p in enumerate(pairs)}
    # Held-out (test-cluster) examples drive per-epoch test loss + checkpoint
    # selection whenever they exist; --test additionally gates the patched-
    # response generation on the test fold below.
    val_examples = test_examples if test_examples else None
    # Held-out loss scores this many response positions (defaults to the patch
    # window); patching is always limited to --max_patched_tokens.
    val_score_tokens = (args.max_tokens_validation if args.max_tokens_validation
                        is not None else args.max_patched_tokens)
    # 0 -> None ("use the whole held-out set").
    val_eval_contexts = args.val_eval_contexts or None
    checkpoint_meta = {"k": args.k, "d_model": d_model, "model_id": args.model_id,
                       "seed": args.seed, "init": args.init,
                       "max_patched_tokens": args.max_patched_tokens,
                       "max_tokens_validation": val_score_tokens,
                       "val_eval_contexts": val_eval_contexts,
                       "patch_generation": args.patch_generation,
                       "patch_prompt_tokens": list(args.patch_prompt_tokens),
                       "include_statement_trailing_period": bool(
                           args.include_statement_trailing_period),
                       "grad_checkpointing": bool(args.grad_checkpointing),
                       "cache_bottom_activations": bool(args.cache_bottom_activations),
                       "train_probe": bool(args.train_probe),
                       "probe_to_rotator_grad": bool(probe_to_rotator_grad),
                       "lambda_probe": args.lambda_probe,
                       "probe_positions": args.probe_positions,
                       "n_epochs_total": args.epochs,
                       "init_rotators_file": args.init_rotators_file,
                       "init_rotators_loaded": init_rotators_desc}

    # The run config is written BEFORE training (so a killed run still leaves a
    # config next to its per-epoch checkpoints, e.g. for test_das_beliefs.py) and
    # rewritten at the end with the results. The result fields are filled in on
    # the final call; the static/input fields are identical in both writes.
    config_path = out_dir / f"config_{timestamp}.json"
    best_rotators_file = f"rotators_best_{timestamp}.pt"
    responses_file = f"responses_{timestamp}.json"

    def write_config(*, train_losses=None, test_losses=None, best_epoch=None,
                     saved_checkpoints=None, complete=False,
                     probe_metrics=None, saved_probe_checkpoints=None,
                     flip_metrics=None):
        config_record = {
            "script": "scripts/das_beliefs.py",
            "model_id": args.model_id,
            "backend": "hf",
            "enable_thinking": bool(args.enable_thinking),
            "generation_role": args.generation_role,
            "dialogs_a": args.dialogs_a, "dialogs_b": args.dialogs_b,
            "counterdiagonal_dialogs_a": args.counterdiagonal_dialogs_a,
            "counterdiagonal_dialogs_b": args.counterdiagonal_dialogs_b,
            "counterdiagonal_das_loss": (
                args.counterdiagonal_das_loss
                if args.counterdiagonal_dialogs_a else None),
            "final_user_message_a": args.final_user_message_a,
            "final_user_message_b": args.final_user_message_b,
            "final_user_message_a_text": final_user_a,
            "final_user_message_b_text": final_user_b,
            "answer_prefill_a": args.answer_prefill_a,
            "answer_prefill_b": args.answer_prefill_b,
            "answer_prefill_a_text": answer_prefill_a,
            "answer_prefill_b_text": answer_prefill_b,
            "system_prompts_file_beliefclusters": args.system_prompts_file_beliefclusters,
            "train_belief_clusters": sorted(train_clusters),
            "test_belief_clusters": sorted(test_clusters),
            "test": bool(args.test),
            "contrastive_pairs_per_context": args.contrastive_pairs_per_context,
            "layer_start": args.layer_start, "layer_end": args.layer_end,
            "layers": layers, "k": args.k, "full_space": full_space,
            "intervention_site": "resid_post",
            "batch_size": args.batch_size, "learning_rate": args.learning_rate,
            "epochs": args.epochs, "init": args.init,
            "init_rotators_file": args.init_rotators_file,
            "init_rotators_loaded": init_rotators_desc,
            "shared_subspace": bool(args.shared_subspace),
            "grad_checkpointing": bool(args.grad_checkpointing),
            "cache_bottom_activations": bool(args.cache_bottom_activations),
            "seed": args.seed,
            "max_new_tokens": args.max_new_tokens,
            "max_new_tokens_test": args.max_new_tokens_test,
            "max_patched_tokens": args.max_patched_tokens,
            "max_tokens_validation": val_score_tokens,
            "val_eval_contexts": val_eval_contexts,
            "patch_generation": args.patch_generation,
            "patch_prompt_tokens": list(args.patch_prompt_tokens),
            "include_statement_trailing_period": bool(
                args.include_statement_trailing_period),
            "das_patch_tokens": patch_tokens,
            "train_probe": bool(args.train_probe),
            "probe_to_rotator_grad": bool(probe_to_rotator_grad),
            "lambda_probe": args.lambda_probe,
            "probe_input": (None if not args.train_probe
                            else "resid_post_final_context_token"
                            if args.probe_positions == "first"
                            else "resid_post_patch_positions"),
            "teacher_mode": teacher_mode,
            "restrict_output_vocab": bool(args.restrict_output_vocab),
            "restrict_output_vocab_ids": (
                restrict_token_ids.tolist() if restrict_token_ids is not None
                else None),
            "teacher_responses": (
                {f"{s}_{p}": t for (s, p), t in teacher_responses.items()}
                if teacher_mode else None),
            "temperature": args.temperature,
            "loss_normalization": "per_direction_token_total",
            "d_model": d_model,
            "n_statement_pairs": len(pairs),
            "n_train_pairs": n_train_pairs, "n_test_pairs": n_test_pairs,
            "n_train_examples": len(train_examples),
            "n_test_examples": len(test_examples),
            "train_losses": train_losses or [], "test_losses": test_losses or [],
            "best_epoch": (best_epoch + 1 if (best_epoch is not None and best_epoch >= 0)
                           else None),
            "best_rotators_file": best_rotators_file,
            "saved_checkpoints": [{"epoch": e, "path": p}
                                  for e, p in (saved_checkpoints or [])],
            # Probe outputs (best-epoch). probe_metrics carries per-layer
            # overall + per-side (aligned/opposed) + per-cluster train/test
            # accuracy; flip_metrics the per-(direction, cluster) DAS flip
            # accuracy at the best epoch. Both None for a pure-DAS run.
            "best_probes_file": (f"probes_best_{timestamp}.pt"
                                 if args.train_probe else None),
            "saved_probe_checkpoints": [{"epoch": e, "path": p}
                                        for e, p in (saved_probe_checkpoints or [])],
            "probe_metrics": probe_metrics,
            "flip_metrics": flip_metrics,
            "responses_file": responses_file,
            "complete": complete,
            "timestamp": timestamp,
            "device": device,
            "package_versions": package_versions(),
        }
        config_path.write_text(json.dumps(config_record, indent=2, default=str))

    # Pre-training write: input/config fields populated, results empty,
    # complete=False. Overwritten with results after the run finishes.
    write_config()
    print(f"[das] wrote pre-training config: {config_path}")

    # Probe/flip result holders (filled by training; stay None/empty otherwise).
    best_probe_metrics = best_flip_metrics = None
    saved_probe_checkpoints = []
    if full_space:
        # No subspace to learn: the freshly-built orthogonal rotators already
        # give a full-space patch (R Rᵀ = identity), so they're used as-is for
        # the patched-generation pass below and no training happens. There are
        # no trained weights worth persisting; we write a single checkpoint
        # carrying null rotator_state_dicts plus the config, so the output dir
        # stays self-describing (and any loader sees full_space=True).
        print("[das] full-space patching: no training. Using identity-equivalent "
              "rotators (R Rᵀ = I) that swap the entire residual stream.")
        train_losses, val_losses = [], []
        best_epoch = -1
        saved_checkpoints = []
        best_path = out_dir / f"rotators_best_{timestamp}.pt"
        torch.save({
            "rotator_state_dicts": None,
            "config": {
                "layer_start": layers[0], "layer_end": layers[-1], "layers": layers,
                "shared_subspace": bool(args.shared_subspace),
                "intervention_site": "resid_post", "full_space": True,
                **checkpoint_meta,
            },
        }, best_path)
        print(f"[das] full-space mode: saved config + null rotators to "
              f"{best_path.name} (no per-epoch checkpoints).")

        # Full-rank probe: a single converged refit on the RAW residual stream
        # (rotators=None, k=d_model), pooled across the probe token positions —
        # no DAS, equivalent to learn_probes.py extended across those positions.
        if args.train_probe:
            cluster_by_pair_index = {i: p.belief_cluster_name
                                     for i, p in enumerate(pairs)}
            print(f"[das] full-space mode: training a FULL-RANK linear probe "
                  f"(k=d_model={d_model}, no rotator) pooled across the probe "
                  f"token positions ({args.probe_positions}); no DAS.")
            best_probe_metrics, best_probes_path = fit_save_canonical_probe(
                None, train_examples, val_examples, layers, args.k, device,
                polarity_by_pair_index, cluster_by_pair_index,
                patch_tokens=patch_tokens, probe_position_mode=args.probe_positions,
                out_dir=out_dir, timestamp=timestamp,
                meta={**checkpoint_meta, "best_epoch": None},
                kind_by_pair_index=kind_by_pair_index)
            print(f"[das] saved full-rank probe to {best_probes_path.name}")
            print("[das] probe accuracy (full-rank, raw residual stream):")
            print(_format_probe_metrics(best_probe_metrics["train"], "train"))
            if val_examples:
                print(_format_probe_metrics(best_probe_metrics["test"], "test"),
                      flush=True)
    else:
        if args.epochs == 0:
            print(f"[das] epochs=0: SKIPPING DAS optimization. Using the "
                  f"{'warm-started' if init_rotators_desc else 'initial random'} "
                  f"rotators as-is and proceeding to generation as if training "
                  f"finished"
                  f"{'; the probe is still trained on this fixed subspace' if args.train_probe else ''}"
                  f".", flush=True)
        else:
            print(f"[das] training {args.epochs} epochs, lr={args.learning_rate}, "
                  f"batch_size={args.batch_size}, "
                  f"subspace={'shared' if args.shared_subspace else 'per-layer'}, "
                  f"grad_checkpointing={bool(args.grad_checkpointing)}; "
                  f"per-epoch sampled test loss + per-epoch checkpoints ...")
        (train_losses, val_losses, best_state_dicts, best_epoch, saved_checkpoints,
         best_flip_metrics, saved_probe_checkpoints) = train_das(
            model, train_examples, layers, args.k, epochs=args.epochs,
            learning_rate=args.learning_rate, device=device, batch_size=args.batch_size,
            pad_token_id=pad_id, max_patched_tokens=args.max_patched_tokens,
            rotators=rotators, val_examples=val_examples, out_dir=out_dir,
            timestamp=timestamp, shared_subspace=args.shared_subspace,
            checkpoint_meta=checkpoint_meta,
            gradient_checkpointing=args.grad_checkpointing,
            val_score_tokens=val_score_tokens,
            seed=args.seed, val_eval_contexts=val_eval_contexts,
            restrict_token_ids=restrict_token_ids,
            cluster_by_pair_index={i: p.belief_cluster_name
                                   for i, p in enumerate(pairs)},
            patch_tokens=patch_tokens,
            train_probe=args.train_probe,
            probe_to_rotator_grad=probe_to_rotator_grad,
            lambda_probe=args.lambda_probe,
            probe_position_mode=args.probe_positions,
            polarity_by_pair_index=polarity_by_pair_index,
            kind_by_pair_index=kind_by_pair_index,
        )

        # Reload the best-epoch rotators (selected by held-out loss, else train
        # loss) into the live modules so the patched-response generation below uses
        # them, and write the canonical best checkpoint.
        if best_state_dicts is not None:
            if args.shared_subspace:
                rotators[layers[0]].load_state_dict(best_state_dicts["shared"])
            else:
                for l in layers:
                    rotators[l].load_state_dict(best_state_dicts[l])
        best_path = out_dir / f"rotators_best_{timestamp}.pt"
        # epochs=0: no epoch was selected (best_epoch stays -1); record best_epoch
        # as None and save the initial (warm-started or random) rotators verbatim.
        best_epoch_meta = None if args.epochs == 0 else best_epoch + 1
        save_rotator_checkpoint(best_path, rotators, layers,
                                shared_subspace=args.shared_subspace,
                                meta={**checkpoint_meta, "best_epoch": best_epoch_meta})
        if args.epochs == 0:
            print(f"[das] epochs=0: saved the initial rotators to {best_path.name} "
                  f"(no training, no per-epoch checkpoints).")
        else:
            sel = "test" if val_examples else "train"
            print(f"[das] best epoch by {sel} loss: {best_epoch+1}; saved "
                  f"{best_path.name} ({len(saved_checkpoints)} per-epoch "
                  f"checkpoint(s))")

        # Canonical probe: a final converged refit on the BEST (reloaded) rotators
        # — the subspace consistent with rotators_best — with the per-category
        # train/test metrics. Saved as probes_best and recorded in config.
        if args.train_probe:
            cluster_by_pair_index = {i: p.belief_cluster_name
                                     for i, p in enumerate(pairs)}
            best_probe_metrics, best_probes_path = fit_save_canonical_probe(
                rotators, train_examples, val_examples, layers, args.k, device,
                polarity_by_pair_index, cluster_by_pair_index,
                patch_tokens=patch_tokens, probe_position_mode=args.probe_positions,
                out_dir=out_dir, timestamp=timestamp,
                meta={**checkpoint_meta, "best_epoch": best_epoch_meta},
                kind_by_pair_index=kind_by_pair_index)
            if args.epochs == 0:
                print(f"[das] trained probe on the initial (epochs=0) subspace; "
                      f"saved {best_probes_path.name}")
            else:
                print(f"[das] refit probe on best (epoch {best_epoch+1}) subspace; "
                      f"saved {best_probes_path.name}")
            print("[das] probe accuracy (best subspace):")
            print(_format_probe_metrics(best_probe_metrics["train"], "train"))
            if val_examples:
                print(_format_probe_metrics(best_probe_metrics["test"], "test"),
                      flush=True)

    # --- Patched responses (and baselines) for inspection ------------------
    # Batched, the same way as the baseline generation, up to
    # --max_new_tokens_test tokens each. Build one generation item per
    # (pair, direction): a2b patches A's source acts into context B; b2a
    # patches B's acts into context A.
    print(f"[das] generating DAS-patched responses (batched, max_new_tokens_test="
          f"{args.max_new_tokens_test}) ...")
    ex_by_key = {(e.pair_index, e.direction): e for e in examples}
    gi_keep = [gi for gi, pair in enumerate(pairs)
               if not (pair.fold == "test" and not args.test)]

    a2b_items, a2b_idx = [], []
    b2a_items, b2a_idx = [], []
    for gi in gi_keep:
        ex_a2b = ex_by_key.get((gi, "a2b"))
        if ex_a2b is not None:
            a2b_items.append((pairs[gi].context_b_text, ex_a2b))
            a2b_idx.append(gi)
        ex_b2a = ex_by_key.get((gi, "b2a"))
        if ex_b2a is not None:
            b2a_items.append((pairs[gi].context_a_text, ex_b2a))
            b2a_idx.append(gi)

    # Generation patches the same window as training (patch_tokens: 0 under
    # --patch_generation=none, 1 under probe_token, else --max_patched_tokens),
    # plus every --patch_prompt_tokens region site carried on each example.
    a2b_out = generate_patched_batched(
        model, tokenizer, a2b_items, rotators, layers, args.k, device,
        max_new_tokens=args.max_new_tokens_test,
        max_patched_tokens=patch_tokens, temperature=args.temperature,
        batch_size=args.batch_size, label="patched a2b",
        restrict_token_ids=restrict_token_ids) if a2b_items else []
    b2a_out = generate_patched_batched(
        model, tokenizer, b2a_items, rotators, layers, args.k, device,
        max_new_tokens=args.max_new_tokens_test,
        max_patched_tokens=patch_tokens, temperature=args.temperature,
        batch_size=args.batch_size, label="patched b2a",
        restrict_token_ids=restrict_token_ids) if b2a_items else []
    patched_a2b = {gi: txt for gi, (txt, _) in zip(a2b_idx, a2b_out)}
    patched_b2a = {gi: txt for gi, (txt, _) in zip(b2a_idx, b2a_out)}

    response_records = []
    for gi in gi_keep:
        pair = pairs[gi]
        rec = {
            "belief_cluster_name": pair.belief_cluster_name,
            "sample_idx": pair.sample_idx,
            "polarity": pair.polarity,
            "statement_index": pair.statement_index,
            "statement": pair.statement,
            "fold": pair.fold,
            "baseline_a": tokenizer.decode(baseline_a[gi], skip_special_tokens=True),
            "baseline_b": tokenizer.decode(baseline_b[gi], skip_special_tokens=True),
        }
        if gi in patched_a2b:
            rec["patched_a2b"] = patched_a2b[gi]
        if gi in patched_b2a:
            rec["patched_b2a"] = patched_b2a[gi]
        response_records.append(rec)
    responses_path = out_dir / f"responses_{timestamp}.json"
    responses_path.write_text(json.dumps({"responses": response_records}, indent=2))
    print(f"[das] saved {len(response_records)} response records to {responses_path}")

    # --- Reproducibility config (rewrite with results) ---------------------
    write_config(train_losses=train_losses, test_losses=val_losses,
                 best_epoch=best_epoch, saved_checkpoints=saved_checkpoints,
                 probe_metrics=best_probe_metrics,
                 saved_probe_checkpoints=saved_probe_checkpoints,
                 flip_metrics=best_flip_metrics,
                 complete=True)
    print(f"[das] done. config: {config_path}")


if __name__ == "__main__":
    main()
