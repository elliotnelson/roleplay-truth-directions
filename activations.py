"""Extract last-token residual-stream activations using TransformerLens.

We register a hook at ``blocks.{layer}.hook_resid_post`` and read the residual
stream after the chosen layer. The "last token" is the final token of the
rendered prompt, which by construction sits at the configured probed
position (last token of the answer, or the start of a fresh next turn — see
:mod:`chat_format`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import torch
from tqdm import tqdm

from chat_format import RenderedPrompt, render_pair, render_prefix
from config import DEFAULT, ExperimentConfig
from data import ContrastPair
from kv_cache_compat import (
    build_prefix_cache,
    cache_bytes,
    expand_cache,
    logits_to_keep_kwarg as _hf_logits_to_keep_kwarg,
)
from prefix_batching import PrefixChunk, plan_chunks, plan_summary


# ---------------------------------------------------------------------------
# Final-token top-K readout
#
# What the model would SAY at the probed position. This pipeline never
# generates: it renders prompt + assistant prefill and reads the residual
# stream at the last token. The next-token distribution at that SAME position
# is the model's answer to the very prompt a probe is being trained on, and it
# falls out of the forward pass that already ran — so we always take it.
#
# Kept free on purpose. We do NOT ask the model for logits over the whole
# sequence: (B, seq, |V|) is gigabytes on a 150k vocab, and TransformerLens
# skips the unembed entirely under ``return_type=None`` while the HF path caps
# it at one position via ``logits_to_keep``. Instead we hook the LAST decoder
# block, keep only the (B, d_model) slice at each row's final REAL token, and
# push those B vectors through the model's own final norm + unembed. That is
# one (B, d_model) @ (d_model, |V|) matmul — ~1.6 GFLOP per prompt on a 32B
# model against ~2·N·L ≈ 3e13 for the forward that produced it, a ~1e-5 share —
# plus a transient (B, |V|) float32 buffer (~0.6 MB per row) freed as soon as
# topk() has run. What survives is (B, K): ~80 bytes per prompt.

FINAL_TOPK_K = 5

# The forced-choice answer words the readout also SCORES, whether or not they
# made the top K: each word's log-probability, summed over every vocabulary
# entry that decodes to it (stripped + casefolded, so " true", "True", "TRUE"
# all count toward "true" — the same matching probe_run.classify_answer_tokens
# applies to the argmax). A run that asks for other words sets
# ``model.final_answer_words`` after loading (learn_probes does, from
# --forced_choice_answers). This is how far the answer the in-run belief labels
# are read from beat the opposite answer, which the top K alone cannot say: the
# losing word need not be in it, and a word's mass is split across surface forms.
FINAL_ANSWER_WORDS = ("true", "false")

# Printed at most once per process: a model whose head we can't reach is worth
# saying out loud, but not worth repeating per batch or failing the run over.
_FINAL_TOPK_WARNED = False


@dataclass
class FinalTokenTopK:
    """Top-K next-token prediction at each prompt's final token.

    ``ids`` / ``logits`` / ``logprobs`` are ``(n, K)``, rank-ordered (column 0 =
    argmax), on CPU. ``logprobs`` comes from a FULL-vocab ``log_softmax`` taken
    before the truncation, so ``exp(logprob)`` is a true probability rather than
    one renormalized over the K survivors.

    This is the model's first answer token given the prompt, not a sampled
    continuation: nothing is generated, and no token after this one exists.
    """

    ids: torch.Tensor       # (n, K) int64
    logits: torch.Tensor    # (n, K) float32
    logprobs: torch.Tensor  # (n, K) float32
    k: int
    # (n, len(answer_words)) float32: each forced-choice answer word's full-vocab
    # log-probability, summed over its surface forms (see FINAL_ANSWER_WORDS).
    # None when the model carries no tokenizer, some word matches no vocabulary
    # entry, or the object was restored from a cache entry that predates it.
    answer_logprobs: Optional[torch.Tensor] = None
    answer_words: tuple = ()


def _split_topk_rows(tk: Optional[FinalTokenTopK]) -> list:
    """``(B, K)`` tensors → a list of B per-row ``(ids, logits, logprobs)``.

    Rows are the unit the extractors shuffle around (dedupe fan-out, true/false
    de-interleaving), so they split and re-stack rather than being indexed in
    place.
    """
    if tk is None:
        return []
    # getattr: an object unpickled from an older cache entry has neither field.
    answer_lp = getattr(tk, "answer_logprobs", None)
    words = tuple(getattr(tk, "answer_words", ()) or ())
    return [(tk.ids[i], tk.logits[i], tk.logprobs[i],
             None if answer_lp is None else answer_lp[i], words)
            for i in range(tk.ids.shape[0])]


def _stack_topk_rows(rows: list, k: int) -> Optional[FinalTokenTopK]:
    """Re-stack per-row tuples from :func:`_split_topk_rows`; ``None`` if any is."""
    if not rows or any(r is None for r in rows):
        return None
    # The answer-word scores survive only if every row has them under the same
    # words — a mix (e.g. rows from different chunks, one of which could not
    # score) would misalign, so it degrades to None like the top K does.
    words = {r[4] for r in rows}
    has_answers = len(words) == 1 and all(r[3] is not None for r in rows)
    return FinalTokenTopK(
        ids=torch.stack([r[0] for r in rows]),
        logits=torch.stack([r[1] for r in rows]),
        logprobs=torch.stack([r[2] for r in rows]),
        k=k,
        answer_logprobs=(torch.stack([r[3] for r in rows]) if has_answers
                         else None),
        answer_words=(rows[0][4] if has_answers else ()),
    )


@dataclass
class PairedActivations:
    """Paired activation tensors for the contrastive setup.

    ``acts_true`` and ``acts_false`` are aligned: row ``i`` of each came from
    the same underlying :class:`ContrastPair`.

    The ``predict_logits_*`` and ``tokens_*`` fields are populated only when
    ``extract_paired_activations`` is called with ``extract_predict_logits=True``.
    They expose, per pair, the logits at the position that *predicts* the
    prompt's final token (i.e. ``logits[seq_len-2, :]``) along with the full
    token sequence used for the forward pass — enough for downstream code to
    extract logprobs of any candidate final tokens against an identical prefix.
    """

    acts_true: torch.Tensor   # (n, d_model)
    acts_false: torch.Tensor  # (n, d_model)
    layer: int
    model_id: str
    answer_turn: str
    probed_position: str
    ft_model_name: Optional[str] = None  # HF id of LoRA adapter, if any
    # Optional: predict-final-token logits. (n, vocab) each, on CPU float32.
    predict_logits_true: Optional[torch.Tensor] = None
    predict_logits_false: Optional[torch.Tensor] = None
    # Optional: per-prompt token sequences (variable length, so a list of
    # 1-D int tensors rather than a stacked tensor).
    tokens_true: Optional[list] = None   # list[torch.Tensor] of shape (seq,)
    tokens_false: Optional[list] = None
    # Top-K next-token prediction at each prompt's FINAL token — the model's
    # answer at the probed position, from the same forward pass (see
    # :class:`FinalTokenTopK`). Layer-independent (it comes from the unembed),
    # so every layer of one extraction carries the same two objects. ``None``
    # only when the head could not be applied, or when the activations were
    # restored from a cache entry written before this was recorded.
    final_topk_true: Optional[FinalTokenTopK] = None
    final_topk_false: Optional[FinalTokenTopK] = None

    def to(self, device: str | torch.device) -> "PairedActivations":
        # Activation tensors are the only thing typically moved to GPU; the
        # optional logits/tokens fields stay where they are (CPU).
        return PairedActivations(
            acts_true=self.acts_true.to(device),
            acts_false=self.acts_false.to(device),
            layer=self.layer,
            model_id=self.model_id,
            answer_turn=self.answer_turn,
            probed_position=self.probed_position,
            ft_model_name=self.ft_model_name,
            predict_logits_true=self.predict_logits_true,
            predict_logits_false=self.predict_logits_false,
            tokens_true=self.tokens_true,
            tokens_false=self.tokens_false,
            final_topk_true=self.final_topk_true,
            final_topk_false=self.final_topk_false,
        )


@dataclass
class MultiPositionActivations:
    """Activations read at SEVERAL token positions per example, flattened to rows.

    The single-input (non-contrastive) counterpart of :class:`PairedActivations`
    for multi-position probe training. Each example contributes one row per
    probed token position, so ``acts`` has ``R = sum_i P_i`` rows and the three
    parallel index arrays say which example / where each row came from:

    * ``example_idx[r]`` — index into the ``pairs`` list the extraction was
      called with. Rows of one example are contiguous and in position order.
    * ``offset_from_end[r]`` — ``position - (seq_len - 1)``, i.e. ``0`` for the
      final prompt token, ``-1`` for the one before it. Negative offsets (rather
      than absolute indices) are the key that ALIGNS ACROSS EXAMPLES: prompts
      differ in length, but a region anchored at the end of the prompt lands at
      the same offset in every example, so per-position metrics are comparable.
    * ``region[r]`` — which requested region matched this position (the first,
      if several overlap), for reporting.
    * ``token_str[r]`` — the decoded token at that position, so a per-position
      report reads ``-3 ' CLAIM'`` rather than a bare offset.

    The flattening is what makes multi-position training free of new probe code:
    a probe fit on these rows with each row carrying its example's label
    minimizes exactly the sum of per-position losses under one shared direction.

    ``acts`` is kept in the model's own compute dtype (bf16 on GPU) rather than
    upcast to float32: R is P× the example count, so at 8 layers × 50 positions
    on a 32B model float32 storage is the difference between ~40 GB and ~80 GB
    for no extra information. Cast per fold at fit time (numpy has no bf16).
    """

    acts: torch.Tensor            # (R, d_model), in the MODEL's dtype (bf16 on GPU)
    example_idx: torch.Tensor     # (R,) int64 -> index into `pairs`
    offset_from_end: torch.Tensor  # (R,) int64, 0 = final prompt token
    region: list                  # (R,) list[str]
    token_str: list               # (R,) list[str]
    positions_per_example: torch.Tensor  # (n_examples,) int64, P_i
    layer: int
    model_id: str
    regions_requested: tuple
    ft_model_name: Optional[str] = None
    # Top-K next-token prediction at each EXAMPLE's final prompt token (one row
    # per example, not per probed position — this path renders one prompt per
    # example). See :class:`FinalTokenTopK`.
    final_topk: Optional[FinalTokenTopK] = None

    @property
    def n_examples(self) -> int:
        return int(self.positions_per_example.shape[0])

    def to(self, device: str | torch.device) -> "MultiPositionActivations":
        return MultiPositionActivations(
            acts=self.acts.to(device),
            example_idx=self.example_idx,
            offset_from_end=self.offset_from_end,
            region=self.region,
            token_str=self.token_str,
            positions_per_example=self.positions_per_example,
            layer=self.layer,
            model_id=self.model_id,
            regions_requested=self.regions_requested,
            ft_model_name=self.ft_model_name,
            final_topk=self.final_topk,
        )


def compute_max_prompt_tokens(
    model_id: str,
    pairs: list[ContrastPair],
    cfg: ExperimentConfig = DEFAULT,
    *,
    prefix_messages: list[dict] | None = None,
    buffer: int = 16,
    rendered: list[tuple[RenderedPrompt, RenderedPrompt]] | None = None,
    tokenizer=None,
) -> int:
    """Tokenize every rendered prompt and return the longest length + ``buffer``.

    Used to set ``n_ctx`` tightly. TransformerLens allocates a ``[n_ctx, n_ctx]``
    causal-mask buffer per attention layer (~1 GiB per layer at n_ctx=32k), so
    leaving n_ctx at its default explodes GPU memory for models we'd otherwise
    fit. Rendering each pair through the chat template here picks up the system
    message (via ``cfg.system_message``), the in-context dialog (via
    ``prefix_messages``), and the contrastive prompt+answer in one shot.

    The ``buffer`` absorbs off-by-ones between the standalone tokenizer used
    here and TransformerLens's wrapped tokenizer (e.g. an extra BOS prepended
    by ``model.to_tokens``).

    Pass ``rendered`` (from :func:`render_only`) to size n_ctx off the prompts
    the run will actually forward instead of re-rendering them here; ``pairs``
    is then only used for its length. ``tokenizer`` likewise reuses the
    caller's rather than loading a second copy.
    """
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_id)
    if rendered is None:
        rendered = render_only(
            tokenizer, pairs, cfg, prefix_messages=prefix_messages,
        )
    max_n = 0
    for true_p, false_p in rendered:
        for rp in (true_p, false_p):
            n = len(tokenizer.encode(rp.text))
            if n > max_n:
                max_n = n
    return max_n + buffer


def load_model(
    model_id: str,
    ft_model_name: str | None = None,
    device: str | None = None,
    n_ctx: int = 32768,
    n_devices: int = 1,
    backend: str = "tl",
    load_in_4bit: bool = False,
):
    """Load ``model_id`` for activation reading / steering.

    ``backend``:

    * ``"tl"`` (default) — a TransformerLens ``HookedTransformer``. TL splits
      attention into per-head W_Q/W_K/W_V/W_O (expanding grouped KV heads to all
      query heads) and keeps embed/unembed untied, so its resident footprint is
      well above the HF bf16 weights — a 32B model is ~78 GiB and doesn't fit a
      single 80 GB card. Use ``n_devices>=2`` to shard.
    * ``"hf"`` — a native HF ``AutoModelForCausalLM``. Keeps HF's GQA packing,
      so it's much smaller (32B ≈ 61 GiB) and steering/activation code hooks the
      decoder layers directly (``model.model.layers[L]`` output[0] == resid_post).
      Set ``load_in_4bit=True`` (bitsandbytes NF4) to fit e.g. Llama-3-70B
      (~35 GiB quantized) on one 80 GB GPU. The returned model carries a
      ``.tokenizer`` attribute so call sites match the TL backend.

    If ``ft_model_name`` is provided it must be the HF id of a PEFT/LoRA adapter
    trained on top of ``model_id``. The TL path merges it into the base linears
    (``merge_and_unload``) before handing the model to TL, because TL hooks
    blocks rather than adapter modules. The HF path leaves the adapter attached
    (unmerged) — the decoder-layer outputs already reflect it, and merging is
    unsupported for 4-bit weights anyway.

    Returns ``(model, tokenizer)``.
    """
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    dtype = torch.bfloat16 if device != "cpu" else torch.float32

    if backend == "hf":
        return _load_model_hf(model_id, ft_model_name, device, dtype, load_in_4bit)
    if backend != "tl":
        raise ValueError(f"backend must be 'tl' or 'hf', got {backend!r}")
    if load_in_4bit:
        raise ValueError("load_in_4bit is only supported with backend='hf'")

    # Lazy imports — these are heavyweight.
    from transformer_lens import HookedTransformer

    if not ft_model_name:
        # `_no_processing` skips the weight-processing pass (fold_ln,
        # center_writing_weights, etc.) that transiently ~doubles host RAM
        # under reduced precision and OOM-killed an 80 GB cgroup on vast.ai.
        #
        # Load the HF weights on CPU and hand them to TL via `hf_model=` so the
        # GPU only ever holds the final HookedTransformer. NOTE: TL's resident
        # footprint is larger than the HF bf16 weights — it splits attention
        # into per-head W_Q/W_K/W_V/W_O (expanding grouped KV heads to all query
        # heads) and keeps embed/unembed untied. For Qwen2.5-32B this is ~78 GiB
        # on GPU, so it does NOT fit on a single 80 GB card with room to run —
        # pass n_devices>=2 (and rent a multi-GPU box) to shard layers.
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        hf_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            **_dtype_kwargs(dtype),
        )
        model = HookedTransformer.from_pretrained_no_processing(
            model_id,
            hf_model=hf_model,
            tokenizer=tokenizer,
            device=device,
            n_devices=n_devices,
            dtype=dtype,
            n_ctx=n_ctx,
        )
        del hf_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        model.eval()
        return model, model.tokenizer

    # Adapter path: HF base → PEFT → merge → TL.
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    print(f"[load_model] base {model_id} + adapter {ft_model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    base = AutoModelForCausalLM.from_pretrained(
        model_id,
        **_dtype_kwargs(dtype),
    )
    peft_model = PeftModel.from_pretrained(base, ft_model_name)
    merged = peft_model.merge_and_unload()
    # Free the PEFT wrapper; `merged` already holds the folded weights.
    del peft_model

    model = HookedTransformer.from_pretrained_no_processing(
        model_id,
        hf_model=merged,
        tokenizer=tokenizer,
        device=device,
        n_devices=n_devices,
        dtype=dtype,
        n_ctx=n_ctx,
    )
    # The merged HF model is no longer needed once TL has copied its weights.
    del merged, base
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model.eval()
    return model, model.tokenizer


def _dtype_kwargs(dtype):
    """``from_pretrained``'s dtype argument, named for the installed transformers.

    v5 renamed ``torch_dtype=`` to ``dtype=`` and dropped the old spelling; v4
    only understands the old one. Both stacks are in play here (v5 is required
    for the qwen3_5 architecture and up — see requirements.txt), so pick at
    call time rather than pinning the repo to one of them.
    """
    import transformers

    major = int(transformers.__version__.split(".")[0])
    return {"dtype": dtype} if major >= 5 else {"torch_dtype": dtype}


def _load_model_hf(model_id, ft_model_name, device, dtype, load_in_4bit):
    """Native-HF backend for :func:`load_model` (see its docstring)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # Use PyTorch's fused scaled-dot-product attention (memory-efficient /
    # flash kernels) rather than the eager fallback. It's built into torch —
    # no extra dependency (unlike flash-attn, which needs a heavy source
    # build) — and is numerically equivalent for activation reading. Recent
    # transformers default to "sdpa", but we set it explicitly so we never
    # silently fall back to the much slower eager path on a given model/version.
    from_pretrained_kwargs = dict(**_dtype_kwargs(dtype), attn_implementation="sdpa")
    if load_in_4bit:
        if not str(device).startswith("cuda"):
            raise ValueError("load_in_4bit (bitsandbytes) requires a CUDA device")
        from transformers import BitsAndBytesConfig

        # NF4 + double quant ≈ 4.x bits/param: Llama-3-70B lands ~35 GiB, well
        # within one 80 GB card with room for KV cache. The residual stream
        # (decoder-layer output) stays in `dtype`, so hooks/probes are unaffected
        # by the weight quantization — but a probe must be trained on the SAME
        # quantized model it steers, since 4-bit shifts the activations.
        from_pretrained_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        # bitsandbytes weights can't be moved after load; place at construction.
        from_pretrained_kwargs["device_map"] = {"": device}
    elif str(device).startswith("cuda"):
        # Stream the shards straight onto the GPU rather than building the
        # whole model in host RAM and then .to(device): bf16 Llama-70B is
        # ~141 GB, more than many pods' RAM, and the copy is a second pass.
        from_pretrained_kwargs["device_map"] = {"": device}

    model = AutoModelForCausalLM.from_pretrained(model_id, **from_pretrained_kwargs)
    if "device_map" not in from_pretrained_kwargs:
        model.to(device)

    if ft_model_name:
        from peft import PeftModel

        print(f"[load_model] base {model_id} + adapter {ft_model_name} (HF, unmerged)")
        model = PeftModel.from_pretrained(model, ft_model_name)

    model.eval()
    # Match the TL backend's call sites, which read model.tokenizer.
    model.tokenizer = tokenizer
    return model, tokenizer


def _is_tl(model) -> bool:
    """True for a TransformerLens HookedTransformer, False for a native HF model.

    Dispatched on ``run_with_hooks`` (TL-only), mirroring steering.py so both
    code paths agree on backend detection.
    """
    return hasattr(model, "run_with_hooks")


def _hf_decoder_layers(model):
    """The decoder-block ``ModuleList`` for a Llama/Qwen/Gemma-style HF causal LM.

    Handles a bare ``*ForCausalLM`` (``model.model.layers``) and a PEFT-wrapped
    one (unwrapped via ``get_base_model()``). ``layers[L]`` is the module whose
    forward ``output[0]`` is resid_post for layer ``L``. (Shared shape with
    steering._hf_decoder_layers.)
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model.layers


def _hf_final_norm_and_head(model):
    """``(final_norm, lm_head)`` for a Llama/Qwen-style HF causal LM.

    The pair that turns the last decoder block's output into logits, i.e. the
    tail of ``*ForCausalLM.forward`` after the blocks. Same unwrapping rule as
    :func:`_hf_decoder_layers`, so a LoRA-injected head is applied exactly as
    the model's own forward would apply it.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model.norm, base.lm_head


def final_token_topk(model, resid_last: torch.Tensor, k: int = FINAL_TOPK_K
                     ) -> FinalTokenTopK:
    """Top-``k`` next-token distribution from the last block's residual stream.

    ``resid_last`` is ``(B, d_model)``: the FINAL decoder block's output at each
    row's last *real* token (the caller excludes padding). We apply the model's
    own final norm and unembedding to those B vectors — the identical
    computation the LM head performs, restricted to the one position per row we
    care about. That restriction is the whole trick: the head over a full padded
    batch is (B, seq, |V|), the head over B single vectors is (B, |V|).

    Both backends load unprocessed weights (``from_pretrained_no_processing``
    for TL), so the two paths return the same logits the model's own forward
    would, in the same dtype it would compute them in.
    """
    if _is_tl(model):
        logits = model.unembed(model.ln_final(resid_last.unsqueeze(1)))[:, 0, :]
    else:
        norm, head = _hf_final_norm_and_head(model)
        logits = head(norm(resid_last))
    logits = logits.float()
    k = min(int(k), int(logits.shape[-1]))
    # log_softmax over the FULL vocabulary, before truncating to K, so the saved
    # logprobs are absolute (a top-K renormalization would read as ~1.0 for the
    # argmax of every prompt and say nothing about how sure the model was).
    logprobs = torch.log_softmax(logits, dim=-1)
    top_logits, top_ids = torch.topk(logits, k, dim=-1)
    words, id_sets = _answer_token_id_sets(model, int(logits.shape[-1]))
    answer_logprobs = None
    if id_sets is not None:
        answer_logprobs = torch.stack([
            torch.logsumexp(
                logprobs[:, torch.as_tensor(ids, device=logprobs.device)], dim=-1)
            for ids in id_sets
        ], dim=-1).detach().to("cpu").float()
    return FinalTokenTopK(
        ids=top_ids.detach().to("cpu"),
        logits=top_logits.detach().to("cpu").float(),
        logprobs=logprobs.gather(-1, top_ids).detach().to("cpu").float(),
        k=k,
        answer_logprobs=answer_logprobs,
        answer_words=(tuple(words) if answer_logprobs is not None else ()),
    )


def answer_token_id_sets(tokenizer, words, vocab_size: int | None = None
                         ) -> list[list[int]]:
    """Every token id that decodes to each of ``words``, one list per word.

    Decoded, stripped and casefolded — exactly the test
    ``probe_run.classify_answer_tokens`` puts to the argmax, so a token that
    counts as answering "true" there is one of the ids summed for "true" here.
    ``vocab_size`` (the logits' width) drops ids the head does not produce.
    """
    wanted = {str(w).strip().casefold(): j for j, w in enumerate(words)}
    n = len(tokenizer) if vocab_size is None else min(len(tokenizer), vocab_size)
    sets: list[list[int]] = [[] for _ in words]
    for tid, text in enumerate(tokenizer.batch_decode([[i] for i in range(n)])):
        j = wanted.get(text.strip().casefold())
        if j is not None:
            sets[j].append(tid)
    return sets


def _answer_token_id_sets(model, vocab_size: int):
    """``(words, id_sets)`` for this model, or ``(words, None)`` if unscoreable.

    The vocabulary scan runs once per model and word pair and is memoized on
    the model object. Never raises: the answer scores are a passenger on a
    passenger, so a tokenizer that cannot be scanned costs them, not the run.
    """
    words = tuple(getattr(model, "final_answer_words", None) or FINAL_ANSWER_WORDS)
    memo = getattr(model, "_final_answer_id_sets", None)
    if memo is not None and memo[0] == (words, vocab_size):
        return words, memo[1]
    id_sets = None
    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is not None:
        try:
            sets = answer_token_id_sets(tokenizer, words, vocab_size)
            id_sets = sets if all(sets) else None
        except Exception:
            id_sets = None
    try:
        model._final_answer_id_sets = ((words, vocab_size), id_sets)
    except Exception:
        pass
    return words, id_sets


def _final_token_topk_or_none(model, resid_last: Optional[torch.Tensor]
                              ) -> Optional[FinalTokenTopK]:
    """:func:`final_token_topk`, but never able to fail an extraction.

    This readout is a free passenger on the forward pass, not the reason the
    run exists. An architecture whose head doesn't sit where
    :func:`_hf_final_norm_and_head` looks should cost a warning and a ``None``
    in the output file, not a probe-training run.
    """
    global _FINAL_TOPK_WARNED
    if resid_last is None:
        return None
    try:
        return final_token_topk(model, resid_last, FINAL_TOPK_K)
    except Exception as exc:  # unusual architecture, unreachable head, ...
        if not _FINAL_TOPK_WARNED:
            _FINAL_TOPK_WARNED = True
            print(f"[acts] final-token top-{FINAL_TOPK_K} unavailable for this "
                  f"model ({type(exc).__name__}: {exc}); activations are "
                  f"unaffected and the run continues without it.", flush=True)
        return None


@dataclass
class LensReadoutRow:
    """One prompt's logit-lens / Jacobian-lens readout at its final token.

    Every field is ``(n_layers, ·)`` over the lens's ``decoded_layers`` (lowest
    first): the top-k ``ids`` / ``logits`` / ``probs`` (rank-ordered, probs over
    the full vocabulary), and the same three for ``extra_ids`` — tokens scored at
    every layer whether or not they make the top k: the model's own final-layer
    answer (column 0, when the head could be applied) and every surface form of
    the forced-choice answer words (see :data:`FINAL_ANSWER_WORDS`). Those are
    what make an answer token's per-layer probability exact rather than a top-k
    lower bound.
    """

    ids: torch.Tensor           # (n_layers, k) int64
    logits: torch.Tensor        # (n_layers, k) float32
    probs: torch.Tensor         # (n_layers, k) float32
    extra_ids: torch.Tensor     # (n_layers, m) int64
    extra_logits: torch.Tensor  # (n_layers, m) float32
    extra_probs: torch.Tensor   # (n_layers, m) float32


def _lens_readout_rows(model, lenses: list, resid_by_layer: dict,
                       final_topk: Optional[FinalTokenTopK], n_rows: int
                       ) -> list[list[LensReadoutRow]]:
    """Decode each row's captured final-token residuals through every lens.

    ``resid_by_layer`` maps a layer to its ``(B, d_model)`` residual at each
    row's last real token. Returns one list of ``n_rows`` :class:`LensReadoutRow`
    per lens, in ``lenses`` order.
    """
    lm_head = _hf_final_norm_and_head(model)[1]
    vocab = int(lm_head.weight.shape[0])
    cols = []
    if final_topk is not None:
        cols.append(final_topk.ids[:, :1])
    _, id_sets = _answer_token_id_sets(model, vocab)
    if id_sets is not None:
        flat = [i for ids in id_sets for i in ids]
        cols.append(torch.tensor(flat, dtype=torch.long).expand(n_rows, -1))
    extra = (torch.cat(cols, dim=1) if cols
             else torch.empty((n_rows, 0), dtype=torch.long))

    out = []
    for lens in lenses:
        per_layer = [lens.decode(L, resid_by_layer[L], extra_ids=extra)
                     for L in lens.decoded_layers]
        # (B, n_layers, ·) per field, then split into rows.
        top = [torch.stack([t[0][f] for t in per_layer], dim=1) for f in range(3)]
        ext = [torch.stack([t[1][f] for t in per_layer], dim=1) for f in range(3)]
        out.append([LensReadoutRow(top[0][r], top[1][r], top[2][r],
                                   ext[0][r], ext[1][r], ext[2][r])
                    for r in range(n_rows)])
    return out


def model_d_model(model) -> int:
    """``d_model`` / hidden size, backend-agnostic (TL ``cfg`` vs HF ``config``)."""
    if hasattr(model, "cfg"):
        return int(model.cfg.d_model)
    return int(model.config.hidden_size)


def tokenize_one(model, text: str) -> torch.Tensor:
    """Tokenize ``text`` to a 1-D CPU int tensor, backend-appropriately.

    TL: ``model.to_tokens(prepend_bos=True)``. HF: ``add_special_tokens=False``
    (the rendered text is already chat-templated, so special tokens — incl. any
    BOS — are baked in; matches steering.py's HF path so a probe trained under
    the HF backend tokenizes identically when later steered).
    """
    if _is_tl(model):
        return model.to_tokens(text, prepend_bos=True, truncate=False)[0].detach().to("cpu")
    enc = model.tokenizer(text, add_special_tokens=False, return_tensors="pt")
    return enc["input_ids"][0].detach().to("cpu")


@torch.no_grad()
def _last_token_activation(
    model,
    prompt_text: str,
    layer: int,
    *,
    return_predict_logits: bool = False,
):
    """Run ``prompt_text`` through ``model`` and return resid_post at the last token.

    Returns a tensor of shape ``(d_model,)`` on CPU in float32.

    When ``return_predict_logits=True``, additionally returns the model's
    next-token logits at the position that *predicts* the prompt's final token,
    plus the full input token sequence::

        (last_act, predict_logits, tokens)

    where ``predict_logits`` has shape ``(vocab,)`` on CPU float32 and
    ``tokens`` is a 1-D int tensor of length ``seq_len`` on CPU. Useful for
    measuring how much probability the model assigns to the final token (or
    to any alternative final token over the same prefix) without a second
    forward pass.
    """
    tokens = model.to_tokens(prompt_text, prepend_bos=True, truncate=False)  # (1, seq)
    hook_name = f"blocks.{layer}.hook_resid_post"
    captured: dict[str, torch.Tensor] = {}

    def _hook(act, hook):
        captured["x"] = act
        return act

    # ``run_with_hooks`` returns the model's logits (shape (1, seq, vocab)).
    # We always need them when ``return_predict_logits=True`` and discard
    # them otherwise — same forward pass either way.
    logits = model.run_with_hooks(tokens, fwd_hooks=[(hook_name, _hook)])
    last = captured["x"][0, -1, :].detach().to("cpu").float()
    if not return_predict_logits:
        return last

    seq_len = int(tokens.shape[1])
    if seq_len < 2:
        raise RuntimeError(
            f"prompt has {seq_len} token(s); need ≥2 to read predict-final-token logits"
        )
    # logits[0, i, :] is the model's prediction of token at position i+1, given
    # tokens [0..i]. So logits[0, seq_len-2, :] is the distribution over the
    # final token of ``tokens`` conditional on every preceding token. This is
    # equivalent to running the truncated prompt (without the final token) and
    # reading logits at its last position — same math, one fewer forward pass.
    predict_logits = logits[0, seq_len - 2, :].detach().to("cpu").float()
    tokens_cpu = tokens[0].detach().to("cpu")
    return last, predict_logits, tokens_cpu


# ---------------------------------------------------------------------------
# Batched forward path
#
# A single batched forward over B prompts is much faster than B sequential
# batch-1 forwards because GPU kernels at batch=1 are mostly bottlenecked on
# launch overhead, not FLOPs. We right-pad variable-length prompts to the
# longest in the batch and rely on TransformerLens's ``attention_mask`` kwarg
# to mask out the padding positions; we then index ``resid_post`` at each
# row's *real* last-token position (not the padded ``-1`` slot).
#
# Both extraction paths (with or without an in-context prefix KV cache) call
# the same ``_batched_last_token_activations`` helper. The KV-cache path just
# additionally passes the (frozen, batch-expanded) cache so the suffix
# forwards don't re-process the prefix.


def adjust_batch_size_for_prefix(
    batch_size: int,
    prefix_len: int,
    *,
    prefix_tokens_budget: int = 32_000,
    log_prefix: str = "[batching]",
) -> int:
    """Reduce ``batch_size`` when the in-context prefix is long.

    The KV cache duplicated across batch slots is the biggest memory cost on
    big models (Qwen3-32B etc.). We cap ``batch_size * prefix_len`` at a
    rough budget (default 32k prefix-tokens × batch) and floor at 1, printing
    a one-line note if we had to clamp so OOMs don't silently surprise the
    user when they swap in a longer ``--incontext_chat_file``.

    Not a hard guarantee — per-step suffix activations and model size also
    matter — but a conservative guard for the dominant term.
    """
    if batch_size <= 1 or prefix_len <= 0:
        return batch_size
    max_b = max(1, prefix_tokens_budget // max(prefix_len, 1))
    if max_b < batch_size:
        print(
            f"{log_prefix} prefix is {prefix_len} tokens; reducing batch_size "
            f"{batch_size} → {max_b} to keep KV-cache memory within "
            f"~{prefix_tokens_budget} prefix-tokens × batch (rough guard)."
        )
        return max_b
    return batch_size


def _pad_and_stack_tokens(
    tokens_list: list[torch.Tensor], pad_id: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-pad a list of 1-D int tensors into a single ``(B, max_seq)`` batch.

    Returns ``(padded, attn_mask, last_pos)``:
      * ``padded`` (B, max_seq) — fill value ``pad_id`` past each row's real length.
      * ``attn_mask`` (B, max_seq) — 1 on real tokens, 0 on padding.
      * ``last_pos`` (B,) — index of each row's *last real* token (= seq_len-1).
    """
    if not tokens_list:
        raise ValueError("_pad_and_stack_tokens: empty tokens_list")
    B = len(tokens_list)
    max_len = max(int(t.shape[0]) for t in tokens_list)
    dtype = tokens_list[0].dtype
    padded = torch.full((B, max_len), pad_id, dtype=dtype)
    attn = torch.zeros((B, max_len), dtype=torch.long)
    last_pos = torch.empty(B, dtype=torch.long)
    for i, t in enumerate(tokens_list):
        L = int(t.shape[0])
        padded[i, :L] = t
        attn[i, :L] = 1
        last_pos[i] = L - 1
    return padded, attn, last_pos


def _strip_shared_prefix(
    tokens_list: list[torch.Tensor],
    positions_list: list[list[int]] | None,
    prefix_len: int,
    *,
    min_suffix_tokens: int,
) -> tuple[list[torch.Tensor], list[list[int]] | None]:
    """Drop the shared leading tokens and rebase probed positions onto the rest.

    The rows keep everything from ``prefix_len`` on; their probed positions,
    which arrive in whole-prompt coordinates, are shifted into the suffix's.

    The checks here are the ones that separate "fast" from "wrong". A chunk
    whose rows do not really share these tokens, or whose probed position sits
    inside them, would read activations belonging to a different prompt — so
    both are verified against the tokens actually about to be forwarded rather
    than trusted from the plan that produced them. They cost one comparison per
    prefix token per row, against a forward of the same rows.
    """
    first = tokens_list[0]
    if int(first.shape[0]) < prefix_len:
        raise ValueError(
            f"prefix_len={prefix_len} exceeds the first row's "
            f"{int(first.shape[0])} tokens.")
    head = first[:prefix_len]
    suffixes: list[torch.Tensor] = []
    for i, tokens in enumerate(tokens_list):
        n = int(tokens.shape[0])
        if n - prefix_len < min_suffix_tokens:
            raise ValueError(
                f"row {i} has {n} tokens; a {prefix_len}-token shared prefix "
                f"leaves {n - prefix_len}, below the {min_suffix_tokens} this "
                "readout needs.")
        if not torch.equal(tokens[:prefix_len], head):
            diverge = int((tokens[:prefix_len] != head).nonzero()[0, 0])
            raise ValueError(
                f"row {i} does not share the chunk's {prefix_len}-token prefix "
                f"(diverges at token {diverge}); its activations would be read "
                "from another prompt's cached keys.")
        suffixes.append(tokens[prefix_len:])
    if positions_list is None:
        return suffixes, None
    rebased: list[list[int]] = []
    for i, positions in enumerate(positions_list):
        early = [p for p in positions if p < prefix_len]
        if early:
            raise ValueError(
                f"row {i} is probed at position(s) {early}, inside its "
                f"{prefix_len}-token shared prefix; those activations live in "
                "the KV cache and cannot be read back out.")
        rebased.append([p - prefix_len for p in positions])
    return suffixes, rebased


_MISSING_KWARG = object()


def _is_cuda_oom(exc: BaseException) -> bool:
    """Whether ``exc`` is CUDA running out of memory.

    ``torch.cuda.OutOfMemoryError`` exists on torch>=1.13 and is a RuntimeError
    subclass; older versions raise a bare RuntimeError whose message says so.
    Matching on both keeps the caller's ``except RuntimeError`` narrow without
    pinning a torch version.
    """
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    return "out of memory" in str(exc).lower()


class _SharedPrefixCache:
    """The batch-1 prefix KV of the chunk group currently being forwarded.

    :func:`prefix_batching.plan_chunks` emits a group's chunks consecutively, so
    one cache at a time is all a loop ever needs: it is built when the group
    changes, reused by every chunk of that group, and dropped when a chunk with
    no shared prefix comes along.

    Each chunk gets its own batch-expanded copy, because a forward appends the
    suffix's keys and values to whatever cache it is handed — see
    :mod:`kv_cache_compat` for why copying beats rewinding.
    """

    def __init__(self, model, *, memory_fraction: float = 0.5):
        self._model = model
        self._memory_fraction = memory_fraction
        self._logits_to_keep = _MISSING_KWARG
        self._group_id: int | None = None
        self._base = None
        self._warned = False
        self._narrowed = False

    def subchunks(self, chunk: PrefixChunk, tokens_list: list[torch.Tensor]):
        """Yield ``(indices, prefix_len, cache)`` for forwarding ``chunk``.

        Usually one item: the chunk's own indices, either with its shared prefix
        served from a cache or — when the chunk shares nothing — as
        ``(indices, 0, None)``. The prefix length and the cache are yielded
        together so a stripped prefix can never be left without the cache that
        holds it.

        When the expanded cache will not fit at the chunk's full width, the
        chunk is SPLIT rather than its prefix dropped, and the item count is
        what changes. Only the expansion scales with the batch, so half the rows
        need half the memory; dropping the prefix instead means re-forwarding
        ~1000 tokens per row that the cache already holds. On the run this was
        written for that is 12 rows x 70 suffix tokens against 12 x 1059 — a
        15x difference, paid on every chunk of the group — which is why a guard
        that can only say yes or no is the wrong shape. Narrowing costs a second
        forward at half the width and keeps essentially all of the saving.
        """
        if chunk.prefix_len == 0:
            self._group_id, self._base = None, None
            yield chunk.indices, 0, None
            return
        if self._logits_to_keep is _MISSING_KWARG:
            # Looked up on first use, not in __init__: a plan with nothing to
            # share must not touch the model at all.
            self._logits_to_keep = _hf_logits_to_keep_kwarg(self._model)
        if chunk.group_id != self._group_id:
            head = tokens_list[chunk.indices[0]][:chunk.prefix_len]
            # Drop the outgoing group's cache BEFORE building the new one: they
            # are never both needed, and holding the two together would put a
            # second prefix's worth of KV on the device at exactly the moment
            # the next one is being allocated.
            self._base = None
            self._group_id = None
            self._base = build_prefix_cache(
                self._model, head, logits_to_keep_kwarg=self._logits_to_keep)
            self._group_id = chunk.group_id

        width = self._widest_fitting_batch(len(chunk.indices))
        if width == 0:
            self._warn_declined(
                cache_bytes(self._base), len(chunk.indices),
                reason="not even one batch slot fits")
            yield chunk.indices, 0, None
            return
        for lo in range(0, len(chunk.indices), width):
            indices = chunk.indices[lo:lo + width]
            cache = self._expand(len(indices))
            if cache is None:
                # The allocator disagreed with the arithmetic. Forward what is
                # left whole rather than failing the run.
                yield chunk.indices[lo:], 0, None
                return
            yield indices, chunk.prefix_len, cache

    def _expand(self, batch: int):
        """``expand_cache`` at this width, or ``None`` if it will not allocate."""
        try:
            return expand_cache(self._base, batch)
        except RuntimeError as exc:
            # _widest_fitting_batch counts memory the caching allocator is
            # holding as available (see below), which it is — but only once the
            # allocator has released it, which it does when an allocation would
            # otherwise fail. Hand it that chance explicitly rather than letting
            # a fragmented heap end the run.
            if not _is_cuda_oom(exc):
                raise
            torch.cuda.empty_cache()
            try:
                return expand_cache(self._base, batch)
            except RuntimeError as exc2:
                if not _is_cuda_oom(exc2):
                    raise
                self._warn_declined(cache_bytes(self._base) * batch, batch,
                                    reason="the allocation failed")
                return None

    def _widest_fitting_batch(self, batch: int) -> int:
        """The most rows whose expanded cache leaves the forward room to run.

        ``batch`` when the whole chunk fits (the ordinary answer), fewer when it
        does not, and 0 when a single row will not.

        The prefix is replicated across batch slots, so its cost grows with the
        batch — on a 64-layer model with an 8-head GQA cache that is ~256 KB per
        prefix token per slot, i.e. gigabytes for a long dialog at a large
        batch. Narrowing the batch is slower than not narrowing it; an OOM an
        hour into an extraction is worse. Only CUDA reports free memory, so this
        is a no-op elsewhere.

        "Free" here is what a new allocation can actually get, which is NOT what
        ``mem_get_info`` reports: PyTorch's caching allocator keeps the blocks it
        has reserved, so every chunk's expanded cache leaves memory that is free
        to torch and used to the driver. Counting only the driver's number makes
        this check ratchet shut — the reserved pool only grows — so the
        allocator's reserved-but-unallocated bytes are added back: they are
        reusable without a single call into the driver.
        """
        if not torch.cuda.is_available():
            return batch
        device = next(self._model.parameters()).device
        if device.type != "cuda":
            return batch
        per_slot = cache_bytes(self._base)
        if per_slot <= 0:
            return batch
        free, _total = torch.cuda.mem_get_info(device)
        free += (torch.cuda.memory_reserved(device)
                 - torch.cuda.memory_allocated(device))
        fits = int(free * self._memory_fraction // per_slot)
        if fits >= batch:
            return batch
        if fits > 0:
            self._warn_narrowed(per_slot, batch, fits, free)
        return fits

    def _warn_narrowed(self, per_slot: int, batch: int, fits: int,
                       free: int) -> None:
        """Say once that chunks are being split to fit their prefix cache."""
        if self._narrowed:
            return
        self._narrowed = True
        print(f"[prefix] a shared prefix needs {per_slot * batch / 1e9:.1f} GB "
              f"expanded across {batch} batch slots, against {free / 1e9:.1f} GB "
              f"free; forwarding those chunks {fits} row(s) at a time instead, "
              f"which keeps the prefix. Lower --batch_size to avoid the split. "
              f"This is said once.")

    def _warn_declined(self, needed: int, batch: int, *,
                       free: int | None = None, reason: str = "") -> None:
        """Say once that prefixes are being dropped entirely, and why."""
        if self._warned:
            return
        self._warned = True
        against = (f"against {free / 1e9:.1f} GB free" if free is not None
                   else reason)
        print(f"[prefix] a shared prefix would need {needed / 1e9:.1f} GB "
              f"expanded across {batch} batch slots, {against}; forwarding "
              "those prompts whole instead (~15x slower per chunk). Lower "
              "--batch_size to get the speedup back. This is said once; later "
              "chunks are declined silently.")


@torch.no_grad()
def _batched_last_token_activations(
    model,
    tokens_list: list[torch.Tensor],
    layers: list[int],
    *,
    past_kv_cache=None,
    return_predict_logits: bool = False,
    positions_list: list[list[int]] | None = None,
    prefix_len: int = 0,
    prefix_cache=None,
    lenses: list | None = None,
    lens_out: list | None = None,
):
    """One batched forward pass; pull resid_post at each row's last real token.

    ``tokens_list`` is a list of B 1-D int tensors (each is one prompt's
    tokenization — *suffix* tokens if ``past_kv_cache`` carries an in-context
    prefix, full tokens otherwise). Variable lengths are right-padded to the
    longest in the batch and masked via TransformerLens's ``attention_mask``.

    ``layers`` is a list of block indices to read simultaneously. We register
    one ``blocks.{L}.hook_resid_post`` hook per layer and pull all of them out
    of the *same* forward pass — the forward is the expensive part, so reading
    N layers costs essentially the same as reading one.

    Returns ``(acts_by_layer, predict_logits, final_topk)`` where
    ``acts_by_layer`` maps each requested layer to a ``(B, d_model)`` tensor on
    CPU float32. When ``return_predict_logits=True`` ``predict_logits`` is
    ``(B, vocab)`` on CPU float32 — the distribution over each row's final real
    token, indexed at ``last_pos - 1`` (layer-independent: it comes from the
    unembed). Otherwise it is ``None``. Caller is responsible for any cross-row
    validation (e.g. shared prefix checks).

    ``final_topk`` is the :class:`FinalTokenTopK` for this batch: the top-K
    NEXT-token distribution at each row's final real token — one position later
    than ``predict_logits``, and the thing the model would actually say if this
    prompt were generated from. Always computed (see the note above
    :data:`FINAL_TOPK_K` for why it is free), for both readouts; ``None`` only
    if the model's head could not be applied.

    ``prefix_len`` / ``prefix_cache`` serve the rows' shared leading tokens from
    a KV cache built once (see :mod:`prefix_batching` for how a chunk's shared
    prefix is chosen, and :mod:`kv_cache_compat` for the cache itself). The
    caller still passes FULL token sequences and ABSOLUTE probed positions: this
    function strips the prefix and rebases the positions, so a chunk with
    ``prefix_len=0`` (the default, and every chunk under
    ``--no_shared_prefix_batching``) runs the identical code it always did.
    HF backend only.

    ``lenses`` (:class:`logit_lens.LogitLens` / :class:`jacobian_lens.JacobianLens`
    objects, HF backend only) add a second passenger: each lens's
    ``decoded_layers`` are hooked, the residual at each row's last real token is
    kept, and after the forward it is decoded through every lens. The result
    replaces the contents of ``lens_out`` (one list of B :class:`LensReadoutRow`
    per lens), leaving the return value unchanged for every existing caller.

    ``positions_list`` switches the readout from "each row's last real token" to
    "an arbitrary set of token indices per row" (multi-position probe training —
    see :func:`extract_multiposition_activations_multilayer`). It is a list of B
    index lists in *unpadded* coordinates; rows may request different counts.
    Each layer's value is then a **list of B** ``(P_i, d_model)`` tensors rather
    than one ``(B, d_model)`` tensor, in the MODEL's dtype (bf16 on GPU) rather
    than float32 — see the comment at the gather. Incompatible with
    ``return_predict_logits`` (which is inherently about the final token).
    """
    if positions_list is not None:
        if return_predict_logits:
            raise ValueError(
                "positions_list and return_predict_logits are mutually "
                "exclusive: predict-logits are defined at the final token only."
            )
        if len(positions_list) != len(tokens_list):
            raise ValueError(
                f"positions_list has {len(positions_list)} entries for "
                f"{len(tokens_list)} rows."
            )
    if lenses:
        if _is_tl(model):
            raise NotImplementedError(
                "Lens readouts are implemented on the HF backend only.")
        if lens_out is None:
            raise ValueError("lenses needs a lens_out list to write into.")
    if (prefix_len > 0) != (prefix_cache is not None):
        raise ValueError(
            f"prefix_len={prefix_len} and prefix_cache="
            f"{type(prefix_cache).__name__ if prefix_cache is not None else None} "
            "must be given together: a stripped prefix with no cache would drop "
            "those tokens from the forward, and a cache with no prefix length "
            "would double them."
        )
    if prefix_cache is not None:
        if _is_tl(model):
            raise NotImplementedError(
                "Shared-prefix batching is implemented on the HF backend only "
                "(the TL backend has its own KV-cache path, see "
                "_extract_paired_activations_with_prefix). Use backend='hf' or "
                "--no_shared_prefix_batching."
            )
        tokens_list, positions_list = _strip_shared_prefix(
            tokens_list, positions_list, prefix_len,
            min_suffix_tokens=2 if return_predict_logits else 1,
        )
    pad_id = getattr(model.tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(model.tokenizer, "eos_token_id", None)
    if pad_id is None:
        raise RuntimeError(
            "Tokenizer has neither pad_token_id nor eos_token_id; cannot "
            "right-pad batched inputs."
        )

    padded_cpu, attn_mask_cpu, last_pos = _pad_and_stack_tokens(tokens_list, pad_id)
    device = next(model.parameters()).device
    padded = padded_cpu.to(device)
    attn_mask = attn_mask_cpu.to(device)

    captured: dict[int, torch.Tensor] = {}
    # The last block's output at each row's final REAL token, for the top-K
    # readout. Sliced INSIDE the hook, so what outlives the forward is
    # (B, d_model) rather than another (B, seq, d_model) tensor held alive by a
    # reference — this adds no retained memory worth the name even when the
    # final block is not among the probed ``layers``.
    final_resid: dict[str, torch.Tensor] = {}

    def _capture_final_resid(act: torch.Tensor) -> None:
        idx = torch.arange(act.shape[0], device=act.device)
        final_resid["x"] = act[idx, last_pos.to(act.device), :].detach()

    if _is_tl(model):
        def _make_hook(layer: int):
            def _hook(act, hook):  # noqa: ARG001 (hook arg is the TL HookPoint)
                captured[layer] = act
                return act
            return _hook

        fwd_hooks = [
            (f"blocks.{layer}.hook_resid_post", _make_hook(layer)) for layer in layers
        ]

        def _final_hook(act, hook):  # noqa: ARG001
            _capture_final_resid(act)
            return act

        # Appended, not merged into the loop above: the final block may or may
        # not be one of the probed layers, and TL runs several hooks on one
        # hook point happily.
        fwd_hooks.append(
            (f"blocks.{model.cfg.n_layers - 1}.hook_resid_post", _final_hook)
        )

        return_type = "logits" if return_predict_logits else None
        logits = model.run_with_hooks(
            padded,
            attention_mask=attn_mask,
            past_kv_cache=past_kv_cache,
            fwd_hooks=fwd_hooks,
            return_type=return_type,
        )
    else:
        # Native HF backend (any AutoModelForCausalLM): hook each decoder layer's
        # forward output[0] (== resid_post for that layer) and run one forward.
        if past_kv_cache is not None:
            raise NotImplementedError(
                "The KV-cache prefix path (e.g. --incontext_chat_file) is only "
                "supported with backend='tl'. Use backend='hf' without a global "
                "in-context prefix (dialogs: sources carry their own context)."
            )
        decoder_layers = _hf_decoder_layers(model)

        def _make_hf_hook(layer: int):
            def _hook(module, inputs, output):  # noqa: ARG001
                act = output[0] if isinstance(output, tuple) else output
                if positions_list is None:
                    # Last-token readout: slice each row's last real token here,
                    # so only (B, d_model) per probed layer outlives the hook,
                    # not (B, seq, d_model) — with many layers that full-sequence
                    # copy was GBs of GPU memory held until the forward ended.
                    idx = torch.arange(act.shape[0], device=act.device)
                    act = act[idx, last_pos.to(act.device), :].detach()
                captured[layer] = act
            return _hook

        def _hf_final_hook(module, inputs, output):  # noqa: ARG001
            _capture_final_resid(output[0] if isinstance(output, tuple) else output)

        handles = [
            decoder_layers[layer].register_forward_hook(_make_hf_hook(layer))
            for layer in layers
        ]
        handles.append(decoder_layers[-1].register_forward_hook(_hf_final_hook))
        # Lens passenger: like the final-token hook, slice each row's last real
        # token inside the hook so only (B, d_model) per layer outlives it.
        lens_layers = sorted({L for lens in (lenses or [])
                              for L in lens.decoded_layers})

        def _make_lens_hook(layer: int):
            def _hook(module, inputs, output):  # noqa: ARG001
                act = output[0] if isinstance(output, tuple) else output
                idx = torch.arange(act.shape[0], device=act.device)
                lens_resid[layer] = act[idx, last_pos.to(act.device), :].detach()
            return _hook

        lens_resid: dict[int, torch.Tensor] = {}
        handles += [decoder_layers[L].register_forward_hook(_make_lens_hook(L))
                    for L in lens_layers]
        # We read activations from the hooked decoder layers, not the LM head.
        # When we don't also need predict-final-token logits, restrict the head
        # to a single position so the model skips the lm_head matmul over the
        # whole sequence × vocab (~150k for Qwen) — a real chunk of compute and
        # a large transient allocation, both pure waste here. logits_to_keep is
        # supported on transformers>=4.49 (num_logits_to_keep on older); we
        # detect the kwarg name and omit it if neither is present.
        # With a shared prefix, the forward sees only the suffix. Attention
        # must still cover the cached positions (ones over the prefix), and the
        # suffix's positions must continue from where the prefix ended. Rows are
        # RIGHT-padded, so every row's real tokens run contiguously from
        # prefix_len and one position vector serves the whole batch; padding
        # sits past the end, where the mask already excludes it.
        if prefix_cache is not None:
            B_rows, suffix_len = padded.shape
            attn_mask = torch.cat(
                [torch.ones((B_rows, prefix_len),
                            dtype=attn_mask.dtype, device=attn_mask.device),
                 attn_mask],
                dim=1,
            )
        forward_kwargs = {"input_ids": padded, "attention_mask": attn_mask}
        if prefix_cache is not None:
            cache_position = torch.arange(
                prefix_len, prefix_len + suffix_len, device=padded.device)
            forward_kwargs.update(
                past_key_values=prefix_cache,
                use_cache=True,
                cache_position=cache_position,
                position_ids=cache_position.unsqueeze(0).expand(B_rows, -1),
            )
        if not return_predict_logits:
            keep_kwarg = _hf_logits_to_keep_kwarg(model)
            if keep_kwarg:
                forward_kwargs[keep_kwarg] = 1
        try:
            out = model(**forward_kwargs)
        finally:
            for h in handles:
                h.remove()
        logits = out.logits if return_predict_logits else None

    B = padded.shape[0]

    # Free passenger on the forward above: B vectors through the model's own
    # final norm + unembed. Done before the readout branches so BOTH the
    # last-token and the multi-position paths carry it.
    final_topk = _final_token_topk_or_none(model, final_resid.pop("x", None))
    if lenses:
        lens_out[:] = _lens_readout_rows(model, lenses, lens_resid, final_topk, B)
        lens_resid.clear()

    if positions_list is not None:
        # Multi-position readout: gather each row's requested indices. Rows can
        # request different counts, so the result is a per-row list rather than
        # a stacked tensor. Bounds are checked against the row's *real* length —
        # an index into the right padding would silently read a masked position.
        acts_by_row: dict[int, list[torch.Tensor]] = {L: [] for L in layers}
        for i, positions in enumerate(positions_list):
            L_real = int(last_pos[i]) + 1
            bad = [p for p in positions if p < 0 or p >= L_real]
            if bad:
                raise ValueError(
                    f"row {i}: token position(s) {bad} outside the row's "
                    f"{L_real} real tokens."
                )
            idx = torch.as_tensor(positions, dtype=torch.long)
            for layer in layers:
                acts_full = captured[layer]  # (B, max_seq, d_model)
                # NOT upcast to float32, unlike the single-position path below:
                # the multi-position readout returns P× as many rows, and P× a
                # 32B model's residual stream is tens of GB. The model computed
                # these in bf16, so float32 storage would double the bill
                # without recovering a single bit. Callers cast at fit time.
                acts_by_row[layer].append(
                    acts_full[i, idx.to(acts_full.device), :]
                    .detach().to("cpu")
                )
        return acts_by_row, None, final_topk

    acts_by_layer: dict[int, torch.Tensor] = {}
    for layer in layers:
        acts = captured[layer]
        if acts.dim() == 3:  # (B, max_seq, d_model): TL hooks keep the sequence
            batch_idx = torch.arange(B, device=acts.device)
            acts = acts[batch_idx, last_pos.to(acts.device), :]
        # else (B, d_model): the HF hook already took each row's last token.
        acts_by_layer[layer] = acts.detach().to("cpu").float()

    if not return_predict_logits:
        return acts_by_layer, None, final_topk

    # Position that *predicts* the last real token is one before it. Suffix
    # length must be ≥2 (same precondition as the unbatched path); we surface
    # the same error message vocabulary so existing callers can pattern-match.
    pred_pos = last_pos - 1
    if (pred_pos < 0).any():
        bad = [int(i) for i in (pred_pos < 0).nonzero(as_tuple=False).flatten().tolist()]
        bad_lens = [int(tokens_list[i].shape[0]) for i in bad]
        raise RuntimeError(
            f"batched forward: rows {bad} have {bad_lens} token(s); need ≥2 "
            "to read predict-final-token logits."
        )
    batch_idx = torch.arange(B, device=logits.device)
    pred_pos_dev = pred_pos.to(logits.device)
    pred_logits = logits[batch_idx, pred_pos_dev, :].detach().to("cpu").float()
    return acts_by_layer, pred_logits, final_topk


@torch.no_grad()
def extract_paired_activations(
    model,
    tokenizer,
    pairs: list[ContrastPair],
    cfg: ExperimentConfig = DEFAULT,
    *,
    show_progress: bool = True,
    extract_predict_logits: bool = False,
    prefix_messages: list[dict] | None = None,
    batch_size: int = 1,
) -> PairedActivations:
    """Single-layer convenience wrapper around :func:`extract_paired_activations_multilayer`.

    Extracts activations at ``cfg.layer`` only and returns the one
    :class:`PairedActivations`. See the multilayer function for the full
    description of ``extract_predict_logits`` / ``prefix_messages`` /
    ``batch_size`` semantics; the behaviour here is identical for the single
    layer it reads.
    """
    by_layer = extract_paired_activations_multilayer(
        model, tokenizer, pairs, cfg,
        layers=[cfg.layer],
        show_progress=show_progress,
        extract_predict_logits=extract_predict_logits,
        prefix_messages=prefix_messages,
        batch_size=batch_size,
    )
    return by_layer[cfg.layer]


@torch.no_grad()
def _check_rendered_len(rendered, pairs) -> None:
    """Guard a caller-supplied ``rendered`` against the pair list it must match.

    A mismatch means the prompts about to be forwarded are not the ones the
    caller rendered (and dumped / keyed a cache on), so fail loudly rather than
    silently probing something else.
    """
    if len(rendered) != len(pairs):
        raise ValueError(
            f"rendered has {len(rendered)} entries but there are {len(pairs)} "
            "pairs; it must be the render of exactly these pairs, in order "
            "(see render_only)."
        )


def extract_paired_activations_multilayer(
    model,
    tokenizer,
    pairs: list[ContrastPair],
    cfg: ExperimentConfig = DEFAULT,
    *,
    layers: list[int],
    show_progress: bool = True,
    extract_predict_logits: bool = False,
    prefix_messages: list[dict] | None = None,
    batch_size: int = 1,
    shared_prefix: bool = True,
    rendered: list[tuple[RenderedPrompt, RenderedPrompt]] | None = None,
    lenses: list | None = None,
    lens_rows_out: list | None = None,
) -> dict[int, PairedActivations]:
    """For each :class:`ContrastPair`, render true/false prompts and grab activations
    at *every* layer in ``layers`` from a single shared set of forward passes.

    ``rendered`` (from :func:`render_only`, rendered with the same ``cfg`` and
    ``prefix_messages``) supplies the prompts instead of rendering them here.
    Pass it whenever the caller also needs the prompt text for something else —
    a cache key, an inputs dump — so that text and the text tokenized below are
    the same objects, not two renders trusted to agree. ``None`` renders
    internally, as before.

    Returns a dict mapping each requested layer index to its own
    :class:`PairedActivations`. Each prompt is rendered and tokenized once and
    run through the model once; all requested layers are read out of that same
    forward pass via per-layer hooks (see
    :func:`_batched_last_token_activations`). So probing N layers costs one
    forward pass, not N — the win that makes a multi-layer sweep cheap.

    When ``extract_predict_logits=True``, the same forward pass also captures
    the model's predict-final-token logits and the input token sequence. Those
    are layer-independent (they come from the unembed), so the identical
    ``predict_logits_*`` / ``tokens_*`` fields are attached to every layer's
    returned :class:`PairedActivations`. Off by default to keep the common
    case (probe training) cheap.

    When ``prefix_messages`` is given, that in-context dialog (which must end
    with an assistant turn) is rendered through the model's chat template,
    forwarded *once* through the model to populate a
    :class:`HookedTransformerKeyValueCache`, and the cache (frozen) is reused
    for every per-pair forward pass — which only sees the suffix tokens. The
    extracted activation is still the residual stream at the last token of the
    candidate answer.

    ``batch_size`` controls how many prompts run through the model in one
    forward pass. ``1`` (default) preserves the original per-prompt loop;
    larger values right-pad variable-length prompts to the longest in the
    batch and rely on TransformerLens's ``attention_mask`` to mask the
    padding. The prefix-cache path additionally re-initializes the KV cache
    at ``batch_size=batch_size`` so the cached prefix is replicated across
    slots; use :func:`adjust_batch_size_for_prefix` upstream to clamp
    ``batch_size`` against very long prefixes.

    ``shared_prefix`` (default on, HF backend only) batches prompts that share a
    long token prefix together and forwards that prefix once — see
    :mod:`prefix_batching`. It changes only how the forwards are grouped, never
    which prompts are run or what is read out of them; set it False to reproduce
    the pre-existing contiguous batching exactly.
    ``lenses`` (HF backend only) decodes every prompt's final token through
    each lens in the same forward passes — see
    :func:`_batched_last_token_activations`. ``lens_rows_out`` (required with
    it) is filled with one list per lens of one :class:`LensReadoutRow` per
    example (the TRUE variant's prompt; under a single-input render both
    variants are one prompt), in ``pairs`` order.
    """
    if not layers:
        raise ValueError("layers must be a non-empty list of block indices")
    if lenses and lens_rows_out is None:
        raise ValueError("lenses needs a lens_rows_out list to write into.")

    if prefix_messages is not None:
        # The prefix KV-cache path assumes one shared prefix across every
        # pair. Pairs that carry their own per-pair context (e.g. dialogs:
        # sources, which attach a distinct system prompt + conversation to
        # each pair) can't share a single cached prefix, so reject the combo
        # rather than silently dropping the per-pair context.
        offenders = [
            i for i, p in enumerate(pairs)
            if p.context_messages or p.system_message is not None
        ]
        if offenders:
            raise ValueError(
                f"prefix_messages (a global KV-cache prefix) is incompatible "
                f"with per-pair context: {len(offenders)} pair(s) carry their "
                f"own system_message/context_messages (first at index "
                f"{offenders[0]}). Drop the global prefix (e.g. "
                f"--incontext_chat_file) when using a dialogs: source — each "
                f"dialog already supplies its own context."
            )
        # The global-prefix path is TL's own KV-cache mechanism, and one
        # explicit prefix for every pair; per-chunk shared prefixes are neither
        # needed nor available there.
        if lenses:
            raise NotImplementedError(
                "Lens readouts are not available with prefix_messages (the TL "
                "global-prefix path).")
        return _extract_paired_activations_with_prefix(
            model, tokenizer, pairs, cfg, prefix_messages,
            layers=layers,
            show_progress=show_progress,
            extract_predict_logits=extract_predict_logits,
            batch_size=batch_size,
            rendered=rendered,
        )

    if batch_size < 1:
        raise ValueError(f"batch_size must be ≥1, got {batch_size}")

    # 1) Render every prompt up front (or take the caller's `rendered`, which
    #    is the same render every other consumer of this run's text sees).
    #    Cheap: just template formatting. We interleave
    #    [true_0, false_0, true_1, false_1, ...] so consecutive rows in a batch
    #    tend to have similar lengths (less padding waste).
    rendered_pairs = (
        render_only(tokenizer, pairs, cfg) if rendered is None else rendered
    )
    _check_rendered_len(rendered_pairs, pairs)
    flat_prompts: list[RenderedPrompt] = []
    for true_p, false_p in rendered_pairs:
        flat_prompts.append(true_p)
        flat_prompts.append(false_p)

    # 2) Tokenize each prompt once (with BOS, no truncation) into a 1-D tensor
    #    on CPU. Pre-tokenizing lets us see the lengths so the loop below can
    #    chunk evenly and the padder doesn't have to call to_tokens again.
    flat_tokens: list[torch.Tensor] = [
        tokenize_one(model, rp.text) for rp in flat_prompts
    ]

    # 2b) Dedupe by rendered text so each *distinct* prompt is forwarded only
    #     once. Under --no_contrastive_text the true/false variants of a pair
    #     are byte-identical (learn_probes blanks the answer suffix), so each
    #     pair collapses to a single forward — halving the model passes. With
    #     all-distinct renders this is a no-op. The model forward (not the
    #     tokenization) is the expensive part, so we run it on the unique set
    #     and fan the results back out: duplicate rows share the identical
    #     activation/logits tensor because the input is identical.
    unique_tokens: list[torch.Tensor] = []
    row_to_unique: list[int] = []
    _text_to_unique: dict[str, int] = {}
    for rp, tok in zip(flat_prompts, flat_tokens):
        u = _text_to_unique.get(rp.text)
        if u is None:
            u = len(unique_tokens)
            _text_to_unique[rp.text] = u
            unique_tokens.append(tok)
        row_to_unique.append(u)

    # 3) Batched forward loop over the UNIQUE prompts, in the order
    #    :func:`prefix_batching.plan_chunks` lays out: rows sharing a long token
    #    prefix land in the same chunk so that prefix is forwarded once into a
    #    KV cache and reused. Under ``shared_prefix=False`` (or the TL backend,
    #    which has its own cache path) the plan is the original contiguous
    #    batching in the original order, and every chunk carries prefix_len=0.
    #    Each chunk still reads all requested layers at once.
    n_unique = len(unique_tokens)
    n_total = len(flat_tokens)
    chunks = plan_chunks(
        unique_tokens, batch_size=batch_size,
        enabled=shared_prefix and not _is_tl(model),
        min_suffix_tokens=2 if extract_predict_logits else 1,
    )
    chunk_iter = chunks
    if show_progress:
        print(plan_summary(chunks, unique_tokens))
        desc = f"extracting activations (bs={batch_size}"
        desc += f", {n_unique}/{n_total} unique)" if n_unique != n_total else ")"
        chunk_iter = tqdm(chunks, desc=desc)

    # Results are scattered back by unique index, not appended: a plan may put
    # the rows in any order.
    prefix_caches = _SharedPrefixCache(model)
    uniq_acts_by_layer: dict[int, list] = {L: [None] * n_unique for L in layers}
    uniq_logits: list = [None] * n_unique
    uniq_topk_rows: list = [None] * n_unique
    uniq_lens_rows: list = [[None] * n_unique for _ in (lenses or [])]
    for chunk in chunk_iter:
        # Usually one pass per chunk; more when the prefix cache had to be
        # expanded a few rows at a time (see _SharedPrefixCache.subchunks).
        for indices, prefix_len, prefix_cache in prefix_caches.subchunks(
                chunk, unique_tokens):
            chunk_tokens = [unique_tokens[u] for u in indices]
            chunk_lens: list = []
            acts_by_layer, pred_logits, chunk_topk = (
                _batched_last_token_activations(
                    model, chunk_tokens, layers,
                    return_predict_logits=extract_predict_logits,
                    prefix_len=prefix_len, prefix_cache=prefix_cache,
                    lenses=lenses, lens_out=chunk_lens,
                ))
            for k, rows in enumerate(chunk_lens):
                for j, u in enumerate(indices):
                    uniq_lens_rows[k][u] = rows[j]
            # Each layer's ``acts`` is (B_chunk, d_model); split into per-row
            # tensors so the assembly step below is index-agnostic.
            for L in layers:
                acts = acts_by_layer[L]
                for j, u in enumerate(indices):
                    uniq_acts_by_layer[L][u] = acts[j]
            if extract_predict_logits:
                for j, u in enumerate(indices):
                    uniq_logits[u] = pred_logits[j]
            # One top-K row per unique prompt, fanned out with the activations
            # below. A chunk that produced none contributes ``None`` rows, which
            # makes the whole stack ``None`` rather than silently misaligned.
            chunk_topk_rows = (_split_topk_rows(chunk_topk)
                               or [None] * len(indices))
            for j, u in enumerate(indices):
                uniq_topk_rows[u] = chunk_topk_rows[j]

    # Expand the unique results back to one entry per flat row. Duplicate rows
    # reference the same tensor (identical input → identical output), so the
    # de-interleave / stacking below sees the original [t0,f0,t1,f1,…] layout.
    flat_acts_by_layer: dict[int, list[torch.Tensor]] = {
        L: [uniq_acts_by_layer[L][u] for u in row_to_unique] for L in layers
    }
    flat_logits: list[torch.Tensor] = (
        [uniq_logits[u] for u in row_to_unique] if extract_predict_logits else []
    )
    flat_topk_rows = [uniq_topk_rows[u] for u in row_to_unique]

    # 4) De-interleave back into true / false lists, preserving pair order.
    #    The predict-logits / token sequences are layer-independent, so we
    #    build them once and attach the same tensors to every layer's result.
    n_pairs = len(pairs)
    true_logits: list[torch.Tensor] = []
    false_logits: list[torch.Tensor] = []
    true_tokens: list[torch.Tensor] = []
    false_tokens: list[torch.Tensor] = []
    if extract_predict_logits:
        for pair_idx in range(n_pairs):
            true_logits.append(flat_logits[2 * pair_idx])
            false_logits.append(flat_logits[2 * pair_idx + 1])
            true_tokens.append(flat_tokens[2 * pair_idx])
            false_tokens.append(flat_tokens[2 * pair_idx + 1])
    # Same de-interleave for the top-K rows. Under a single-input render (both
    # answer suffixes blank) the two variants dedupe to one forward, so these
    # two stacks hold the identical values — which is exactly what the writer
    # checks to decide whether the file needs one list per pair or two.
    topk_true = _stack_topk_rows(
        [flat_topk_rows[2 * i] for i in range(n_pairs)], FINAL_TOPK_K)
    topk_false = _stack_topk_rows(
        [flat_topk_rows[2 * i + 1] for i in range(n_pairs)], FINAL_TOPK_K)
    if lenses:
        lens_rows_out[:] = [
            [rows[row_to_unique[2 * i]] for i in range(n_pairs)]
            for rows in uniq_lens_rows
        ]

    result: dict[int, PairedActivations] = {}
    for L in layers:
        flat_acts = flat_acts_by_layer[L]
        true_acts = [flat_acts[2 * pair_idx] for pair_idx in range(n_pairs)]
        false_acts = [flat_acts[2 * pair_idx + 1] for pair_idx in range(n_pairs)]
        result[L] = PairedActivations(
            acts_true=torch.stack(true_acts),
            acts_false=torch.stack(false_acts),
            layer=L,
            model_id=cfg.model_id,
            answer_turn=cfg.answer_turn,
            probed_position=cfg.probed_position,
            ft_model_name=cfg.ft_model_name,
            predict_logits_true=torch.stack(true_logits) if extract_predict_logits else None,
            predict_logits_false=torch.stack(false_logits) if extract_predict_logits else None,
            tokens_true=true_tokens if extract_predict_logits else None,
            tokens_false=false_tokens if extract_predict_logits else None,
            final_topk_true=topk_true,
            final_topk_false=topk_false,
        )
    return result


@torch.no_grad()
def extract_multiposition_activations_multilayer(
    model,
    tokenizer,
    pairs: list[ContrastPair],
    cfg: ExperimentConfig = DEFAULT,
    *,
    layers: list[int],
    regions: list[str],
    show_progress: bool = True,
    batch_size: int = 1,
    shared_prefix: bool = True,
    rendered: list[tuple[RenderedPrompt, RenderedPrompt]] | None = None,
    lenses: list | None = None,
    lens_rows_out: list | None = None,
) -> dict[int, MultiPositionActivations]:
    """Read each example at EVERY token position matched by ``regions``.

    ``rendered`` (from :func:`render_only`) supplies the prompts, exactly as in
    :func:`extract_paired_activations_multilayer`: this path forwards one
    prompt per example, so it takes each pair's TRUE variant — which on the
    single-input path this function requires is byte-identical to the false one.

    The multi-position counterpart of
    :func:`extract_paired_activations_multilayer`, for the single-input
    (non-contrastive) path: each pair renders to ONE prompt (its two answer
    suffixes are blank), :mod:`prompt_regions` resolves ``regions`` within that
    prompt, and the residual stream is read at every matched position instead of
    only the last. One forward pass per prompt still, reading all ``layers`` at
    once — probing P positions costs no extra compute, only the gather.

    Returns one :class:`MultiPositionActivations` per layer, with the rows of all
    examples concatenated (see that class for the index arrays). Rendering,
    tokenization, region resolution and the forward pass are all deduplicated by
    rendered text, exactly as the paired path does.

    ``shared_prefix`` (default on, HF backend only) batches prompts that share a
    long token prefix together and forwards that prefix once — see
    :mod:`prefix_batching`. A group's shared prefix is always clamped to stop
    before the earliest position anyone in it is probed at, so it never removes
    a position this function has to read; set it False to reproduce the
    pre-existing contiguous batching exactly.

    Raises if a pair carries distinct answer suffixes (this path has no contrast
    to render), or if ``prefix_messages``-style global KV-cache prefixes would be
    needed — dialogs: sources carry their own per-pair context, which is the only
    configuration this is used in.
    ``lenses`` (HF backend only) decodes every prompt's final token through
    each lens in the same forward passes — see
    :func:`_batched_last_token_activations`. ``lens_rows_out`` (required with
    it) is filled with one list per lens of one :class:`LensReadoutRow` per
    example, in ``pairs`` order.
    """
    from prompt_regions import (
        RegionContext, build_region_context, build_region_token_positions,
    )

    if not layers:
        raise ValueError("layers must be a non-empty list of block indices")
    if not regions:
        raise ValueError("regions must be a non-empty list of region names")
    if lenses and lens_rows_out is None:
        raise ValueError("lenses needs a lens_rows_out list to write into.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be ≥1, got {batch_size}")

    offenders = [
        i for i, p in enumerate(pairs) if p.true_answer != p.false_answer
    ]
    if offenders:
        raise ValueError(
            f"multi-position extraction renders one prompt per example, but "
            f"{len(offenders)} pair(s) carry differing true/false answer "
            f"suffixes (first at index {offenders[0]}, "
            f"{pairs[offenders[0]].true_answer!r} vs "
            f"{pairs[offenders[0]].false_answer!r}). It is only valid on the "
            "single-input path, where both are blank."
        )

    # 1) One prompt per example. Both answers are identical here (checked
    #    above), so a pair's true and false renders are byte-identical and
    #    taking the true one loses nothing — which is what lets this path share
    #    the caller's single `rendered` with the contrastive path instead of
    #    running a renderer of its own.
    if rendered is None:
        rendered = render_only(tokenizer, pairs, cfg)
    _check_rendered_len(rendered, pairs)
    rendered_prompts = [true_p for true_p, _false_p in rendered]

    # 2) Region context: the tokenizer-derived turn openers are the same for
    #    every prompt OF ONE SEAT, so derive them once per seat (each derivation
    #    renders a chat template). The asker_* regions end at the opener of the
    #    turn that answers the question, and which role that is depends on
    #    which seat asked (ContrastPair.flip_roles: user asks on an ordinary
    #    pair, assistant on a flipped one) — so a run holding both orientations
    #    gets one context per seat, picked per pair below. The per-example
    #    statement / claim texts vary, so those are filled in per prompt.
    base_ctx = build_region_context(
        tokenizer, list(regions),
        statement=pairs[0].statement,
        truth_claim=pairs[0].truth_claim,
        enable_thinking=cfg.enable_thinking,
        question_role="user",
    )
    ctx_by_seat: dict[bool, RegionContext] = {False: base_ctx}
    if any(p.flip_roles for p in pairs):
        ctx_by_seat[True] = build_region_context(
            tokenizer, list(regions),
            statement=pairs[0].statement,
            truth_claim=pairs[0].truth_claim,
            enable_thinking=cfg.enable_thinking,
            assistant_gen_prefix=base_ctx.assistant_gen_prefix,
            question_role="assistant",
        )

    # 3) Dedupe by rendered text. Identical text implies the identical statement
    #    and claim (both are substituted into it), so the region resolution and
    #    the forward pass are shared safely.
    unique_tokens: list[torch.Tensor] = []
    unique_positions: list[list[int]] = []
    unique_regions: list[list[str]] = []
    unique_token_strs: list[list[str]] = []
    unique_seq_len: list[int] = []
    row_to_unique: list[int] = []
    _text_to_unique: dict[str, int] = {}
    for pair, rp in zip(pairs, rendered_prompts):
        u = _text_to_unique.get(rp.text)
        if u is None:
            enc = tokenizer(
                rp.text, add_special_tokens=False, return_offsets_mapping=True
            )
            tokens = tokenize_one(model, rp.text)
            # The TL backend prepends a BOS the offset mapping never sees; the
            # HF backend does not (see tokenize_one). Derive the shift rather
            # than assuming either.
            token_offset = int(tokens.shape[0]) - len(enc["offset_mapping"])
            ctx = replace(
                ctx_by_seat[bool(pair.flip_roles)],
                statement=pair.statement or "",
                truth_claim=pair.truth_claim,
            )
            try:
                found = build_region_token_positions(
                    tokenizer, rp.text, list(regions), ctx,
                    token_offset=token_offset,
                    offsets=enc["offset_mapping"],
                )
            except ValueError as exc:
                raise ValueError(
                    f"resolving probe regions {list(regions)} for pair "
                    f"{len(row_to_unique)} (source={pair.source_dataset!r}, "
                    f"variant={pair.truth_claim_variant!r}): {exc}"
                ) from exc
            u = len(unique_tokens)
            _text_to_unique[rp.text] = u
            unique_tokens.append(tokens)
            unique_positions.append([p for p, _ in found])
            unique_regions.append([r for _, r in found])
            unique_token_strs.append(
                [tokenizer.decode([int(tokens[p])]) for p, _ in found]
            )
            unique_seq_len.append(int(tokens.shape[0]))
        row_to_unique.append(u)

    n_unique = len(unique_tokens)
    n_pos = sorted({len(p) for p in unique_positions})
    n_rows = sum(len(unique_positions[u]) for u in row_to_unique)
    d_model = model_d_model(model)
    # Store what the model computed, in the dtype it computed it in — bf16 on
    # GPU, float32 on the CPU backend (see load_model). Upcasting bf16 here
    # would double tens of GB without recovering a single bit; consumers cast
    # per-fold at fit time, where the copy is one they were making anyway.
    store_dtype = next(model.parameters()).dtype
    itemsize = torch.empty((), dtype=store_dtype).element_size()
    # Probing P positions costs no extra forward compute but P× the activation
    # memory, and that is the failure mode of this feature: a run that fits
    # comfortably at one position per example can be tens of GB at thirty. Print
    # the bill BEFORE the forward passes so an infeasible run dies in the first
    # second rather than an hour in.
    est_gb = n_rows * d_model * itemsize * len(layers) / 1e9
    print(f"[acts] multi-position probe readout: regions={list(regions)}, "
          f"{n_unique} unique prompt(s), "
          f"{n_pos[0] if len(n_pos) == 1 else f'{n_pos[0]}–{n_pos[-1]}'} "
          f"position(s) per example → {n_rows} rows × {len(layers)} layer(s) "
          f"≈ {est_gb:.1f} GB of {store_dtype} activations (held in RAM, and "
          f"written to activations.pt only under --save_activations).")
    if est_gb > 8:
        print(f"[acts] WARNING: {est_gb:.1f} GB is large. Narrow the regions, "
              f"probe fewer layers, or reduce the number of statements if this "
              f"exhausts memory.")

    # 4) Row layout, decided up front. Each example's positions are contiguous
    #    and in position order, so an example is exactly one destination slice;
    #    a unique prompt shared by several examples has several destinations.
    #    Knowing the layout before the forward passes lets us allocate each
    #    layer's (n_rows, d_model) buffer ONCE and write gathered blocks
    #    straight into it — no list of ~n_unique small tensors, and no final
    #    torch.cat, which would transiently double a layer's footprint.
    dest_starts: list[list[int]] = [[] for _ in range(n_unique)]
    row_cursor = 0
    for u in row_to_unique:
        dest_starts[u].append(row_cursor)
        row_cursor += len(unique_positions[u])
    assert row_cursor == n_rows, (row_cursor, n_rows)

    acts_by_layer: dict[int, torch.Tensor] = {
        L: torch.empty((n_rows, d_model), dtype=store_dtype) for L in layers
    }

    # 5) Batched forward over the unique prompts, gathering the chosen positions
    #    and scattering them to every row block they belong to. The chunks come
    #    from :func:`prefix_batching.plan_chunks`, which groups prompts sharing
    #    a long token prefix so it is forwarded once into a KV cache and reused;
    #    it is handed ``unique_positions`` so a group's shared prefix always
    #    stops before the earliest position anyone probes. Under
    #    ``shared_prefix=False`` the plan is the original contiguous batching in
    #    the original order, with prefix_len=0 throughout.
    chunks = plan_chunks(
        unique_tokens, batch_size=batch_size,
        positions=unique_positions,
        enabled=shared_prefix and not _is_tl(model),
    )
    chunk_iter = chunks
    if show_progress:
        print(plan_summary(chunks, unique_tokens))
        chunk_iter = tqdm(
            chunks,
            desc=f"extracting multi-position activations (bs={batch_size})",
        )

    prefix_caches = _SharedPrefixCache(model)
    uniq_topk_rows: list = [None] * n_unique
    uniq_lens_rows: list = [[None] * n_unique for _ in (lenses or [])]
    for chunk in chunk_iter:
        # Usually one pass per chunk; more when the prefix cache had to be
        # expanded a few rows at a time (see _SharedPrefixCache.subchunks).
        for indices, prefix_len, prefix_cache in prefix_caches.subchunks(
                chunk, unique_tokens):
            chunk_lens: list = []
            acts_by_row, _, chunk_topk = _batched_last_token_activations(
                model, [unique_tokens[u] for u in indices], layers,
                positions_list=[unique_positions[u] for u in indices],
                prefix_len=prefix_len, prefix_cache=prefix_cache,
                lenses=lenses, lens_out=chunk_lens,
            )
            for k, rows in enumerate(chunk_lens):
                for j, u in enumerate(indices):
                    uniq_lens_rows[k][u] = rows[j]
            # Per unique PROMPT, like the activations — the top-K is a property
            # of the prompt's final token, not of the probed positions in it.
            chunk_topk_rows = (_split_topk_rows(chunk_topk)
                               or [None] * len(indices))
            for j, u in enumerate(indices):
                uniq_topk_rows[u] = chunk_topk_rows[j]
            for L in layers:
                dest = acts_by_layer[L]
                for j, block in enumerate(acts_by_row[L]):
                    for start in dest_starts[indices[j]]:
                        dest[start:start + block.shape[0]] = block
            del acts_by_row

    # 6) The per-row index arrays, in the same order the rows were written.
    example_idx: list[int] = []
    offsets_from_end: list[int] = []
    row_regions: list[str] = []
    row_token_strs: list[str] = []
    per_example: list[int] = []
    for i, u in enumerate(row_to_unique):
        last = unique_seq_len[u] - 1
        per_example.append(len(unique_positions[u]))
        for pos, region, tok_str in zip(
            unique_positions[u], unique_regions[u], unique_token_strs[u]
        ):
            example_idx.append(i)
            offsets_from_end.append(pos - last)
            row_regions.append(region)
            row_token_strs.append(tok_str)

    # One prompt per example on this path, so the fan-out is example-wise.
    final_topk = _stack_topk_rows(
        [uniq_topk_rows[u] for u in row_to_unique], FINAL_TOPK_K)
    if lenses:
        lens_rows_out[:] = [[rows[u] for u in row_to_unique]
                            for rows in uniq_lens_rows]

    example_idx_t = torch.tensor(example_idx, dtype=torch.long)
    offsets_t = torch.tensor(offsets_from_end, dtype=torch.long)
    per_example_t = torch.tensor(per_example, dtype=torch.long)

    result: dict[int, MultiPositionActivations] = {}
    for L in layers:
        result[L] = MultiPositionActivations(
            acts=acts_by_layer[L],
            example_idx=example_idx_t,
            offset_from_end=offsets_t,
            region=row_regions,
            token_str=row_token_strs,
            positions_per_example=per_example_t,
            layer=L,
            model_id=cfg.model_id,
            regions_requested=tuple(regions),
            ft_model_name=cfg.ft_model_name,
            final_topk=final_topk,
        )
    return result


def render_only(
    tokenizer,
    pairs: list[ContrastPair],
    cfg: ExperimentConfig = DEFAULT,
    *,
    prefix_messages: list[dict] | None = None,
) -> list[tuple[RenderedPrompt, RenderedPrompt]]:
    """Render all pairs without running the model.

    THE rendering entry point for a probing run. Every consumer of a run's
    prompt text — the n_ctx sizing, the activation-cache key, the config
    record, the ``training_inputs_*.json`` dump and the forward pass itself —
    is meant to take its text from ONE call to this function, threaded through
    as the ``rendered=`` argument the functions below accept. That is what
    makes the dumped text the fed text by construction rather than by
    convention: there is a single render, so a change to the renderer cannot
    move one consumer without moving all of them.

    Only the tokenizer is needed, not the model, so a run can render (and dump
    its inputs for inspection) before paying for the model load.
    """
    return [
        render_pair(tokenizer, p, cfg, prefix_messages=prefix_messages)
        for p in pairs
    ]


@torch.no_grad()
def _extract_paired_activations_with_prefix(
    model,
    tokenizer,
    pairs: list[ContrastPair],
    cfg: ExperimentConfig,
    prefix_messages: list[dict],
    *,
    layers: list[int],
    show_progress: bool = True,
    extract_predict_logits: bool = False,
    batch_size: int = 1,
    rendered: list[tuple[RenderedPrompt, RenderedPrompt]] | None = None,
) -> dict[int, PairedActivations]:
    """KV-cache implementation behind ``extract_paired_activations_multilayer(..., prefix_messages=…)``.

    Renders the in-context prefix once, forwards it through the model with a
    :class:`HookedTransformerKeyValueCache`, freezes the cache, and reuses it
    for every per-pair forward pass. Supports ``extract_predict_logits`` by
    pulling the predict-final-token logits out of the suffix forward and
    returning the *full* (prefix + suffix) token sequence so downstream code
    (e.g. ``test_probes.py``'s ``--get_logprobs_contrasting``) can do
    prefix-equality checks across each contrasting pair.

    With ``batch_size > 1``, the KV cache is built with
    ``batch_size=batch_size`` (the prefix is forwarded once across all slots
    in parallel) and each batch of up to ``batch_size`` suffixes is right-
    padded and forwarded together. The final partial batch gets its own
    smaller cache so we don't have to invent dummy rows. Use
    :func:`adjust_batch_size_for_prefix` upstream to clamp ``batch_size``
    against very long prefixes before getting here.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be ≥1, got {batch_size}")

    try:
        from transformer_lens import HookedTransformerKeyValueCache
    except ImportError:
        from transformer_lens import TransformerLensKeyValueCache as HookedTransformerKeyValueCache

    # 1) Render and tokenize the in-context prefix once.
    prefix_text = render_prefix(tokenizer, prefix_messages, cfg)
    prefix_tokens = model.to_tokens(prefix_text, prepend_bos=True, truncate=False)  # (1, prefix_len)
    prefix_len = int(prefix_tokens.shape[1])
    device = prefix_tokens.device

    # Allocating the KV cache uses model.cfg.n_ctx slots, so the prefix must
    # comfortably fit — with headroom for the per-pair suffix (user turn +
    # generation prompt + answer). Fail loudly here rather than later with
    # opaque positional-embedding errors.
    suffix_headroom = 64
    if prefix_len + suffix_headroom > model.cfg.n_ctx:
        raise RuntimeError(
            f"Rendered prefix is {prefix_len} tokens but model.cfg.n_ctx="
            f"{model.cfg.n_ctx}; need ≥{suffix_headroom} tokens of headroom "
            "for the per-pair suffix. Reload the model with a larger n_ctx, "
            "shorten the in-context dialog, or shorten the system prompt."
        )

    def _make_prefix_cache(B: int):
        """Init a frozen, prefix-populated KV cache for batch_size=B."""
        kv = HookedTransformerKeyValueCache.init_cache(
            model.cfg, device, batch_size=B,
        )
        # Expand the (1, prefix_len) prefix tokens to (B, prefix_len) so every
        # batch slot gets the same prefix populated in one pass. This duplicates
        # the prefix compute B-fold but it's a one-time cost amortized over
        # many pair forwards.
        expanded = prefix_tokens.expand(B, -1).contiguous() if B > 1 else prefix_tokens
        model.forward(expanded, return_type=None, past_kv_cache=kv)
        kv.freeze()
        return kv

    # 2) Build the primary KV cache (sized for full batches).
    main_kv = _make_prefix_cache(batch_size)
    print(f"[in-context] populated KV cache from {prefix_len} prefix tokens "
          f"(device={device}, batch_size={batch_size})")

    # 3) Render every per-pair prompt and tokenize once. Validate prefix
    #    equality on every full-prompt tokenization (so we don't reuse the
    #    cached KV against a divergent prefix), then strip the prefix to get
    #    the suffix tokens that go to the batched forward.
    n_pairs = len(pairs)
    rendered_pairs = (
        render_only(tokenizer, pairs, cfg, prefix_messages=prefix_messages)
        if rendered is None else rendered
    )
    _check_rendered_len(rendered_pairs, pairs)
    flat_full_tokens: list[torch.Tensor] = []   # full (prefix + suffix), CPU
    flat_suffix_tokens: list[torch.Tensor] = [] # suffix only, CPU
    for true_p, false_p in rendered_pairs:
        for rp in (true_p, false_p):
            full_tokens = model.to_tokens(rp.text, prepend_bos=True, truncate=False)
            if full_tokens.shape[1] <= prefix_len:
                raise RuntimeError(
                    "Per-pair full prompt tokenized to "
                    f"{full_tokens.shape[1]} tokens, which is ≤ the prefix "
                    f"length ({prefix_len}); there is no suffix to forward. "
                    "This usually means `model.to_tokens` truncated the "
                    f"prompt to model.cfg.n_ctx={model.cfg.n_ctx}. Reload the "
                    "model with a larger n_ctx, or shorten the in-context "
                    "dialog / system prompt."
                )
            if not torch.equal(full_tokens[0, :prefix_len], prefix_tokens[0]):
                diverge = 0
                while (diverge < prefix_len and
                       full_tokens[0, diverge].item() == prefix_tokens[0, diverge].item()):
                    diverge += 1
                ctx_lo = max(0, diverge - 4)
                pref_ctx = prefix_tokens[0, ctx_lo:diverge + 4].tolist()
                full_ctx = full_tokens[0, ctx_lo:diverge + 4].tolist()
                pref_decoded = tokenizer.decode(pref_ctx)
                full_decoded = tokenizer.decode(full_ctx)
                raise RuntimeError(
                    "Per-pair tokenization does not begin with the in-context "
                    "prefix tokens; cannot reuse cached KV.\n"
                    f"  prefix_len={prefix_len}, full_len={full_tokens.shape[1]}, "
                    f"diverged at token index {diverge}.\n"
                    f"  prefix tokens [{ctx_lo}:{diverge + 4}] = {pref_ctx}\n"
                    f"  full   tokens [{ctx_lo}:{diverge + 4}] = {full_ctx}\n"
                    f"  prefix decoded: {pref_decoded!r}\n"
                    f"  full   decoded: {full_decoded!r}"
                )
            full_cpu = full_tokens[0].detach().to("cpu")
            flat_full_tokens.append(full_cpu)
            flat_suffix_tokens.append(full_cpu[prefix_len:])

    # 4) Batched suffix forwards. The final chunk may be smaller than
    #    batch_size; we build a one-off smaller cache for it so we don't have
    #    to pad with dummy rows. (The cost is one extra prefix forward, which
    #    is fine compared to wasting a slot of activation memory.)
    n_total = len(flat_suffix_tokens)
    n_chunks = (n_total + batch_size - 1) // batch_size
    chunk_iter = range(n_chunks)
    if show_progress:
        chunk_iter = tqdm(chunk_iter, desc=f"extracting activations (bs={batch_size})")

    flat_acts_by_layer: dict[int, list[torch.Tensor]] = {L: [] for L in layers}
    flat_logits: list[torch.Tensor] = []
    flat_topk_rows: list = []
    tail_kv = None
    tail_kv_size = 0
    for chunk_idx in chunk_iter:
        lo = chunk_idx * batch_size
        hi = min(lo + batch_size, n_total)
        chunk_tokens = flat_suffix_tokens[lo:hi]
        chunk_B = hi - lo
        if chunk_B == batch_size:
            kv = main_kv
        else:
            # Lazily build a smaller cache for the tail. n_total isn't
            # divisible by batch_size at most once per call, so this branch
            # fires at most once.
            if tail_kv is None or tail_kv_size != chunk_B:
                tail_kv = _make_prefix_cache(chunk_B)
                tail_kv_size = chunk_B
            kv = tail_kv
        try:
            acts_by_layer, pred_logits, chunk_topk = _batched_last_token_activations(
                model, chunk_tokens, layers,
                past_kv_cache=kv,
                return_predict_logits=extract_predict_logits,
            )
        except RuntimeError as e:
            # Map the helper's generic "row has <2 tokens" message into the
            # caller-facing one that mentions the prefix-strip semantics, so
            # users see the same actionable hint as on the unbatched path.
            if "predict-final-token logits" in str(e):
                bad_lens = [int(t.shape[0]) for t in chunk_tokens]
                raise RuntimeError(
                    f"suffix has {min(bad_lens)} token(s) after dropping the "
                    f"{prefix_len}-token prefix; need ≥2 to read the "
                    "predict-final-token logits within the suffix. Use a "
                    "longer rendered prompt (the chat template should add "
                    "the new user turn + generation prompt before the "
                    "answer) or disable extract_predict_logits."
                ) from e
            raise
        for L in layers:
            acts = acts_by_layer[L]
            for i in range(chunk_B):
                flat_acts_by_layer[L].append(acts[i])
        if extract_predict_logits:
            for i in range(chunk_B):
                flat_logits.append(pred_logits[i])
        # The suffix forward ends at the same final prompt token the no-prefix
        # path ends at, so the top-K means the same thing here.
        flat_topk_rows.extend(_split_topk_rows(chunk_topk) or [None] * chunk_B)

    # 5) De-interleave back into true / false lists. predict-logits and the
    #    full token sequences are layer-independent, so build them once and
    #    attach to every layer's result.
    true_logits: list[torch.Tensor] = []
    false_logits: list[torch.Tensor] = []
    true_tokens: list[torch.Tensor] = []
    false_tokens: list[torch.Tensor] = []
    if extract_predict_logits:
        for pair_idx in range(n_pairs):
            true_logits.append(flat_logits[2 * pair_idx])
            false_logits.append(flat_logits[2 * pair_idx + 1])
            # Return the *full* (prefix + suffix) token sequence so the caller
            # can compare across pairs as if no caching had happened.
            true_tokens.append(flat_full_tokens[2 * pair_idx])
            false_tokens.append(flat_full_tokens[2 * pair_idx + 1])
    topk_true = _stack_topk_rows(
        [flat_topk_rows[2 * i] for i in range(n_pairs)], FINAL_TOPK_K)
    topk_false = _stack_topk_rows(
        [flat_topk_rows[2 * i + 1] for i in range(n_pairs)], FINAL_TOPK_K)

    result: dict[int, PairedActivations] = {}
    for L in layers:
        flat_acts = flat_acts_by_layer[L]
        true_acts = [flat_acts[2 * pair_idx] for pair_idx in range(n_pairs)]
        false_acts = [flat_acts[2 * pair_idx + 1] for pair_idx in range(n_pairs)]
        result[L] = PairedActivations(
            acts_true=torch.stack(true_acts),
            acts_false=torch.stack(false_acts),
            layer=L,
            model_id=cfg.model_id,
            answer_turn=cfg.answer_turn,
            probed_position=cfg.probed_position,
            ft_model_name=cfg.ft_model_name,
            predict_logits_true=torch.stack(true_logits) if extract_predict_logits else None,
            predict_logits_false=torch.stack(false_logits) if extract_predict_logits else None,
            tokens_true=true_tokens if extract_predict_logits else None,
            tokens_false=false_tokens if extract_predict_logits else None,
            final_topk_true=topk_true,
            final_topk_false=topk_false,
        )
    return result
