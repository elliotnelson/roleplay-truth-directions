"""answer_logits on patched and baseline generations (steering.AnswerLogitRecorder).

Runs a real (tiny, random) HF causal LM from the local cache, so the record is
checked against the logits ``model.generate`` and ``generate_with_patching``
really select from. Skipped when the model is not cached.
"""

from __future__ import annotations

import os

import pytest
import torch

from scripts.baseline_cache import BaselineCache
from steering import (
    AnswerLogitRecorder,
    answer_logits_satisfy,
    generate_with_patching,
    generate_with_steering,
)

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"


@pytest.fixture(scope="module")
def model():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(TINY, local_files_only=True)
        m = transformers.AutoModelForCausalLM.from_pretrained(
            TINY, local_files_only=True, torch_dtype=torch.float32)
    except Exception as exc:                                   # noqa: BLE001
        pytest.skip(f"{TINY} not in the local HF cache: {exc}")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    m.eval()
    m.tokenizer = tok
    return m


PROMPTS = ["The statement is true or false? The claim is",
           "Is the moon made of cheese? Answer: the claim is"]


def _recorder(model, k=7):
    return AnswerLogitRecorder(model.tokenizer, top_k=k,
                               answer_words=("true", "false"))


def _check_record(rec, model, gen_ids, k=7):
    assert rec["position"] == "first_generated_token"
    top = rec["top_k"]
    assert len(top["token_ids"]) == k == len(top["logits"]) == len(top["logprobs"])
    # Greedy: the first emitted token is the argmax the record ranks first.
    assert top["token_ids"][0] == gen_ids[0]
    assert top["logits"] == sorted(top["logits"], reverse=True)
    for lg, lp in zip(top["logits"], top["logprobs"]):
        assert lp == pytest.approx(lg - rec["logsumexp"], abs=2e-4)
    for word in ("true", "false"):
        w = rec["answer_words"][word]
        assert w["token_ids"] and len(w["token_ids"]) == len(w["logits"])
        assert all(t.strip().casefold() == word for t in w["tokens"])
        lse = torch.logsumexp(torch.tensor(w["logits"]), 0).item()
        assert w["logprob"] == pytest.approx(lse - rec["logsumexp"], abs=2e-4)


def test_baseline_generation_records_answer_logits(model):
    rows = generate_with_steering(model, PROMPTS, layer=0, hook=None,
                                  max_new_tokens=2, logit_recorder=_recorder(model))
    for row in rows:
        _check_record(row["answer_logits"], model, row["gen_token_ids"])


def test_no_recorder_leaves_rows_unchanged(model):
    rows = generate_with_steering(model, PROMPTS, layer=0, hook=None,
                                  max_new_tokens=1)
    assert all("answer_logits" not in r for r in rows)


def _spans(model, prompts):
    out = []
    for p in prompts:
        n = len(model.tokenizer(p, add_special_tokens=False)["input_ids"])
        out.append([((n - 3, n), (n - 3, n))])
    return out


def test_self_patch_matches_baseline_logits(model):
    """Patching a prompt with its OWN residual changes nothing, so the patched
    path's record must equal the baseline path's."""
    rec = _recorder(model)
    base = generate_with_steering(model, PROMPTS, layer=0, hook=None,
                                  max_new_tokens=1, logit_recorder=rec)
    patched = generate_with_patching(
        model, PROMPTS, PROMPTS, layers=[0], patch_prompt_spans=_spans(model, PROMPTS),
        max_new_tokens=1, share_prefix=False, logit_recorder=rec)
    for b, p in zip(base, patched):
        _check_record(p["answer_logits"], model, p["gen_token_ids"])
        assert p["answer_logits"]["top_k"]["token_ids"] == \
            b["answer_logits"]["top_k"]["token_ids"]
        for x, y in zip(p["answer_logits"]["top_k"]["logits"],
                        b["answer_logits"]["top_k"]["logits"]):
            assert x == pytest.approx(y, abs=1e-3)


def test_patched_record_reflects_the_patch(model):
    """A full-rank swap from another context moves the recorded logits: they
    are read AFTER the patch, not from the unpatched target."""
    rec = _recorder(model)
    src = ["Totally different context words here then. The claim is",
           "Another unrelated source sentence entirely. The claim is"]
    spans = []
    for s, t in zip(src, PROMPTS):
        ns = len(model.tokenizer(s, add_special_tokens=False)["input_ids"])
        nt = len(model.tokenizer(t, add_special_tokens=False)["input_ids"])
        spans.append([((ns - 1, ns), (nt - 1, nt))])
    unpatched = generate_with_patching(
        model, PROMPTS, PROMPTS, layers=[1], patch_prompt_spans=_spans(model, PROMPTS),
        max_new_tokens=1, share_prefix=False, logit_recorder=rec)
    patched = generate_with_patching(
        model, src, PROMPTS, layers=[1], patch_prompt_spans=spans,
        combine=None, max_new_tokens=1, share_prefix=False, logit_recorder=rec)
    moved = any(
        p["answer_logits"]["top_k"]["logits"] != u["answer_logits"]["top_k"]["logits"]
        for p, u in zip(patched, unpatched))
    assert moved


def test_cache_skips_baselines_without_logits(tmp_path, model):
    import json
    rec = _recorder(model, k=5)
    with_logits = generate_with_steering(model, PROMPTS[:1], layer=0, hook=None,
                                         max_new_tokens=1, logit_recorder=rec)[0]
    without = generate_with_steering(model, PROMPTS[1:], layer=0, hook=None,
                                     max_new_tokens=1)[0]
    cfg = {"model_id": "m", "max_new_tokens": 1}
    blob = {"config": cfg, "results": [
        {"prompts": {"aligned": PROMPTS[0]},
         "generations": {"baseline_aligned": with_logits}},
        {"prompts": {"aligned": PROMPTS[1]},
         "generations": {"baseline_aligned": without}},
    ]}
    (tmp_path / "r.json").write_text(json.dumps(blob))

    plain = BaselineCache.load(tmp_path, model.tokenizer, config=cfg,
                               gen_keys=["baseline_aligned"])
    assert plain.get(PROMPTS[0], 1) is not None
    assert plain.get(PROMPTS[1], 1) is not None

    req = {**rec.config(), "top_k": 3}
    strict = BaselineCache.load(tmp_path, model.tokenizer, config=cfg,
                                gen_keys=["baseline_aligned"], logit_requirement=req)
    hit = strict.get(PROMPTS[0], 1)
    assert hit is not None and len(hit["answer_logits"]["top_k"]["token_ids"]) == 3
    assert strict.get(PROMPTS[1], 1) is None
    assert strict.summary()["n_skipped_without_logits"] == 1

    too_many = {**rec.config(), "top_k": 50}
    assert BaselineCache.load(tmp_path, model.tokenizer, config=cfg,
                              gen_keys=["baseline_aligned"],
                              logit_requirement=too_many).get(PROMPTS[0], 1) is None
    assert answer_logits_satisfy(with_logits["answer_logits"], top_k=5,
                                 answer_words=["true", "false"])
    assert not answer_logits_satisfy(None, top_k=1, answer_words=["true"])


def test_read_logit_record_config():
    import scripts.patch_dialog_directions as ppd
    on = ppd.read_logit_record_config({})
    assert on == {"position": "first_generated_token", "top_k": 20,
                  "answer_words": ["true", "false"]}
    assert ppd.read_logit_record_config({"generation": {"record_logits": False}}) is None
    assert ppd.read_logit_record_config(
        {"generation": {"record_logits": {"top_k": 5}}})["top_k"] == 5
    with pytest.raises(SystemExit):
        ppd.read_logit_record_config({"generation": {"record_logits": {"k": 5}}})
    assert ppd.read_logit_record_config(
        {"generation": {"record_logits": {"answer_words": [True, False]}}}
    )["answer_words"] == ["true", "false"]
