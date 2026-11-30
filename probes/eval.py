"""Shared evaluation primitives for the LR probe.

Two scripts call into this module:

* ``scripts/learn_probes.py`` — after fitting an LR probe, runs the same
  evaluation over the run's held-out fold so the JSON it writes is
  schema-identical to ``scripts/test_probes.py``'s output.

* ``scripts/test_probes.py`` — the standalone "score an existing probe on a
  test set" tool. Builds a :class:`TestSet` from disk (cached activations or
  a fresh prompts JSON) and calls :func:`evaluate_lr_core` on it.

Anything specific to *loading* probes/activations off disk lives in
``scripts/test_probes.py``. This module knows only about scoring a
direction+bias against an in-memory :class:`TestSet`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class TestSet:
    """A contrastive test set: paired activations plus per-pair identifiers.

    To plug in a different test set, build a ``TestSet`` from any source
    (alternative dataset, fresh activations from a different model run, etc.)
    and pass it to ``evaluate_lr_core`` / ``evaluate_eigenvectors``. Keep
    ``pair_info`` rich enough that you can identify each prompt downstream.
    """
    acts_pos: torch.Tensor          # (n, d_model) — "true"/positive activations
    acts_neg: torch.Tensor          # (n, d_model) — "false"/negative activations
    pair_info: list[dict]           # length n; per-pair identifiers
    source: str                     # description recorded in the output config
    extra: dict = field(default_factory=dict)  # any source-specific metadata


def compute_projection_stats(
    acts_pos: torch.Tensor | np.ndarray,
    acts_neg: torch.Tensor | np.ndarray,
    direction: torch.Tensor | np.ndarray,
    bias: float,
) -> dict:
    """Per-class summary of where activations land along an LR probe direction.

    These are the minimal sufficient statistics for the (assumed roughly
    Gaussian) distribution of the probe *score* ``s = direction · x + bias``
    within each class, plus the empirical mean predicted probability. They are
    cheap (a handful of scalars per class) and are saved into ``lr.pt`` by
    ``scripts/learn_probes.py`` so downstream tools (e.g. activation steering)
    can pick an empirically-anchored clamp target — the class-mean score —
    rather than extrapolating a target purely from the probe weights.

    Returns ``{"positive": {...}, "negative": {...}}`` where each block holds:

    * ``score_mean`` — mean of ``s`` over that class (the natural default
      clamp target; clamping the score to this value reproduces the class's
      central probe readout).
    * ``score_var`` — variance of ``s`` (lets callers warn when an explicit
      target sits many sigma outside what the probe actually saw).
    * ``prob_mean`` — mean of ``sigmoid(s)`` over the class (the readable
      "this class reads ~93% positive" number; note ``sigmoid(score_mean)``
      differs from this by Jensen's inequality, so both are reported).
    * ``n`` — number of examples the stats were computed over.

    ``acts_pos`` / ``acts_neg`` should be the activations the probe was *fit*
    on (i.e. the train fold) so the target is grounded in training conditions.

    A caller that has already scored those rows should use
    :func:`projection_stats_from_scores` instead — the stats depend on the
    activations only through their scores, and on a multi-position fold
    re-scoring means re-gathering and re-upcasting several GB.
    """
    if isinstance(direction, torch.Tensor):
        direction_np = direction.detach().cpu().numpy().astype(np.float64)
    else:
        direction_np = np.asarray(direction, dtype=np.float64)
    bias = float(bias)

    def _score(acts) -> np.ndarray:
        # Chunked so a multi-position train fold isn't upcast to float64 whole
        # (same scores; see scores_chunked). as_tensor is a view for float32
        # numpy input, so nothing is copied on the way in.
        return scores_chunked(
            acts.detach().cpu() if isinstance(acts, torch.Tensor)
            else torch.as_tensor(np.asarray(acts)),
            direction_np, bias,
        )

    return projection_stats_from_scores(_score(acts_pos), _score(acts_neg))


def projection_stats_from_scores(
    score_pos: np.ndarray, score_neg: np.ndarray
) -> dict:
    """:func:`compute_projection_stats` from already-computed probe scores.

    Same return shape; see that function for what each field means.
    """
    def _stats(score: np.ndarray) -> dict:
        prob = 1.0 / (1.0 + np.exp(-score))
        return {
            "score_mean": float(score.mean()),
            "score_var": float(score.var()),
            "prob_mean": float(prob.mean()),
            "n": int(score.shape[0]),
        }

    return {"positive": _stats(score_pos), "negative": _stats(score_neg)}


def _bce_from_logit(score: np.ndarray, label: float) -> np.ndarray:
    """Numerically stable BCE: -log(sigmoid(s)) for label=1, -log(1-sigmoid(s)) for label=0."""
    if label == 1.0:
        return np.logaddexp(0.0, -score)
    if label == 0.0:
        return np.logaddexp(0.0, score)
    raise ValueError(f"Expected binary label, got {label}")


def evaluate_lr_core(
    direction: torch.Tensor | np.ndarray,
    bias: float,
    test_set: TestSet,
    saved_train_acc: float | None = None,
    saved_test_acc: float | None = None,
) -> dict:
    """Score an LR probe (given its direction + bias) on ``test_set``.

    This is the in-memory core that ``test_probes.evaluate_lr`` (disk path)
    and ``learn_probes`` (in-process, post-fit) both call so the JSON payload
    is identical regardless of where the probe was loaded from.
    ``saved_train_acc`` / ``saved_test_acc`` are echoed verbatim into the
    summary for traceability.

    Returns a dict with ``summary`` (avg test loss over positives, negatives,
    and overall, plus accuracy) followed by ``results`` (per-pair predictions).
    """
    if isinstance(direction, torch.Tensor):
        direction_np = direction.detach().cpu().numpy().astype(np.float64)
    else:
        direction_np = np.asarray(direction, dtype=np.float64)
    bias = float(bias)

    pos = test_set.acts_pos.cpu().numpy().astype(np.float64)
    neg = test_set.acts_neg.cpu().numpy().astype(np.float64)
    proj_pos = pos @ direction_np           # raw direction · activation (no bias)
    proj_neg = neg @ direction_np
    score_pos = proj_pos + bias             # logit
    score_neg = proj_neg + bias
    prob_pos = 1.0 / (1.0 + np.exp(-score_pos))
    prob_neg = 1.0 / (1.0 + np.exp(-score_neg))
    loss_pos = _bce_from_logit(score_pos, 1.0)
    loss_neg = _bce_from_logit(score_neg, 0.0)

    n = len(test_set.pair_info)
    pos_correct = (score_pos > 0)
    neg_correct = (score_neg <= 0)
    accuracy = float((pos_correct.sum() + neg_correct.sum()) / (2 * n))

    summary = {
        "n_test_pairs": int(n),
        "test_loss_positive_avg": float(loss_pos.mean()),
        "test_loss_negative_avg": float(loss_neg.mean()),
        "test_loss_overall_avg": float(0.5 * (loss_pos.mean() + loss_neg.mean())),
        "test_accuracy": accuracy,
        "saved_train_acc": float(saved_train_acc) if saved_train_acc is not None else float("nan"),
        "saved_test_acc": float(saved_test_acc) if saved_test_acc is not None else float("nan"),
    }

    # Per-dataset test breakdown when pair_info carries source_dataset (set by
    # learn_probes.py's _build_default_test_set and test_probes.load_default_test_set).
    # Only emitted when there's something to break down — single-source runs
    # would just duplicate the overall numbers.
    sources = [info.get("source_dataset") for info in test_set.pair_info]
    distinct = {s for s in sources if s}
    if len(distinct) > 1:
        per_dataset_test: dict[str, dict] = {}
        for src in sorted(distinct):
            mask = np.array([s == src for s in sources], dtype=bool)
            m_n = int(mask.sum())
            m_pos_correct = int(pos_correct[mask].sum())
            m_neg_correct = int(neg_correct[mask].sum())
            m_loss_pos = float(loss_pos[mask].mean())
            m_loss_neg = float(loss_neg[mask].mean())
            per_dataset_test[src] = {
                "n_test_pairs": m_n,
                "n_pos_correct": m_pos_correct,
                "n_neg_correct": m_neg_correct,
                "test_accuracy": float((m_pos_correct + m_neg_correct) / (2 * m_n)),
                "test_loss_positive_avg": m_loss_pos,
                "test_loss_negative_avg": m_loss_neg,
                "test_loss_overall_avg": float(0.5 * (m_loss_pos + m_loss_neg)),
            }
        summary["per_dataset_test"] = per_dataset_test

    results = []
    for k, info in enumerate(test_set.pair_info):
        results.append({
            **info,
            "projection_positive": float(proj_pos[k]),   # direction · activation
            "projection_negative": float(proj_neg[k]),
            "score_positive": float(score_pos[k]),       # = projection + bias (logit)
            "score_negative": float(score_neg[k]),
            "prob_positive": float(prob_pos[k]),
            "prob_negative": float(prob_neg[k]),
            "loss_positive": float(loss_pos[k]),
            "loss_negative": float(loss_neg[k]),
            "positive_correct": bool(pos_correct[k]),
            "negative_correct": bool(neg_correct[k]),
        })
    return {"summary": summary, "results": results}


def _grouped_single(
    correct: np.ndarray,
    loss: np.ndarray,
    groups: list,
    keys: list,
) -> dict[str, dict]:
    """Per-group single-input accuracy/loss over a fold.

    ``correct`` / ``loss`` are aligned row-for-row with ``groups``. ``keys`` is
    the fixed set of group names to report (so a group absent from this fold
    still appears with ``n=0`` and NaN metrics — this keeps train and test
    breakdowns aligned key-for-key). Each value is
    ``{n, n_correct, accuracy, loss_avg}``.
    """
    arr = np.asarray(groups, dtype=object)
    out: dict[str, dict] = {}
    for k in keys:
        mask = arr == k
        n = int(mask.sum())
        if n == 0:
            out[k] = {
                "n": 0, "n_correct": 0,
                "accuracy": float("nan"), "loss_avg": float("nan"),
            }
            continue
        n_correct = int(correct[mask].sum())
        out[k] = {
            "n": n,
            "n_correct": n_correct,
            "accuracy": float(n_correct / n),
            "loss_avg": float(loss[mask].mean()),
        }
    return out


def scores_chunked(
    acts: torch.Tensor, direction_np: np.ndarray, bias: float,
    *, chunk_rows: int = 16384,
) -> np.ndarray:
    """``acts @ direction + bias`` in float64, materializing one chunk at a time.

    Rows score independently, so this is bit-identical to converting the whole
    matrix and doing one matmul — but a multi-position fold is millions of rows,
    where a float64 copy is 16× the bf16 storage the rows arrive in. Also the
    only reason this takes a torch tensor rather than a numpy array: numpy has
    no bfloat16, so the cast has to happen on the torch side.
    """
    n = int(acts.shape[0])
    out = np.empty(n, dtype=np.float64)
    for lo in range(0, n, chunk_rows):
        hi = min(lo + chunk_rows, n)
        block = acts[lo:hi].to(torch.float32).numpy().astype(np.float64)
        out[lo:hi] = block @ direction_np + bias
    return out


def evaluate_lr_single_fold(
    direction: torch.Tensor | np.ndarray,
    bias: float,
    acts: torch.Tensor,
    labels: np.ndarray,
    *,
    sources: list[str] | None = None,
    categories: list | None = None,
    category_keys: list | None = None,
) -> dict:
    """Score a single-input LR probe over one fold (the ``--no_contrastive_text``
    path).

    Unlike :func:`evaluate_lr_core` — which scores a *contrastive* pos column
    (target 1) and neg column (target 0) over ``2n`` decisions — this scores one
    activation per pair against its own binary ``label`` (``ContrastPair.true_idx``):
    the probe is correct when ``score > 0`` agrees with ``label``. ``acts`` is
    ``(n, d_model)``; ``labels`` is aligned row-for-row, as are ``sources`` /
    ``categories`` when given.

    Returns ``{"summary": {...}, "per_pair": {...arrays...}}``. ``summary`` has
    overall ``n`` / ``accuracy`` / ``loss_avg``, plus ``per_source`` (when
    ``sources`` is given) and ``per_category`` (when ``categories`` +
    ``category_keys`` are given), each a ``_grouped_single`` dict. ``per_pair``
    carries the per-row ``score`` / ``prob`` / ``loss`` / ``correct`` / ``label``
    arrays so the caller can build a results list for the held-out fold without
    rescoring.
    """
    if isinstance(direction, torch.Tensor):
        direction_np = direction.detach().cpu().numpy().astype(np.float64)
    else:
        direction_np = np.asarray(direction, dtype=np.float64)
    bias = float(bias)

    y = np.asarray(labels).astype(np.int64)
    score = scores_chunked(acts.detach().cpu(), direction_np, bias)
    prob = 1.0 / (1.0 + np.exp(-score))
    correct = (score > 0) == (y == 1)
    # Per-pair BCE against the pair's own target label.
    loss = np.where(y == 1, np.logaddexp(0.0, -score), np.logaddexp(0.0, score))

    n = int(len(y))
    summary: dict = {
        "n": n,
        "accuracy": float(correct.mean()) if n else float("nan"),
        "loss_avg": float(loss.mean()) if n else float("nan"),
    }
    if sources is not None:
        src_keys = sorted({s for s in sources if s})
        summary["per_source"] = _grouped_single(correct, loss, sources, src_keys)
        # Coarse counterdiagonal/ooc/conflict rollup over the same rows, so the
        # summary reports these three statement kinds alongside the exact
        # per-source rows. See probe_run.classify_source_kind.
        from probe_run import classify_source_kind
        kinds = [classify_source_kind(s) for s in sources]
        summary["per_kind"] = _grouped_single(
            correct, loss, kinds, sorted(set(kinds))
        )
    if categories is not None and category_keys is not None:
        summary["per_category"] = _grouped_single(
            correct, loss, categories, category_keys
        )

    return {
        "summary": summary,
        "per_pair": {
            "score": score, "prob": prob, "loss": loss,
            "correct": correct, "label": y,
        },
    }


def print_lr_summary(summary: dict, method: str = "lr") -> None:
    # ``method`` only changes the console tag (``[lr]`` / ``[mm]``): the LR and
    # mass-mean probes share an identical direction+bias scoring schema, so the
    # summary fields are the same for both.
    tag = f"[{method}]"
    # `train_acc=` is the value recorded at fit time (from lr.pt); it's NaN
    # when no saved value is available (e.g. evaluating an external probe).
    train_acc = summary.get("saved_train_acc", float("nan"))
    train_part = (
        f"train_acc={train_acc:.3f}  " if isinstance(train_acc, float) and not math.isnan(train_acc) else ""
    )
    print(f"{tag}  n_test={summary['n_test_pairs']}  "
          f"{train_part}"
          f"loss_pos={summary['test_loss_positive_avg']:.4f}  "
          f"loss_neg={summary['test_loss_negative_avg']:.4f}  "
          f"loss_avg={summary['test_loss_overall_avg']:.4f}  "
          f"acc={summary['test_accuracy']:.3f}")

    per_train = summary.get("per_dataset_train") or {}
    per_test = summary.get("per_dataset_test") or {}
    if per_train or per_test:
        print(f"{tag}  per-dataset:")
        for src in sorted(set(per_train) | set(per_test)):
            tr = per_train.get(src)
            te = per_test.get(src)
            tr_part = (
                f"train_acc={tr['accuracy']:.3f} (n={tr['n_pairs']})"
                if tr else "train: n/a"
            )
            te_part = (
                f"test_acc={te['test_accuracy']:.3f} (n={te['n_test_pairs']})"
                if te else "test: n/a"
            )
            print(f"        {src}: {tr_part}  {te_part}")
