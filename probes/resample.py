"""Resampled refits of a linear probe — the sampling variance of its direction.

Both linear probes here are deterministic given their training rows: ``lr`` is
L-BFGS logistic regression, ``mm`` a difference of class means. A different
``--seed`` therefore changes the fitted direction only through the rows the
seed draws (which dialogs enter the train fold, in what order), and re-running
seeds end to end costs a full activation extraction per seed, because the
activation cache is keyed on the rendered prompts in order. This module gets
the same quantity — how far the direction moves when the training dialogs are
redrawn — from the activations already in memory, by refitting on resampled
train folds. Each refit is one more fit of the same probe class on the same
rows with different multiplicities, so the cost is fit time only.

The unit of resampling is the unit the seed shuffles: by default a *source*, a
dialog together with every prompt built on it (its statements, their claim
variants, and its role-flipped twin — ``data._grouped_split_records`` keeps
those together, and so does this). Resampling single examples instead would
treat the four claim variants of one statement as independent draws and
understate the variance.

Two schemes:

``bootstrap``
    Draw the train fold's units with replacement; a unit drawn ``m`` times
    contributes its rows with weight ``m`` (multiplying whatever
    ``sample_weight`` the fit already carries), and a unit drawn zero times
    leaves the fit. Nothing is copied: multiplicity rides on the sample
    weights. The spread of the refitted directions around the full fit is the
    bootstrap estimate of the full fit's sampling distribution at this ``n``.
``halves``
    Split the units into two disjoint random halves and fit each. Consecutive
    fits ``(2j, 2j+1)`` are then two independent draws — but at ``n/2``, so
    their disagreement overstates the variance of an ``n``-row fit. A
    conservative companion to the bootstrap.

The full fit is NOT made here; the caller passes it in, and the ``n_fits``
count it reports treats that fit as fit number one. ``n_fits == 1`` is
therefore the untouched single fit, and this module is never entered.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from .base import ProbeResult, accuracy_from_scores, scores_for_rows

RESAMPLE_SCHEMES = ("bootstrap", "halves")
RESAMPLE_UNITS = ("source", "example")


def example_units(pairs, unit: str) -> np.ndarray:
    """Integer unit id per example (length ``len(pairs)``), for ``unit``:

    ``"source"`` — every pair built on one dialog shares an id: the same
    ``(source_dataset, dialog_id, sample_idx)`` triple, which is what the
    dialogs builder's ``source_id`` is made of (a role-flipped twin shares it
    too). Pairs without a ``dialog_id`` (non-dialog sources) fall back to their
    statement text, or to the whole question when there is no statement either,
    so a source with no dialog structure still groups the prompts that share
    one statement.
    ``"example"`` — every pair is its own unit.
    """
    if unit not in RESAMPLE_UNITS:
        raise ValueError(f"unit must be one of {list(RESAMPLE_UNITS)}, got {unit!r}")
    if unit == "example":
        return np.arange(len(pairs), dtype=np.int64)
    keys: list[Any] = []
    for p in pairs:
        dialog_id = getattr(p, "dialog_id", None)
        if dialog_id is not None:
            keys.append(("dialog", p.source_dataset, dialog_id,
                         getattr(p, "sample_idx", None)))
        elif getattr(p, "statement", None):
            keys.append(("statement", p.source_dataset, p.statement))
        else:
            keys.append(("question", p.source_dataset, p.question))
    ids: dict[Any, int] = {}
    return np.array([ids.setdefault(k, len(ids)) for k in keys], dtype=np.int64)


def _unit_multiplicities(
    n_units: int, scheme: str, k: int, rng: np.random.Generator,
    halves_state: dict,
) -> np.ndarray:
    """How many times each of the train fold's units enters refit ``k``."""
    if scheme == "bootstrap":
        draws = rng.integers(0, n_units, size=n_units)
        return np.bincount(draws, minlength=n_units)
    # halves: one permutation per PAIR of fits, first half then second half.
    if k % 2 == 0:
        perm = rng.permutation(n_units)
        halves_state["a"] = perm[: n_units // 2]
        halves_state["b"] = perm[n_units // 2:]
    keep = halves_state["a"] if k % 2 == 0 else halves_state["b"]
    mult = np.zeros(n_units, dtype=np.int64)
    mult[keep] = 1
    return mult


def resampled_fits(
    probe_cls,
    fit_acts: torch.Tensor,
    fit_labels: np.ndarray,
    *,
    full: ProbeResult,
    train_rows: np.ndarray,
    row_example: np.ndarray,
    example_unit: np.ndarray,
    sample_weight: np.ndarray | None,
    n_extra: int,
    scheme: str,
    unit: str,
    seed: int,
    eval_acts: torch.Tensor | None = None,
    eval_labels: np.ndarray | None = None,
    eval_idx: np.ndarray | None = None,
    log=None,
) -> dict:
    """Refit ``probe_cls`` ``n_extra`` times on resampled train folds.

    ``fit_acts`` / ``fit_labels`` / ``train_rows`` / ``sample_weight`` are
    exactly what the full fit ``full`` was given (``sample_weight`` aligned
    with ``train_rows``, or None); ``row_example`` maps each row to its
    example and ``example_unit`` each example to its resampling unit (see
    :func:`example_units`). Only units with a row in ``train_rows`` are
    resampled, so the test fold never leaks in.

    ``eval_*`` (optional) score every refit on the same example-level held-out
    rows the full fit is reported on, so the direction's wobble comes with the
    accuracy it costs.

    Returns a dict for the ``<method>.pt`` blob: the refit directions (an
    ``(n_extra, d)`` float32 tensor) and biases, each refit's cosine to the
    full direction, the pairwise cosines among the refits, the resultant length
    of their unit vectors (1.0 = no spread), and the held-out accuracies.
    """
    if scheme not in RESAMPLE_SCHEMES:
        raise ValueError(f"scheme must be one of {list(RESAMPLE_SCHEMES)}, got {scheme!r}")
    if n_extra < 1:
        raise ValueError(f"n_extra must be ≥ 1, got {n_extra}")
    train_rows = np.asarray(train_rows)
    row_unit = np.asarray(example_unit)[np.asarray(row_example)[train_rows]]
    units, row_unit_local = np.unique(row_unit, return_inverse=True)
    n_units = int(len(units))
    if scheme == "halves" and n_units < 2:
        raise ValueError("scheme 'halves' needs at least two resampling units in the train fold")
    base_w = (np.ones(len(train_rows), dtype=np.float64) if sample_weight is None
              else np.asarray(sample_weight, dtype=np.float64))
    rng = np.random.default_rng(seed)
    halves_state: dict = {}

    full_dir = full.direction.to(torch.float32)
    full_unit = full_dir / full_dir.norm()
    dirs: list[torch.Tensor] = []
    biases: list[float] = []
    n_rows_per_fit: list[int] = []
    n_units_per_fit: list[int] = []
    test_accs: list[float] = []
    seconds: list[float] = []
    for k in range(n_extra):
        mult = _unit_multiplicities(n_units, scheme, k, rng, halves_state)
        row_mult = mult[row_unit_local]
        sel = row_mult > 0
        rows_k = train_rows[sel]
        w_k = base_w[sel] * row_mult[sel]
        t0 = time.time()
        res = probe_cls.fit_labeled(
            fit_acts, fit_labels, train_idx=rows_k,
            test_idx=np.zeros(0, dtype=np.int64), sample_weight=w_k,
        )
        seconds.append(time.time() - t0)
        dirs.append(res.direction.to(torch.float32))
        biases.append(float(res.bias))
        n_rows_per_fit.append(int(len(rows_k)))
        n_units_per_fit.append(int((mult > 0).sum()))
        if eval_acts is not None and eval_idx is not None and len(eval_idx):
            scores = scores_for_rows(
                eval_acts, eval_idx, res.direction.numpy(), float(res.bias))
            test_accs.append(accuracy_from_scores(scores, np.asarray(eval_labels)[eval_idx]))
        else:
            test_accs.append(float("nan"))
        if log is not None:
            cos = float(torch.dot(dirs[-1] / dirs[-1].norm(), full_unit))
            log(f"refit {k + 2}/{n_extra + 1} ({scheme}): units={n_units_per_fit[-1]}/{n_units} "
                f"rows={n_rows_per_fit[-1]}  cos_to_full={cos:+.4f}  "
                f"test_acc={test_accs[-1]:.3f}  ({seconds[-1]:.1f}s)")

    D = torch.stack(dirs)
    U = D / D.norm(dim=1, keepdim=True)
    cos_to_full = (U @ full_unit).tolist()
    if n_extra >= 2:
        G = U @ U.T
        off = G[~torch.eye(n_extra, dtype=torch.bool)]
        pairwise = {"mean": float(off.mean()), "min": float(off.min()),
                    "max": float(off.max())}
        if scheme == "halves":
            # The disjoint pairs (2j, 2j+1) are the independent comparisons.
            pairs = [float(G[j, j + 1]) for j in range(0, n_extra - 1, 2)]
            pairwise["disjoint_halves"] = pairs
    else:
        pairwise = None
    full_test_acc = float("nan")
    if eval_acts is not None and eval_idx is not None and len(eval_idx):
        scores = scores_for_rows(eval_acts, eval_idx, full_dir.numpy(), float(full.bias))
        full_test_acc = accuracy_from_scores(scores, np.asarray(eval_labels)[eval_idx])
    return {
        "scheme": scheme,
        "unit": unit,
        "n_fits": n_extra + 1,          # the full fit counts as fit number one
        "seed": seed,
        "n_units_train": n_units,
        "n_rows_train": int(len(train_rows)),
        "directions": D,                # (n_extra, d) float32 — the refits only
        "biases": biases,
        "n_rows_per_fit": n_rows_per_fit,
        "n_units_per_fit": n_units_per_fit,
        "cos_to_full": cos_to_full,
        "cos_to_full_mean": float(np.mean(cos_to_full)),
        "cos_to_full_min": float(np.min(cos_to_full)),
        "pairwise_cos": pairwise,
        "mean_resultant_length": float(U.mean(dim=0).norm()),
        "test_acc_full": full_test_acc,
        "test_acc_per_fit": test_accs,
        "seconds_per_fit": seconds,
    }


def summary_view(resample: dict) -> dict:
    """The blob minus its tensors, for the JSON summary."""
    return {k: v for k, v in resample.items() if not isinstance(v, torch.Tensor)}
