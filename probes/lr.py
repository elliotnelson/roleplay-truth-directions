"""Logistic regression probe (Slocum et al., layer 35 setup).

Trains a linear classifier on paired activations stacked as a flat
``(2n, d_model)`` matrix with binary labels. We use scikit-learn's
``LogisticRegression`` with L2 regularization; this matches what most
"linear probe" baselines in the literature do.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from .base import (
    ProbeResult,
    accuracy_from_scores,
    rows_as_float32,
    scores_for_rows,
    stack_for_supervised,
)


def _fit_l2_logreg(
    X: np.ndarray,
    y: np.ndarray,
    *,
    C: float,
    max_iter: int,
    sample_weight: np.ndarray | None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Fit L2 logistic regression, returning ``(direction, bias, scores)``
    expressed in the RAW activation space.

    Raw residual-stream rows are badly conditioned for L-BFGS: a handful of
    outlier dimensions carry variance orders of magnitude above the rest, and
    the whole cloud sits far off the origin. Fitting on them directly routinely
    burns all ``max_iter`` iterations without converging (the ConvergenceWarning
    sklearn suggests scaling for). So we standardize per-dim first and fold
    mu/sigma back into the coefficients — the same trick
    ``das_beliefs.fit_subspace_probes`` uses for its probe heads:

        score = w_z·(x-mu)/sigma + b_z = (w_z/sigma)·x + (b_z - (w_z/sigma)·mu)

    Centering is an exact reparametrization (the intercept absorbs it); the
    per-dim scaling additionally makes the L2 penalty scale-invariant, which is
    what actually fixes the conditioning. Downstream consumers are unaffected:
    the returned direction/bias still apply to raw activations.

    ``X`` is standardized IN PLACE (callers pass a fold-local copy), so the
    returned ``scores`` — computed in the standardized space, identically valued
    — are handed back rather than left to be recomputed from a mutated ``X``.
    """
    mu = X.mean(axis=0, dtype=np.float64).astype(X.dtype)
    sigma = X.std(axis=0, dtype=np.float64).astype(X.dtype)
    sigma[sigma == 0] = 1
    X -= mu
    X /= sigma

    # No penalty= argument: "l2" is the default, and passing it explicitly is
    # deprecated as of sklearn 1.8 (C already sets the L2 strength).
    clf = LogisticRegression(C=C, max_iter=max_iter, solver="lbfgs", fit_intercept=True)
    clf.fit(X, y, sample_weight=sample_weight)

    w_z = clf.coef_[0]
    b_z = float(clf.intercept_[0])
    scores = X @ w_z + b_z

    direction = (w_z / sigma).astype(np.float32)
    bias = b_z - float(direction @ mu)
    return direction, bias, scores


class LRProbe:
    name = "lr"

    @classmethod
    def fit(
        cls,
        acts_true: torch.Tensor,
        acts_false: torch.Tensor,
        *,
        train_idx: np.ndarray,
        test_idx: np.ndarray,
        C: float = 1.0,
        max_iter: int = 1000,
        sample_weight: np.ndarray | None = None,
    ) -> ProbeResult:
        X_train, y_train = stack_for_supervised(acts_true, acts_false, train_idx)
        X_test, y_test = stack_for_supervised(acts_true, acts_false, test_idx)

        w, bias, scores_train = _fit_l2_logreg(
            X_train, y_train, C=C, max_iter=max_iter, sample_weight=sample_weight
        )
        direction = torch.tensor(w, dtype=torch.float32)

        scores_test = X_test @ w + bias
        return ProbeResult(
            direction=direction,
            bias=bias,
            train_acc=accuracy_from_scores(scores_train, y_train),
            test_acc=accuracy_from_scores(scores_test, y_test),
            name=cls.name,
        )

    @classmethod
    def fit_labeled(
        cls,
        acts: torch.Tensor,
        labels: np.ndarray,
        *,
        train_idx: np.ndarray,
        test_idx: np.ndarray,
        C: float = 1.0,
        max_iter: int = 1000,
        sample_weight: np.ndarray | None = None,
    ) -> ProbeResult:
        """Single-input variant of :meth:`fit` (the ``--no_contrastive_text``
        path).

        Instead of stacking paired ``acts_true`` / ``acts_false`` into a 0/1
        contrastive matrix, this fits on one activation per pair with an
        explicit per-pair binary ``label`` (``ContrastPair.true_idx``). ``acts`` is
        the single context activation (``(n, d_model)``); ``labels`` is aligned
        row-for-row. ``train_idx`` / ``test_idx`` index into both. The training
        set is therefore ``len(train_idx)`` rows, half what the contrastive fit
        sees. ``train_acc`` / ``test_acc`` are single-input accuracies
        (predict 1 when ``score > 0``, compare to ``label``).
        """
        # Gather the train fold's rows and cast in one step (rows_as_float32):
        # on the multi-position path ``acts`` is a bf16 tensor of every
        # (example, position) row, so converting it whole would cost a float32
        # copy of the entire matrix rather than of one fold. The TEST fold is
        # only ever scored, never fit on, so it goes through scores_for_rows
        # instead and is never materialized at all.
        y = np.asarray(labels)
        X_train, y_train = rows_as_float32(acts, train_idx), y[train_idx]
        y_test = y[test_idx]

        w, bias, scores_train = _fit_l2_logreg(
            X_train, y_train, C=C, max_iter=max_iter, sample_weight=sample_weight
        )
        direction = torch.tensor(w, dtype=torch.float32)

        train_acc = accuracy_from_scores(scores_train, y_train)
        if len(test_idx) > 0:
            scores_test = scores_for_rows(acts, test_idx, w, bias)
            test_acc = accuracy_from_scores(scores_test, y_test)
        else:
            test_acc = float("nan")
        return ProbeResult(
            direction=direction,
            bias=bias,
            train_acc=train_acc,
            test_acc=test_acc,
            name=cls.name,
        )
