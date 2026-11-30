"""Mass-mean probe (Marks & Tegmark, *The Geometry of Truth*, 2023).

The mass-mean probe direction is simply the difference between the two class
mean activations::

    theta = mean(x⁺) - mean(x⁻)

There is no iterative optimisation — the direction is read straight off the
two class centroids. Marks & Tegmark find this generalises at least as well as
logistic regression while being more robust and fully interpretable as a
"difference of means" direction.

To make the probe's *score* a calibrated logit — so ``mm.pt`` plugs into the
exact same sigmoid/BCE evaluation (:mod:`probes.eval`) and the same
activation-steering machinery (:mod:`steering`) as the LR probe — we
additionally fit a 1-D logistic regression of the binary label on the scalar
projection ``x · theta`` over the train fold. That yields a scale ``a`` and an
offset ``b``; the saved probe is ``direction = a · theta`` and ``bias = b`` so
``score = direction · x + bias`` is a proper logit, identical in interface to
``lr.pt``. The direction is the pure mass-mean difference up to a positive
scale, so its *geometry* (cosine similarity, steering axis) is unchanged by the
calibration — only the magnitude (and hence the probability calibration) is
set by the 1-D fit.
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


def _fit_mass_mean(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
    max_iter: int = 1000,
) -> tuple[torch.Tensor, float]:
    """Fit a calibrated mass-mean probe on ``(X, y)``.

    ``X`` is ``(m, d)`` activations, ``y`` is ``(m,)`` binary labels. The
    direction is ``mean(X[y==1]) - mean(X[y==0])`` (optionally a weighted mean
    when ``sample_weight`` is given). A 1-D logistic regression of ``y`` on the
    projection ``X · theta`` then calibrates the scale + offset; the returned
    ``direction`` folds that scale in so ``direction · x + bias`` is a logit.

    The 1-D logistic fit is done on a standardized projection (zero mean, unit
    std) so lbfgs stays well-conditioned regardless of the raw activation
    norms, then the scale/offset are unfolded back into the original projection
    space. Returns ``(direction, bias)`` with ``direction`` a float32 tensor.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    pos_mask = y == 1
    neg_mask = ~pos_mask

    if sample_weight is not None:
        w = np.asarray(sample_weight, dtype=np.float64)
        mu_pos = np.average(X[pos_mask], axis=0, weights=w[pos_mask])
        mu_neg = np.average(X[neg_mask], axis=0, weights=w[neg_mask])
    else:
        mu_pos = X[pos_mask].mean(axis=0)
        mu_neg = X[neg_mask].mean(axis=0)
    theta = mu_pos - mu_neg

    # 1-D logistic calibration on the standardized projection. theta points
    # from neg toward pos, so positives project higher and the fitted slope is
    # positive — direction = a*theta keeps positives scoring higher.
    proj = X @ theta
    mu = float(proj.mean())
    sigma = float(proj.std())
    if sigma == 0.0:
        sigma = 1.0
    z = ((proj - mu) / sigma).reshape(-1, 1)

    # penalty= is deprecated as of sklearn 1.8; "l2" is the default and C=1e6
    # already makes it negligible (this is a 1-D calibration fit).
    clf = LogisticRegression(
        C=1e6, max_iter=max_iter, solver="lbfgs",
        fit_intercept=True,
    )
    clf.fit(z, y, sample_weight=sample_weight)
    a_z = float(clf.coef_[0][0])
    b_z = float(clf.intercept_[0])

    # score = a_z * (proj - mu)/sigma + b_z = (a_z/sigma)*proj + (b_z - a_z*mu/sigma)
    a = a_z / sigma
    bias = b_z - a_z * mu / sigma
    direction = torch.tensor(a * theta, dtype=torch.float32)
    return direction, bias


class MMProbe:
    name = "mm"

    @classmethod
    def fit(
        cls,
        acts_true: torch.Tensor,
        acts_false: torch.Tensor,
        *,
        train_idx: np.ndarray,
        test_idx: np.ndarray,
        max_iter: int = 1000,
        sample_weight: np.ndarray | None = None,
    ) -> ProbeResult:
        """Contrastive fit (mirrors :meth:`probes.lr.LRProbe.fit`).

        Stacks paired ``acts_true`` / ``acts_false`` into a 0/1 contrastive
        matrix (true variant=1, false variant=0) and fits the mass-mean
        direction on the train fold. ``sample_weight`` (length ``2*len(train)``,
        the stacked pos/neg weights) is honoured by the weighted class means and
        the calibration fit, matching how ``--dataset_weights`` flows into LR.
        """
        X_train, y_train = stack_for_supervised(acts_true, acts_false, train_idx)
        X_test, y_test = stack_for_supervised(acts_true, acts_false, test_idx)

        direction, bias = _fit_mass_mean(
            X_train, y_train, sample_weight=sample_weight, max_iter=max_iter,
        )
        d_np = direction.numpy()
        scores_train = X_train @ d_np + bias
        scores_test = X_test @ d_np + bias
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
        max_iter: int = 1000,
        sample_weight: np.ndarray | None = None,
    ) -> ProbeResult:
        """Single-input variant of :meth:`fit` (the ``--no_contrastive_text``
        path), mirroring :meth:`probes.lr.LRProbe.fit_labeled`.

        Fits on one activation per pair with an explicit per-pair binary
        ``label`` (``ContrastPair.true_idx``) instead of a stacked 0/1 contrastive
        matrix. ``acts`` is ``(n, d_model)``; ``labels`` is aligned row-for-row.
        """
        # One-copy-per-fold gather + float32 cast for the train fold, and a
        # never-materialized chunked scoring pass for the test fold; see
        # LRProbe.fit_labeled for why the whole tensor is deliberately not
        # converted at once.
        y = np.asarray(labels)
        X_train, y_train = rows_as_float32(acts, train_idx), y[train_idx]
        y_test = y[test_idx]

        direction, bias = _fit_mass_mean(
            X_train, y_train, sample_weight=sample_weight, max_iter=max_iter,
        )
        d_np = direction.numpy()
        scores_train = X_train @ d_np + bias
        train_acc = accuracy_from_scores(scores_train, y_train)
        if len(test_idx) > 0:
            scores_test = scores_for_rows(acts, test_idx, d_np, bias)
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
