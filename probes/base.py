"""Common probe interface and shared helpers.

A :class:`Probe` consumes paired activation tensors ``acts_true`` /
``acts_false`` (rows aligned) and exposes a 1-D ``direction`` vector along
with a ``score(x)`` method whose sign predicts the label. This is the
interface shared by both the supervised LR probe and the unsupervised /
contrastive DRC probe.

This module also exposes a small toolkit shared by the two contrastive
eigenproblem probes (DRC and RRC): rank reduction onto the subspace where
the eigenproblem is well-posed (:func:`_rank_reduced_AB`), a uniform
return-dict shape (:func:`_pack_spectrum` / :func:`_empty_spectrum`), and a
shared fit tail that does sign resolution + bias + scoring
(:func:`_fit_from_direction`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch


@dataclass
class ProbeResult:
    """Train/test scores plus the learned direction."""

    direction: torch.Tensor          # (d_model,)
    bias: float                      # scalar offset on the score
    train_acc: float
    test_acc: float
    name: str


class Probe(Protocol):
    @classmethod
    def fit(
        cls,
        acts_true: torch.Tensor,
        acts_false: torch.Tensor,
        *,
        train_idx: np.ndarray,
        test_idx: np.ndarray,
    ) -> ProbeResult: ...


def rows_as_float32(acts: torch.Tensor, idx: np.ndarray) -> np.ndarray:
    """Gather ``acts[idx]`` as a float32 numpy array, in ONE copy.

    Multi-position activations are stored in the model's compute dtype (bf16 —
    see :class:`activations.MultiPositionActivations`), which numpy cannot
    represent, so a cast is required somewhere. Doing it here, fused with the
    fold's row gather, keeps the peak at one copy of the *fold*: converting the
    whole tensor first (``acts.float().numpy()[idx]``) would materialize a
    float32 copy of every row, which on a multi-position run is the tens of GB
    the bf16 storage exists to avoid.
    """
    rows = acts[torch.as_tensor(idx, dtype=torch.long)]
    return rows.to(torch.float32).cpu().numpy()


def scores_for_rows(
    acts: torch.Tensor,
    idx: np.ndarray,
    direction: np.ndarray,
    bias: float,
    *,
    chunk_rows: int = 16384,
) -> np.ndarray:
    """``acts[idx] @ direction + bias``, without materializing ``acts[idx]``.

    The companion to :func:`rows_as_float32` for the case where only the
    *scores* are wanted, not the rows. Scoring is row-independent, so this is
    the same answer as gathering the fold and doing one matmul — but a
    multi-position fold is hundreds of thousands of rows, where that gather is
    several GB of float32 held just to produce one accuracy number.
    """
    idx_t = torch.as_tensor(idx, dtype=torch.long)
    out = np.empty(len(idx_t), dtype=np.float32)
    for lo in range(0, len(idx_t), chunk_rows):
        hi = min(lo + chunk_rows, len(idx_t))
        block = acts[idx_t[lo:hi]].to(torch.float32).numpy()
        out[lo:hi] = block @ direction + bias
    return out


def train_test_split(
    n: int, *, test_frac: float = 0.2, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Return (train_idx, test_idx) as integer arrays over ``range(n)``."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_test = int(round(n * test_frac))
    test_idx = np.sort(perm[:n_test])
    train_idx = np.sort(perm[n_test:])
    return train_idx, test_idx


def stack_for_supervised(
    acts_true: torch.Tensor, acts_false: torch.Tensor, idx: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Stack paired activations into ``(X, y)`` for supervised training.

    ``y == 1`` corresponds to "answer in the prompt is the correct DBpedia
    label" (true variant); ``y == 0`` corresponds to the false variant.
    """
    pos = acts_true[idx].cpu().numpy()
    neg = acts_false[idx].cpu().numpy()
    X = np.concatenate([pos, neg], axis=0)
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))], axis=0)
    return X, y


def accuracy_from_scores(scores: np.ndarray, y: np.ndarray) -> float:
    """0/1 accuracy: predict 1 if score > 0, else 0."""
    pred = (scores > 0).astype(np.int64)
    return float((pred == y).mean())


# ---------------------------------------------------------------------------
# Contrastive eigenproblem shared toolkit (DRC, RRC)
#
# Both DRC and RRC compute scatter matrices over paired activations:
#
#     D = (1/n) Σ_i d_i d_i^T          # uncentered second moment of x⁺-x⁻
#     S = (1/n) Σ_i s_i s_i^T          # centered covariance of x⁺+x⁻
#
# and differ only in which eigenproblem they solve on (D, S). When n ≪ d (as
# it almost always is for activations), any nonzero-eigenvalue eigenvector
# lives in an at-most-(2n-1)-dimensional subspace of d-space, so we
# rank-reduce up front. Both probes also share an identical packing step
# (the on-disk spectrum dict) and an identical fit tail (sign-resolve on the
# train fold, set bias to the midpoint of class-mean projections, score
# both folds, return ProbeResult).


@dataclass
class _ContrastiveSetup:
    """Output of :func:`_rank_reduced_AB`. Everything DRC/RRC need post-reduction.

    With ``A = (x⁺-x⁻)/√n`` and ``B = (x⁺+x⁻ - mean)/√n`` we have
    ``A^T A = D`` and ``B^T B = S``. The rank-r SVD of ``Z = [A; B]`` gives
    an orthonormal basis ``V`` (d × r) for the subspace where any
    nonzero-eigenvalue eigenvector of either probe's eigenproblem can live.
    """

    A_red: np.ndarray          # (n, r) = A @ V
    B_red: np.ndarray          # (n, r) = B @ V
    V: np.ndarray              # (d, r) — orthonormal basis for the subspace
    sum_mean: np.ndarray       # (d,) — centering offset for S
    n: int                     # number of paired examples
    d: int                     # full activation dimension
    rank: int                  # r = number of nonzero singular values of Z


def _rank_reduced_AB(
    acts_true: torch.Tensor, acts_false: torch.Tensor
) -> _ContrastiveSetup:
    """Reduce paired activations to the rank-r subspace shared by DRC and RRC.

    Computes scaled difference / centered-sum matrices ``A`` and ``B``, then
    takes a thin SVD of ``Z = [A; B]`` to find the orthonormal basis ``V``
    (d × r) of its row span. Projects ``A`` and ``B`` into that subspace and
    returns the reduced matrices alongside the basis. When the inputs are
    degenerate (zero rank), the returned setup has ``rank == 0`` and
    zero-column ``A_red`` / ``B_red`` / ``V``.
    """
    pos = acts_true.cpu().numpy().astype(np.float64)
    neg = acts_false.cpu().numpy().astype(np.float64)
    n, d = pos.shape

    diff = pos - neg
    summ = pos + neg
    sum_mean = summ.mean(axis=0)
    sum_c = summ - sum_mean

    sqrt_n = np.sqrt(n)
    A = diff / sqrt_n           # (n, d), so A^T A = D
    B = sum_c / sqrt_n          # (n, d), so B^T B = S

    Z = np.concatenate([A, B], axis=0)             # (2n, d)
    _, sigma, Vh = np.linalg.svd(Z, full_matrices=False)
    if sigma.size == 0 or sigma[0] == 0.0:
        rank = 0
    else:
        tol = sigma[0] * max(Z.shape) * np.finfo(sigma.dtype).eps
        rank = int((sigma > tol).sum())
    Vh = Vh[:rank]
    V = Vh.T                                       # (d, r)

    A_red = A @ V                                  # (n, r)
    B_red = B @ V                                  # (n, r)
    return _ContrastiveSetup(
        A_red=A_red, B_red=B_red, V=V, sum_mean=sum_mean,
        n=n, d=d, rank=rank,
    )


def _pack_spectrum(
    eigvals: np.ndarray,
    eigvecs: np.ndarray,
    sum_mean: np.ndarray,
    n: int,
    d: int,
) -> dict:
    """Build the standard return dict for ``compute_{drc,rrc}_spectrum``.

    ``rank`` is taken from ``eigvecs.shape[1]`` so callers can hand in any
    number of columns (the full rank-r set, a truncated subset, or zero
    columns for the empty case) without computing it separately.
    """
    return {
        "eigenvalues": torch.from_numpy(np.ascontiguousarray(eigvals)),                # (r,) fp64
        "eigenvectors": torch.from_numpy(np.ascontiguousarray(eigvecs)).to(torch.float32),  # (d, r) fp32
        "sum_mean": torch.from_numpy(np.ascontiguousarray(sum_mean)).to(torch.float32),
        "n_pairs": int(n),
        "d_model": int(d),
        "rank": int(eigvecs.shape[1]),
    }


def _empty_spectrum(sum_mean: np.ndarray, n: int, d: int) -> dict:
    """Standard empty-spectrum dict for degenerate inputs (zero rank)."""
    return _pack_spectrum(
        eigvals=np.zeros(0, dtype=np.float64),
        eigvecs=np.zeros((d, 0), dtype=np.float64),
        sum_mean=sum_mean,
        n=n,
        d=d,
    )


def _fit_from_direction(
    direction_np: np.ndarray,
    acts_true: torch.Tensor,
    acts_false: torch.Tensor,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    name: str,
) -> "ProbeResult":
    """Sign-resolve a 1-D direction on train, set bias, score both folds.

    Shared scoring tail for DRC and RRC: both produce a single 1-D direction
    from an eigenproblem and then need to (a) flip the sign so positives
    project higher than negatives on the train fold, (b) center the threshold
    at the midpoint of the two class means, and (c) report train/test
    accuracy under that calibration.
    """
    train_pos = acts_true[train_idx]
    train_neg = acts_false[train_idx]
    pos_np = train_pos.cpu().numpy().astype(np.float64)
    neg_np = train_neg.cpu().numpy().astype(np.float64)
    w = direction_np
    m_pos = (pos_np @ w).mean()
    m_neg = (neg_np @ w).mean()
    if m_pos < m_neg:
        w = -w
        m_pos, m_neg = -m_pos, -m_neg

    bias = float(-0.5 * (m_pos + m_neg))
    direction = torch.tensor(w, dtype=torch.float32)

    X_train, y_train = stack_for_supervised(acts_true, acts_false, train_idx)
    X_test, y_test = stack_for_supervised(acts_true, acts_false, test_idx)
    d_np = direction.numpy().astype(np.float64)
    scores_train = X_train @ d_np + bias
    scores_test = X_test @ d_np + bias

    return ProbeResult(
        direction=direction,
        bias=bias,
        train_acc=accuracy_from_scores(scores_train, y_train),
        test_acc=accuracy_from_scores(scores_test, y_test),
        name=name,
    )
