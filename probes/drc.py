"""DRC (Difference-Relative Contrast) probe.

Schouten & Bloem (2025), *LLM Probing with Contrastive Eigenproblems*,
reformulate CCS's linearized objective as an eigenproblem on the contrast
between two scatter matrices over paired (positive, negative) activations.

Let ``x_i^+`` and ``x_i^-`` be paired activations for the same contrastive pair.
Define raw difference and centered sum:

    d_i = x_i^+ - x_i^-
    s_i = (x_i^+ + x_i^-) - mean_j(x_j^+ + x_j^-)

and scatter matrices

    D = (1/n) Σ_i d_i d_i^T                  # uncentered (second moment)
    S = (1/n) Σ_i s_i s_i^T                  # centered (covariance)

The asymmetry is deliberate: CCS's *confidence* term wants the difference
projection ``w^T d_i`` to be **large in magnitude** (so we keep its mean —
``D`` is the uncentered second moment, satisfying
``D = d̄ d̄^T + Cov(d)``). The *consistency* term wants
``w^T s_i + 2b ≈ 1``, which a free bias can satisfy in expectation — only
the **spread** of ``w^T s_i`` is penalized, hence the centered ``S``.

CCS's linearized objective is, up to constants, ``w^T D w − w^T S w``.
DRC takes the top eigenvector of ``D − S`` as the probe direction. RRC
instead solves the generalized eigenproblem ``D w = λ S w``, which requires
whitening by ``S^{-1/2}`` — usually ill-conditioned on activation
covariances. We use DRC for that reason.

Sign ambiguity (eigenvectors are signed up to ±) is resolved on the
training split by matching the majority label, exactly as in CCS.

The rank-reduction preamble (SVD of [A; B] to find the at-most-(2n-1)-dim
subspace where any nonzero-eigenvalue eigenvector can live), the
standard return-dict packing, and the fit tail (sign resolution + bias +
scoring) are shared with :mod:`probes.rrc` and live in :mod:`probes.base`.
"""

from __future__ import annotations

import numpy as np
import torch

from .base import (
    ProbeResult,
    _empty_spectrum,
    _fit_from_direction,
    _pack_spectrum,
    _rank_reduced_AB,
)


def compute_drc_spectrum(
    acts_true: torch.Tensor, acts_false: torch.Tensor
) -> dict:
    """Compute the (rank-truncated) DRC eigenspectrum on paired activations.

    Mathematically the eigenproblem is ``(D - S) v = λ v`` on a ``d × d``
    matrix where ``D`` is the uncentered second moment of differences
    ``x⁺ - x⁻`` and ``S`` is the centered covariance of sums ``x⁺ + x⁻``.
    But ``D`` has rank ≤ ``n`` and ``S`` has rank ≤ ``n − 1`` (centering
    removes one dimension), so when the number of pairs ``n`` is much
    smaller than ``d`` only ``r = min(d, 2n − 1)`` eigenvalues are nonzero —
    the rest are exact zero, and storing the corresponding null-space
    eigenvectors wastes disk.

    We exploit this by working in the column span of the rows of
    ``A = D_stack / √n`` and ``B = S_stack^c / √n``: a thin SVD of
    ``Z = [A; B] ∈ ℝ^{2n × d}`` yields an orthonormal basis ``V ∈ ℝ^{d × r}``
    for that span (handled by :func:`probes.base._rank_reduced_AB`). Any
    eigenvector with nonzero eigenvalue lies in ``range(V)``, so we work in
    the reduced subspace,

        Ã = A V ∈ ℝ^{n × r},    B̃ = B V ∈ ℝ^{n × r},
        M̃ = Ã^T Ã − B̃^T B̃ ∈ ℝ^{r × r},

    solve ``eigh(M̃) → (λ_k, α_k)``, and lift each ``α_k ∈ ℝ^r`` back to the
    full space via ``v_k = V α_k ∈ ℝ^d``. This produces exactly the same
    ``r`` nonzero eigenpairs of ``D − S`` as the naïve full-``d × d`` solve.

    The returned ``eigenvalues`` are sorted descending and ``eigenvectors``
    are reordered to match (column ``k`` is the eigenvector for
    ``eigenvalues[k]``). Sign of each eigenvector is whatever numpy returns
    (eigenvectors are signed up to ±; resolve from labels downstream).

    Returns a dict with these keys (all CPU tensors):
      - ``eigenvalues``: (r,) float64    — rank-r subset, sorted descending
      - ``eigenvectors``: (d, r) float32 — columns are eigenvectors
      - ``sum_mean``: (d,) float32       — mean of x⁺+x⁻ (centering used for S)
      - ``n_pairs``: int                 — pairs that went into the eigenproblem
      - ``d_model``: int                 — full activation dimension
      - ``rank``: int                    — number of nonzero eigenpairs returned

    The matrices ``D`` and ``S`` are not saved: they are trivially
    reconstructible from the activations and ``sum_mean``, and would each
    cost ``d² · 4`` bytes — far more than the activations themselves when
    ``n ≪ d``.
    """
    setup = _rank_reduced_AB(acts_true, acts_false)
    if setup.rank == 0:
        return _empty_spectrum(setup.sum_mean, setup.n, setup.d)

    # Reduced eigenproblem in the rank-r subspace.
    M_red = setup.A_red.T @ setup.A_red - setup.B_red.T @ setup.B_red  # (r, r)
    M_red = 0.5 * (M_red + M_red.T)                                    # symmetrize defensively
    eigvals_asc, alpha_asc = np.linalg.eigh(M_red)

    # Sort descending and lift α_k back to the full d-dim space.
    order = np.argsort(eigvals_asc)[::-1]
    eigvals = eigvals_asc[order]
    alpha = alpha_asc[:, order]
    eigvecs = setup.V @ alpha                                          # (d, r)

    return _pack_spectrum(eigvals, eigvecs, setup.sum_mean, setup.n, setup.d)


class DRCProbe:
    name = "drc"

    @classmethod
    def fit(
        cls,
        acts_true: torch.Tensor,
        acts_false: torch.Tensor,
        *,
        train_idx: np.ndarray,
        test_idx: np.ndarray,
    ) -> ProbeResult:
        spectrum = compute_drc_spectrum(acts_true[train_idx], acts_false[train_idx])
        if spectrum["rank"] == 0:
            raise RuntimeError("DRC: degenerate inputs — no nonzero eigenpairs.")
        # Top eigenvector (largest λ of D - S). Same w the naïve full-d
        # ``_top_eigenvector(D - S)`` would return, modulo numeric noise.
        w = spectrum["eigenvectors"][:, 0].numpy().astype(np.float64)
        return _fit_from_direction(
            w, acts_true, acts_false, train_idx, test_idx, cls.name,
        )
