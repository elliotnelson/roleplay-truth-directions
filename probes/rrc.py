"""RRC (Ratio-Relative Contrast) probe.

Schouten & Bloem (2025), *LLM Probing with Contrastive Eigenproblems*,
also describe a *ratio* variant of the DRC eigenproblem. Where DRC takes
the top eigenvector of the additive contrast ``D − S``, RRC instead solves
the generalized eigenproblem

    D v = λ S v                   ⇔  λ = (v^T D v) / (v^T S v)

so each eigenvalue is the **ratio** of projected difference-second-moment
to projected sum-variance. The top RRC eigenvector is the direction with
the largest contrastive signal *relative to* sum-spread noise. This is
the same quantity (inverted and squared) plotted in panel 3 of
``scripts/plot_eigenspectrum.py``::

    panel-3 ratio = sqrt(v^T S v / v^T D v) = 1 / sqrt(λ_RRC)

so the best RRC direction corresponds to the smallest value of that panel.

D and S are defined exactly as in DRC (see ``probes/drc.py``):

    D = (1/n) Σ_i d_i d_i^T          # uncentered second moment of x⁺-x⁻
    S = (1/n) Σ_i s_i s_i^T          # centered covariance of x⁺+x⁻

Rank handling. ``D`` has rank ≤ n and ``S`` has rank ≤ n−1, so the
generalized problem ``D v = λ S v`` is well-posed only on the column span
of ``S``. We therefore reduce twice:

1. To the rank-r subspace ``V`` (d × r) spanned by ``[A; B]`` rows (the
   same SVD basis used by DRC, computed by
   :func:`probes.base._rank_reduced_AB`) — ``r ≤ 2n − 1``.
2. To the column span ``W`` (r × r_S) of ``S_red = B̃^T B̃`` — ``r_S ≤ n − 1``.

In the W-basis, ``S_W = W^T S_red W ≻ 0`` and we whiten by ``S_W^{-1/2}``
to convert the generalized problem to a standard symmetric one, solve via
``np.linalg.eigh``, and lift back ``v_k = V W α_k``.

Sign ambiguity is resolved on the training split, identical to DRC. The
rank-reduction preamble, packing, and fit tail are all shared with
:mod:`probes.drc` via :mod:`probes.base`.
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


def compute_rrc_spectrum(
    acts_true: torch.Tensor, acts_false: torch.Tensor
) -> dict:
    """Compute the (rank-truncated) RRC eigenspectrum on paired activations.

    Solves the generalized eigenproblem ``D v = λ S v`` restricted to the
    column span of ``S`` (where it is well-posed). See module docstring for
    the rationale. Returned dict matches ``compute_drc_spectrum`` key-for-key
    so downstream tooling (plotting, sign resolution, file format) works
    unchanged. The only behavioral difference is that ``rank`` here is
    bounded by ``n − 1`` rather than ``2n − 1``, since directions in the
    null space of ``S`` are dropped (their ratio would diverge).

    Returns a dict with these keys (all CPU tensors):
      - ``eigenvalues``: (r_S,) float64    — ratios λ_k, sorted descending
      - ``eigenvectors``: (d, r_S) float32 — columns are eigenvectors
      - ``sum_mean``: (d,) float32         — mean of x⁺+x⁻ (centering used for S)
      - ``n_pairs``: int                   — pairs that went into the eigenproblem
      - ``d_model``: int                   — full activation dimension
      - ``rank``: int                      — number of finite-eigenvalue pairs (= r_S)
    """
    setup = _rank_reduced_AB(acts_true, acts_false)
    if setup.rank == 0:
        # Pathological: zero activations or fully-collinear pos/neg.
        return _empty_spectrum(setup.sum_mean, setup.n, setup.d)

    D_red = setup.A_red.T @ setup.A_red                # (r, r)
    S_red = setup.B_red.T @ setup.B_red                # (r, r)
    D_red = 0.5 * (D_red + D_red.T)
    S_red = 0.5 * (S_red + S_red.T)

    # ---- Step 2: column span W of S_red (where the ratio is finite). -------
    s_eigvals, s_eigvecs = np.linalg.eigh(S_red)       # ascending
    if s_eigvals.size == 0 or s_eigvals[-1] <= 0.0:
        return _empty_spectrum(setup.sum_mean, setup.n, setup.d)
    tol_s = s_eigvals[-1] * S_red.shape[0] * np.finfo(s_eigvals.dtype).eps
    keep = s_eigvals > tol_s                           # boolean over (r,)
    s_eigvals_pos = s_eigvals[keep]                    # (r_S,)
    W = s_eigvecs[:, keep]                             # (r, r_S)

    # ---- Step 3: whiten S in the W-basis and solve the standard problem. ---
    # S_W is diagonal with entries s_eigvals_pos by construction, so
    # S_W^{-1/2} = diag(s_eigvals_pos ** -0.5).
    s_inv_sqrt = 1.0 / np.sqrt(s_eigvals_pos)          # (r_S,)
    D_W = W.T @ D_red @ W                              # (r_S, r_S)
    D_W = 0.5 * (D_W + D_W.T)
    M = (s_inv_sqrt[:, None] * D_W) * s_inv_sqrt[None, :]  # S_W^{-1/2} D_W S_W^{-1/2}
    M = 0.5 * (M + M.T)

    eigvals_asc, beta_asc = np.linalg.eigh(M)          # ascending
    # Map β (eigvecs of whitened M) back to α (eigvecs of generalized problem)
    # via α = S_W^{-1/2} β. Then lift to the original d-space: v = V W α.
    order = np.argsort(eigvals_asc)[::-1]
    eigvals = eigvals_asc[order]
    beta = beta_asc[:, order]
    alpha = s_inv_sqrt[:, None] * beta                 # (r_S, r_S)
    eigvecs = setup.V @ (W @ alpha)                    # (d, r_S)

    return _pack_spectrum(eigvals, eigvecs, setup.sum_mean, setup.n, setup.d)


class RRCProbe:
    name = "rrc"

    @classmethod
    def fit(
        cls,
        acts_true: torch.Tensor,
        acts_false: torch.Tensor,
        *,
        train_idx: np.ndarray,
        test_idx: np.ndarray,
    ) -> ProbeResult:
        spectrum = compute_rrc_spectrum(acts_true[train_idx], acts_false[train_idx])
        if spectrum["rank"] == 0:
            raise RuntimeError("RRC: degenerate inputs — no finite-ratio eigenpairs.")
        # Top eigenvector (largest ratio λ).
        w = spectrum["eigenvectors"][:, 0].numpy().astype(np.float64)
        return _fit_from_direction(
            w, acts_true, acts_false, train_idx, test_idx, cls.name,
        )
