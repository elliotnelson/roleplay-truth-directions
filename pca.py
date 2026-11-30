"""PCA over activation-shaped matrices, shared by everything in the repo that fits one.

One implementation of the same few decisions — centre, decompose, report the
explained variance, project rows back into the basis — so the plots
(``scripts/plot_activations.py``, top-2 of a cloud of activations) and the
difference-vector analysis (``scripts/difference_pca.py``, top-K of the
asserts=true minus asserts=false displacements) cannot drift apart in what "the
PCA" means.

What it is careful about, since these matrices are activations:

* **dtype** — rows may be stored bf16 (a multi-position run's tensor is tens of
  GB, see :class:`activations.MultiPositionActivations`), which numpy cannot
  hold. Everything is upcast to float32 at the point of use and never as a copy
  of the whole tensor: the fit sees only its (possibly subsampled) rows, and
  :meth:`PCAFit.project` walks the rest in chunks.
* **size** — ``max_fit_rows`` caps how many rows enter the decomposition. The
  leading components of a cloud this size are stable long before every row is in
  the SVD, and every row is projected either way. The explained-variance ratios
  are then over the rows the fit SAW, which is what makes them add to one.
* **determinism** — the randomized solver is seeded from ``seed`` with the global
  torch RNG state saved and restored around it, so a fit is reproducible and
  nothing else in the process has its stream perturbed.
* **signs** — a component's sign is arbitrary out of the solver.
  :func:`sign_align` fixes it against a reference vector so two runs (or two
  layers) can be compared; callers that care call it with whatever their basis
  should point along.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

# Chunk size for projecting rows that never entered the fit. Big enough that the
# matmul dominates the loop, small enough that the float32 upcast of a chunk is
# never the memory high-water mark.
PROJECT_CHUNK = 8192


@dataclass
class PCAFit:
    """The result of :func:`fit_pca`: an orthonormal basis plus what it explains.

    ``components`` is (k, d) with ORTHONORMAL ROWS in descending order — row i is
    PC(i+1) — which is the layout every direction in this repo uses (a probe's
    ``direction``, a category mass mean's ``theta``), so a cosine against one is
    a plain dot product. ``mean`` is the mean of the fitted rows and is computed
    whether or not the fit centred; ``explained_variance_ratio`` is over the
    matrix actually decomposed (centred or not).
    """

    components: torch.Tensor                  # (k, d), float32
    singular_values: torch.Tensor             # (k,)
    explained_variance_ratio: torch.Tensor    # (k,)
    cumulative_variance_ratio: torch.Tensor   # (k,)
    mean: torch.Tensor                        # (d,)
    centered: bool
    total_variance: float
    n_rows: int
    n_fit_rows: int
    d_model: int

    @property
    def n_components(self) -> int:
        return int(self.components.shape[0])

    def project(self, X, *, chunk: int = PROJECT_CHUNK) -> torch.Tensor:
        """Coordinates of ``X`` (n, d) in this basis, as (n, k) float32.

        Centred exactly as the fit was, so the coordinates of the fitted rows are
        the decomposition's own scores. Walked in chunks: ``X`` may be a bf16
        tensor far larger than the rows the fit saw.
        """
        n = int(X.shape[0])
        out = torch.empty((n, self.n_components), dtype=torch.float32)
        basis = self.components.transpose(0, 1)          # (d, k)
        for lo in range(0, n, chunk):
            hi = min(lo + chunk, n)
            rows = X[lo:hi].to(torch.float32)
            if self.centered:
                rows = rows - self.mean
            out[lo:hi] = rows @ basis
        return out


def fit_pca(X, *, n_components: int, center: bool = True,
            max_fit_rows: int | None = None, seed: int = 0) -> PCAFit:
    """Top-``n_components`` PCA of ``X`` (n, d).

    ``center=False`` decomposes the raw second moment instead, whose leading
    component is essentially the mean direction — the right choice when the
    shared displacement of the rows is itself the object of interest rather than
    a nuisance offset. ``mean`` is returned either way.

    ``n_components`` is capped at the rank available (``min(n_fit_rows, d)``);
    asking for more is not an error. Exact (a full SVD) for a matrix small
    enough that the exact decomposition is the cheaper thing to do, and
    randomized (``torch.pca_lowrank``, accurate well past the components kept and
    a few passes rather than a full decomposition) above that.
    """
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError(f"fit_pca needs a non-empty (n, d) matrix, got "
                         f"{tuple(X.shape)}.")
    n, d = int(X.shape[0]), int(X.shape[1])

    if max_fit_rows is not None and n > max_fit_rows:
        rng = np.random.default_rng(seed)
        fit_idx = np.sort(rng.choice(n, size=int(max_fit_rows), replace=False))
        M = X[torch.as_tensor(fit_idx, dtype=torch.long)].to(torch.float32)
    else:
        M = X.to(torch.float32)
    n_fit = int(M.shape[0])

    mean = M.mean(dim=0)
    if center:
        M = M - mean

    rank_cap = min(n_fit, d)
    k = max(1, min(int(n_components), rank_cap))
    q = min(rank_cap, k + 10)
    if rank_cap <= max(4 * q, 128):
        _, S, Vh = torch.linalg.svd(M, full_matrices=False)
        V = Vh.transpose(0, 1)
    else:
        # torch.pca_lowrank draws its projection from the global RNG; seed it and
        # put the caller's stream back the way it was.
        state = torch.random.get_rng_state()
        try:
            torch.manual_seed(seed)
            _, S, V = torch.pca_lowrank(M, q=q, center=False, niter=4)
        finally:
            torch.random.set_rng_state(state)

    components = V[:, :k].transpose(0, 1).contiguous()    # (k, d)
    svals = S[:k].contiguous()
    total = float((M ** 2).sum())
    evr = (svals ** 2) / total if total > 0 else torch.zeros_like(svals)

    return PCAFit(
        components=components,
        singular_values=svals,
        explained_variance_ratio=evr,
        cumulative_variance_ratio=torch.cumsum(evr, dim=0),
        mean=mean,
        centered=bool(center),
        total_variance=total,
        n_rows=n,
        n_fit_rows=n_fit,
        d_model=d,
    )


def sign_align(fit: PCAFit, reference) -> PCAFit:
    """Flip each component to have a non-negative overlap with ``reference``.

    The solver's sign is arbitrary, so without this a rerun (or the next layer)
    can return the same basis with axes mirrored and every reported cosine
    negated. Components exactly orthogonal to the reference — where that rule
    says nothing — fall back to "largest-magnitude coordinate positive", which is
    at least a function of the component itself.

    Mutates and returns ``fit``: the components are the fit, and a half-flipped
    copy of them is never something a caller wants.
    """
    ref = torch.as_tensor(reference, dtype=torch.float32).reshape(-1)
    overlap = fit.components @ ref
    for i in range(fit.components.shape[0]):
        s = float(overlap[i])
        if s == 0.0:
            j = int(torch.argmax(fit.components[i].abs()))
            s = float(fit.components[i, j])
        if s < 0:
            fit.components[i] = -fit.components[i]
    return fit
