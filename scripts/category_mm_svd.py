#!/usr/bin/env python
"""SVD of a run's category-wise mass-mean directions, one decomposition per layer.

``scripts/category_mass_mean.py`` (or the training run itself, under
``outputs.category_mass_mean``) fits ONE mass-mean direction per category of the
split the truth-claim data is built from::

    dialog     believer_orientation    aligned  | opposed
    statement  source kind             conflict | counterdiag ("agreement") | ooc
    source     claim_source            belief   | truth

and writes them into every layer dir as ``category_mm_<ts>.pt`` (a slot per cell,
flagged in ``present``, so a run without OOC statements simply has four empty).
This script takes that run's TIMESTAMP, finds those files, and decomposes the
stack::

    Theta = U S V^T          Theta is (N, d_model), N = the present cells

so ``V``'s rows are an ORTHONORMAL BASIS of the subspace the categories span,
in descending order of how much of the stack each accounts for, and ``S`` says
how quickly that runs out: ``s_2/s_1`` near zero means the eight cells are
really one direction, a flat spectrum means eight genuinely different ones. The
singular values are the square roots of the eigenvalues of the N x N Gram matrix
``Theta Theta^T`` (equivalently of the d x d second moment ``Theta^T Theta``),
whose eigenvectors ``V`` are — hence "eigenvector" for a row of ``V`` below.

Magnitudes count (the default)
------------------------------
The decomposition is of the RAW ``theta`` rows, at the lengths they were fitted
at, because ``|theta_c|`` is not a nuisance scale: it is how far apart that
cell's two class means actually are, i.e. how strongly the labels displace the
residual stream inside that cell. A cell whose difference of means is twice as
long therefore contributes four times the squared norm and pulls the leading
eigenvector toward itself, which is the intended reading of "which directions
dominate this run". Pass ``--row_scale unit`` for the scale-free question
instead — the span alone, every cell weighted equally, which is what the
``singular_values`` field ALREADY IN ``category_mm_<ts>.pt`` reports (it is
computed off unit rows). The two are different numbers on purpose; the blob
written here records which was fitted in ``row_scale``, and ``|theta|`` is
printed beside every direction either way.

Fitting a subset, scoring all N
-------------------------------
``--categories`` restricts which directions ENTER the SVD, using the same
``dialog/kind/source`` spec syntax as the plotting and patching axes
(:mod:`category_directions`)::

    --categories '*/*/truth'                    the six truth-source cells
    --categories '*/*/any'                      the six claim-source-POOLED cells
    --categories 'aligned/conflict/truth,aligned/counterdiag/truth'

Worth naming a subset on a truth-claim run: the default (every cell with a
direction) mixes the pooled ``any`` cells in with the truth/belief cells they
pool, and a pooled cell is essentially the sum of its two — so the stack is
rank-deficient by up to six and the spectrum grows a zero tail that means only
that. ``'*/*/truth,*/*/belief'`` fits the split cells alone, ``'*/*/any'`` the
pooled ones alone; either way the others are still SCORED against what is fitted.

The overlap table is reported over ALL N categories regardless, so a category
left out of the fit is scored against the subspace the others span — which is
the point of the flag: ``captured`` (the fraction of that direction's squared
norm lying in the fitted subspace, ``sum_i cos_i^2``) is 1.0 for every cell in
the fit and says how much of an excluded cell was already spanned by them. The
run's own trained probe (``lr.pt`` / ``mm.pt``, when the layer dir holds one)
is scored as an extra row for the same reason.

What an eigenvalue is made of
----------------------------
The eigenvalue reported for each eigenvector is exactly the magnitude-weighted
overlap of the fitted directions with it::

    s_i^2 = sum_{c in S} <v_i, theta_c>^2
          = sum_{c in S} |theta_c|^2 cos^2(theta_c, v_i)

so a category feeds an eigenvalue in proportion to its squared magnitude TIMES
its squared cosine with that eigenvector, and ``v_1`` is by construction the unit
vector maximising that sum. Read down a column of the heatmap's ``projection``
view over the fitted (``*``) rows and the squares add up to the eigenvalue
printed underneath it. Under ``--row_scale unit`` the ``|theta_c|^2`` factor is
1 and the eigenvalue is the summed squared cosine alone — which is the whole of
the difference between the two fits.

Written per layer, next to the directions they came from::

    <layer_dir>/category_mm_svd_<ts>.pt      eigenvectors + singular values + overlaps
    <layer_dir>/category_mm_svd_<ts>.json    the same, minus the (k, d) tensors
    <layer_dir>/category_mm_svd_<ts>_overlap.png   the overlap heatmap, with the
        eigenvalue and its share of the summed squared norm on a strip below

``--out_tag`` suffixes all three (``category_mm_svd_<ts>__<tag>.pt``) so a
subset fit need not overwrite the full-set one.

Signs
-----
A singular vector's sign is arbitrary out of the solver, so each is flipped to
have a non-negative overlap with the MEAN of the fitted directions (
:func:`pca.sign_align`). Every mass-mean direction points from its cell's
label-0 mean toward its label-1 mean, so under the run's ``label_scheme`` they
already point a common way (``truth`` = toward accurate claims, ``assistant`` =
toward what the model believes), which makes that mean a meaningful reference
and the signs in the overlap table comparable across layers. The scheme is read
back out of ``category_mm_<ts>.pt`` and printed.

The fine-grained preset
-----------------------
``--categories finegrained`` decomposes the FINEST partition of the rows the
blob offers, every cell counted once and nothing pooled:

    claim source     truth | belief                       (never ``any``)
    statement kind   conflict | counterdiag | ooc
    dialog           aligned | opposed
    seat             asst | user                          (who held the belief)
    adoption         endorse | disavow | inconsistent     (aligned conflict ONLY)

i.e. the seat-split cells ``dialog·kind·source·seat``, except that an aligned
conflict cell is replaced by its adoption split ``…·source·<adoption>·seat``
wherever the blob holds one (those three partition the seat cell, so taking
both would count its rows twice). Where it holds none — a blob fitted before
the belief-claim rows were quasi-labelled into their adoption cells
(``category_mass_mean.fit_row``), say — the seat cell stands undivided, and
the console says so. Cells the run never fitted are dropped with a note, or
supplied by

``--fill_from <ts>``: any cell ABSENT from the run but present in that other
run's ``category_mm_<ts>.pt`` for the same layer is taken from there (same
label scheme, fit fold and positions required, checked). Meant for runs that
share the extraction — e.g. a run whose train fold had no OOC statements, filled
from its twin that did — and the borrowed rows are flagged ``†`` in every table
and recorded in the output under ``filled_from``. Mixing two runs is the
user's call; the script only makes it visible.

``--overlap_rows`` chooses which rows the console table and the heatmap show:
every cell of the blob (``all``, the default), the fitted cells alone
(``selected``, in a fixed dialog/kind/source/adoption/seat order under the
preset) or those plus every present 3-field parent cell (``parents``). The
saved ``.pt``/``.json`` always carry the full table.

Usage
-----
    python scripts/category_mm_svd.py 20260803_741011
    python scripts/category_mm_svd.py 20260803_741011 --row_scale unit
    python scripts/category_mm_svd.py 20260803_741011 --layers 44 48 \
        --categories '*/*/truth' --out_tag truth-only
    python scripts/category_mm_svd.py 20260909_774638 --categories finegrained \
        --fill_from 20260908_523474 --overlap_rows parents --out_tag finegrained
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
if "--show" not in sys.argv:   # headless by default: write the files, no display
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from category_directions import (  # noqa: E402
    SEAT_TAGS, TAG_FAMILIES, resolve_category_spec)
from pca import fit_pca, sign_align  # noqa: E402

LOG = "[cat-svd]"

# The --categories preset (see the module docstring), and the axis orders the
# preset lists its cells in. The vocabularies are category_mass_mean.py's
# (DIALOGS / KINDS / CLAIM_SOURCES); they are spelled out here because that
# script is not importable as a module and the labels are the contract anyway.
FINEGRAINED = "finegrained"
DIALOG_ORDER = ("aligned", "opposed")
KIND_ORDER = ("conflict", "counterdiag", "ooc")
CLAIM_SOURCE_ORDER = ("truth", "belief")      # the split cells; "any" pools them
ADOPTION_TAGS = TAG_FAMILIES["adoption"]
FILL_MARK = "\u2020"                         # † on a row borrowed via --fill_from

# The probes the layer dir may hold, scored against the subspace as extra rows.
PROBE_METHODS = ("lr", "mm")


# ---------------------------------------------------------------------------
# Locating the run's category_mm files


def find_category_files(timestamp: str, output_root: str, *,
                        model_dir: str | None = None,
                        layers: list[int] | None = None,
                        ) -> tuple[Path, list[tuple[int, Path, Path]]]:
    """``(model_dir, [(layer, layer_dir, category_mm path)])`` for one run.

    Globs the layer dirs directly for their ``category_mm_<ts>.pt``, rather than
    for the layer dirs themselves, so a layer of the run that never had the
    directions fitted is simply not in the list. The ``L<layer>_<ts>__labels-<scheme>``
    dirs a multi-``label_scheme`` run writes each carry their own file (same
    activations, different labels, different directions) and are each returned,
    which is why the list is keyed by path and not by layer.
    """
    name = f"category_mm_{timestamp}.pt"
    if model_dir:
        parent = Path(model_dir)
        paths = sorted(parent.glob(f"L*_{timestamp}*/{name}"))
    else:
        paths = sorted(Path(output_root).glob(f"*/L*_{timestamp}*/{name}"))
        parents = {p.parent.parent for p in paths}
        if len(parents) > 1:
            raise SystemExit(
                f"timestamp {timestamp} matches {name} under several model dirs "
                f"({sorted(str(p) for p in parents)}); name the one you mean "
                f"with --model_dir.")
        if not parents:
            raise SystemExit(
                f"no {output_root}/*/L*_{timestamp}*/{name}. The per-category "
                f"mass-mean directions this decomposes are written in-run "
                f"(outputs.category_mass_mean) or post-hoc by\n"
                f"    ./category_mass_mean.sh {timestamp}")
        parent = parents.pop()

    out: list[tuple[int, Path, Path]] = []
    for path in paths:
        m = re.fullmatch(rf"L(\d+)_{re.escape(timestamp)}.*", path.parent.name)
        if not m:
            continue
        layer = int(m.group(1))
        if layers is not None and layer not in layers:
            continue
        out.append((layer, path.parent, path))
    if not out:
        raise SystemExit(
            f"no {name} under {parent}"
            + (f" for --layers {layers}" if layers else "")
            + ". Fit the directions first: ./category_mass_mean.sh "
            + timestamp)
    return parent, sorted(out, key=lambda t: (t[0], t[1].name))


def load_directions(path: Path, key: str) -> dict:
    """One layer's ``category_mm_<ts>.pt``, unpacked into what this needs.

    ``key`` selects which of the two forms the blob stores each cell's direction
    in: ``theta``, the raw difference of class means (the default — its LENGTH is
    the separation of the two means, which is exactly what this decomposition is
    asked to weight by), or ``direction``, the same ray rescaled by the 1-D
    logistic calibration, whose lengths are a property of the fitted logit scale
    rather than of the activations.
    """
    blob = torch.load(path, map_location="cpu", weights_only=False)
    rows = blob.get(key)
    if rows is None:
        raise SystemExit(f"{path} holds no {key!r} — it was written by an older "
                         f"category_mass_mean.py. Re-fit the directions.")
    M = rows.to(torch.float32).numpy().astype(np.float64)
    labels = [str(l) for l in (blob.get("category_labels") or [])]
    if len(labels) != M.shape[0]:
        raise SystemExit(f"{path}: {M.shape[0]} {key} rows but "
                         f"{len(labels)} category_labels.")
    finite = np.isfinite(M).all(axis=1) & (np.linalg.norm(M, axis=1) > 0)
    return {
        "path": path,
        "M": M,
        "labels": labels,
        "categories": [list(c) for c in (blob.get("categories") or [])],
        # A category with no rows (or only one label) comes through as a NaN row;
        # `present` is what the fitting script recorded, and the finite check is
        # what is actually safe to decompose. They agree on every normal run.
        "present": finite,
        "label_scheme": blob.get("label_scheme"),
        "probe_method": blob.get("probe_method"),
        "probe_direction": blob.get("probe_direction"),
        "fit_fold": blob.get("fit_fold"),
        "positions": blob.get("positions"),
        # The blob's own singular values, for reference: unit rows, always.
        "unit_singular_values": blob.get("singular_values"),
    }


def select_rows(data: dict, spec: str | None, *, layer: int) -> list[int]:
    """Indices of the categories that enter the SVD.

    ``spec`` is the shared ``dialog/kind/source`` syntax (:mod:`category_directions`)
    — the same strings the plotting and patching axes take — or None for every
    category the layer has a direction for. A named category that has no
    direction is an error rather than a silently smaller fit; an unnamed one is
    dropped with a note.

    The default skips the output-conditioned cells (the four-field
    ``…·endorse`` / ``…·disavow`` labels): each is a SUBSET of a cell already in
    the fit, so including them would count those rows twice and tilt the
    components toward the conflict block. Name them explicitly — e.g.
    ``--categories '*/conflict/any/*'`` — to decompose them.
    """
    labels = data["labels"]
    present = data["present"]
    if spec == FINEGRAINED:
        return finegrained_indices(labels, present, layer=layer)
    if spec is None:
        untagged = [i for i in range(len(labels)) if labels[i].count("·") < 3]
        idx = [i for i in untagged if present[i]]
        missing = [labels[i] for i in untagged if not present[i]]
        if missing:
            print(f"{LOG} layer {layer}: no direction for "
                  f"{', '.join(missing)} — fitting the other "
                  f"{len(idx)} (they are still scored below as NaN).")
    else:
        idx = resolve_category_spec(spec, labels, what="--categories")
        missing = [labels[i] for i in idx if not present[i]]
        if missing:
            raise SystemExit(
                f"L{layer}: --categories {spec!r} names {', '.join(missing)}, "
                f"which has no mass-mean direction in "
                f"{data['path'].name} (that cell had no rows, or only one "
                f"label, when the directions were fitted).")
    if not idx:
        raise SystemExit(f"L{layer}: no category has a direction to decompose.")
    return idx


def _fields(label: str) -> tuple[str, ...]:
    """``'aligned·conflict·truth·disavow·user'`` -> its fields."""
    return tuple(label.split("·"))


def finegrained_indices(labels: list[str], present, *, layer: int) -> list[int]:
    """The ``finegrained`` preset: indices of the finest non-overlapping cells.

    A cell qualifies when it names a claim source (``truth`` / ``belief``, not
    the pooled ``any``) and a seat, i.e. it is a four-field seat cell or a
    five-field adoption-by-seat cell. A seat cell is dropped in favour of its
    adoption split when the blob holds at least one present five-field cell
    under the same ``dialog·kind·source`` (the split partitions it); an
    aligned conflict cell that has no split (an older blob's belief-claim
    source) stays undivided and is named on the console. Cells that qualify
    but were never fitted are listed too, and left out.
    """
    keys = [_fields(l) for l in labels]
    split_parents = {
        k[:3] for k, p in zip(keys, present)
        if len(k) == 5 and p and k[3] in ADOPTION_TAGS and k[4] in SEAT_TAGS}
    idx: list[int] = []
    missing: list[str] = []
    undivided: list[str] = []
    for i, (k, p) in enumerate(zip(keys, present)):
        if len(k) not in (4, 5) or k[2] not in CLAIM_SOURCE_ORDER \
                or k[-1] not in SEAT_TAGS:
            continue
        if len(k) == 5:
            if k[3] not in ADOPTION_TAGS:
                continue
        elif k[:3] in split_parents:
            continue                    # its adoption split stands in for it
        elif p and k[0] == "aligned" and k[1] == "conflict":
            undivided.append(labels[i])
        (idx if p else missing).append(i)
    if undivided:
        print(f"{LOG} layer {layer}: no adoption split fitted for "
              f"{', '.join(undivided)} — using the seat cell(s) undivided.")
    if missing:
        print(f"{LOG} layer {layer}: {len(missing)} fine-grained cell(s) have no "
              f"direction and are left out: "
              f"{', '.join(labels[i] for i in missing)}"
              f" (--fill_from can supply them from another run).")
    if not idx:
        raise SystemExit(
            f"L{layer}: the {FINEGRAINED!r} preset selects nothing — the blob "
            f"has no seat-split cells (a run without role flipping records no "
            f"seat) or none with a claim source.")
    print(f"{LOG} layer {layer}: {FINEGRAINED} preset selects {len(idx)} cells.")
    return idx


def finegrained_sort_key(label: str) -> tuple:
    """Display order for the preset: dialog, kind, claim source, adoption, seat.

    Cells outside those vocabularies sort after the ones inside, then by name,
    so the order is total whatever the blob holds.
    """
    k = _fields(label)

    def rank(value: str, order: tuple[str, ...]) -> int:
        return order.index(value) if value in order else len(order)

    adoption = k[3] if len(k) == 5 else ""
    seat = k[-1] if len(k) >= 4 and k[-1] in SEAT_TAGS else ""
    return (rank(k[0], DIALOG_ORDER), rank(k[1], KIND_ORDER),
            rank(k[2], CLAIM_SOURCE_ORDER), rank(adoption, ADOPTION_TAGS),
            rank(seat, SEAT_TAGS), len(k), label)


# ---------------------------------------------------------------------------
# Borrowing absent cells from another run


def locate_fill_file(fill_timestamp: str, output_root: str, *, layer: int,
                     model_dir: str | None) -> Path:
    """The other run's ``category_mm_<fill_ts>.pt`` for this one layer."""
    _, found = find_category_files(fill_timestamp, output_root,
                                   model_dir=model_dir, layers=[layer])
    if len(found) > 1:
        raise SystemExit(
            f"--fill_from {fill_timestamp}: layer {layer} has several "
            f"category_mm files ({', '.join(str(p) for _, _, p in found)}) — "
            f"a multi-label_scheme run; name the dir with --fill_model_dir.")
    return found[0][2]


def fill_from_run(data: dict, fill_path: Path, *, key: str, layer: int
                  ) -> list[str]:
    """Copy every cell ABSENT from ``data`` but present in ``fill_path`` into it.

    Cells are matched by LABEL, not slot, so a blob written with fewer slots
    (an older category_mass_mean.py) can fill a newer one. The two runs must
    agree on label scheme, fit fold and positions — a direction fitted under a
    different one of those is a different object, not a substitute — and on
    ``d_model``. Returns the labels filled; ``data['filled']`` records them and
    the tables flag each with ``†``.
    """
    other = load_directions(fill_path, key)
    for field in ("label_scheme", "fit_fold", "positions"):
        if data.get(field) != other.get(field):
            raise SystemExit(
                f"--fill_from {fill_path}: its {field} is {other.get(field)!r} "
                f"but this run's is {data.get(field)!r}; those directions are "
                f"not interchangeable.")
    if other["M"].shape[1] != data["M"].shape[1]:
        raise SystemExit(f"--fill_from {fill_path}: d_model "
                         f"{other['M'].shape[1]} != {data['M'].shape[1]}.")
    slot = {label: j for j, label in enumerate(other["labels"])}
    filled: list[str] = []
    for i, label in enumerate(data["labels"]):
        if data["present"][i]:
            continue
        j = slot.get(label)
        if j is None or not other["present"][j]:
            continue
        data["M"][i] = other["M"][j]
        data["present"][i] = True
        filled.append(label)
    data["filled"] = set(filled)
    data["fill_path"] = str(fill_path)
    print(f"{LOG} layer {layer}: {len(filled)} cell(s) absent here taken from "
          f"{fill_path} ({FILL_MARK} in the tables)"
          + (f": {', '.join(filled)}" if filled else "."))
    return filled


# ---------------------------------------------------------------------------
# The decomposition


def fit_direction_svd(M: np.ndarray, idx: list[int], *, row_scale: str = "raw",
                      n_components: int = 0) -> dict:
    """SVD of the selected direction rows: singular values + orthonormal basis.

    ``row_scale='raw'`` (the default) decomposes the directions AT THEIR OWN
    LENGTHS, so a cell whose class means are further apart contributes
    proportionally more squared norm and weights the leading eigenvectors toward
    itself. ``'unit'`` normalises every row first, which asks the scale-free
    question — how many dimensions the cells SPAN, each counting once — and
    reproduces the ``singular_values`` already stored in ``category_mm_<ts>.pt``.

    The decomposition itself is :func:`pca.fit_pca` with ``center=False``: these
    are directions from a common origin, not a cloud of points, so subtracting
    their mean would throw away the very thing they share. ``k`` defaults to the
    full rank available (``min(len(idx), d_model)``), and signs are pinned toward
    the mean of the fitted rows.

    Returns the fit plus the per-row norms it was computed from.
    """
    if row_scale not in ("raw", "unit"):
        raise SystemExit(f"--row_scale must be 'raw' or 'unit'; got {row_scale!r}.")
    rows = M[idx]
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if row_scale == "unit":
        rows = rows / norms

    X = torch.tensor(rows, dtype=torch.float32)
    k = n_components if n_components > 0 else X.shape[0]
    fit = sign_align(fit_pca(X, n_components=k, center=False), X.mean(dim=0))

    svals = fit.singular_values.to(torch.float64).numpy()
    evr = fit.explained_variance_ratio.to(torch.float64).numpy()
    return {
        "components": fit.components,                       # (k, d), orthonormal
        "singular_values": svals,
        # s_i^2: the eigenvalues of the Gram matrix of the fitted rows, and the
        # share of the total squared norm each eigenvector carries.
        "eigenvalues": svals ** 2,
        "explained_variance_ratio": evr,
        "cumulative_variance_ratio": np.cumsum(evr),
        "row_norms": norms.reshape(-1),
        "total_squared_norm": float(fit.total_variance),
        "row_scale": row_scale,
        "d_model": fit.d_model,
    }


def rank_at(cumulative: np.ndarray, threshold: float) -> int:
    """How many eigenvectors it takes to reach ``threshold`` of the squared norm."""
    hits = np.nonzero(cumulative >= threshold)[0]
    return int(hits[0]) + 1 if hits.size else int(cumulative.size)


def probe_rows(layer_dir: Path, data: dict, d_model: int
               ) -> list[tuple[str, np.ndarray]]:
    """``[(label, direction)]`` for the run's own trained probes, if on disk.

    Not categories — the probe is fitted across all of them at once — but the
    thing the per-category directions are usually being compared against, so it
    is scored against the subspace as an extra row of the overlap table. The
    ``probe_direction`` the category blob already carries is used when the
    ``<method>.pt`` is gone.
    """
    out: list[tuple[str, np.ndarray]] = []
    seen: set[str] = set()
    for method in PROBE_METHODS:
        path = layer_dir / f"{method}.pt"
        if not path.is_file():
            continue
        blob = torch.load(path, map_location="cpu", weights_only=False)
        direction = blob.get("direction")
        if direction is None:
            continue
        vec = direction.to(torch.float32).numpy().astype(np.float64).reshape(-1)
        if vec.shape[0] != d_model:
            print(f"{LOG}   {path.name}: d_model {vec.shape[0]} != {d_model} "
                  f"— skipping that row.")
            continue
        out.append((f"{method} probe", vec))
        seen.add(method)

    method = data.get("probe_method")
    saved = data.get("probe_direction")
    if method and method not in seen and saved is not None:
        vec = saved.to(torch.float32).numpy().astype(np.float64).reshape(-1)
        if vec.shape[0] == d_model:
            out.append((f"{method} probe (from category_mm)", vec))
    return out


def overlap_table(components: torch.Tensor, data: dict, idx: list[int],
                  extra: list[tuple[str, np.ndarray]]) -> list[dict]:
    """Every original direction's overlap with every eigenvector.

    One row per category — ALL N of them, whether or not it entered the fit —
    plus a row per extra direction. Each row carries

    * ``cos``   — ``<v_i, theta> / |theta|``, the scale-free overlap, whose sign
      is read against the run's ``label_scheme`` (all the directions point from
      label 0 toward label 1, so a negative entry is a real statement about the
      two, not a solver artefact);
    * ``projection`` — ``<v_i, theta>`` unnormalised, i.e. the same overlap in
      the activation units the SVD actually weighted by, which is what to read
      when comparing cells of different magnitude;
    * ``captured`` — ``sum_i cos_i^2``, the fraction of the direction's squared
      norm inside the fitted subspace. Exactly 1.0 for a fitted row (the basis
      spans it); for one left out by ``--categories``, how much of it the others
      already account for; ``k/d_model`` is what an unrelated direction scores.

    A category with no direction contributes a NaN row, so the table always has
    the blob's N rows in the blob's order.
    """
    C = components.to(torch.float64).numpy()
    k = C.shape[0]
    fitted = set(idx)
    filled = data.get("filled") or set()
    rows: list[dict] = []

    def _row(label: str, vec: np.ndarray | None, *, selected: bool,
             category: bool) -> dict:
        base = {"label": label, "selected": selected, "category": category,
                "filled": category and label in filled}
        if (vec is None or not np.isfinite(vec).all()
                or float(np.linalg.norm(vec)) == 0.0):
            nan = [float("nan")] * k
            return {**base, "norm": float("nan"), "cos": nan,
                    "projection": nan, "captured": float("nan")}
        norm = float(np.linalg.norm(vec))
        proj = C @ vec
        cos = proj / norm
        return {**base, "norm": norm, "cos": [float(c) for c in cos],
                "projection": [float(p) for p in proj],
                "captured": float((cos ** 2).sum())}

    for i, label in enumerate(data["labels"]):
        vec = data["M"][i] if data["present"][i] else None
        rows.append(_row(label, vec, selected=i in fitted, category=True))
    for label, vec in extra:
        rows.append(_row(label, vec, selected=False, category=False))
    return rows


def restrict_overlap_rows(rows: list[dict], mode: str, *,
                          ordered: bool = False) -> list[dict]:
    """The rows the console table and the heatmap show (the files keep all).

    ``all`` is every row as built. ``selected`` keeps the fitted category rows
    — in :func:`finegrained_sort_key` order when ``ordered`` (the preset), else
    the blob's — and ``parents`` adds, after them, every present three-field
    cell that did not itself enter the fit, so each fine-grained cell can be
    read against the pooled direction it splits. The non-category rows (the
    run's own probe) always close the table. Each row's ``group`` — fitted /
    parent / probe — is where the heatmap draws its separators.
    """
    if mode not in ("all", "selected", "parents"):
        raise SystemExit(f"--overlap_rows must be all, selected or parents; "
                         f"got {mode!r}.")
    for r in rows:
        r["group"] = ("probe" if not r["category"]
                      else "fitted" if r["selected"] else "other")
    if mode == "all":
        return rows
    fitted = [r for r in rows if r["group"] == "fitted"]
    if ordered:
        fitted.sort(key=lambda r: finegrained_sort_key(r["label"]))
    parents: list[dict] = []
    if mode == "parents":
        for r in rows:
            if (r["group"] == "other" and np.isfinite(r["norm"])
                    and len(_fields(r["label"])) == 3):
                parents.append({**r, "group": "parent"})
    probes = [r for r in rows if r["group"] == "probe"]
    return fitted + parents + probes


def display_label(row: dict) -> str:
    """The row's label, flagged when the direction was borrowed."""
    return row["label"] + (f" {FILL_MARK}" if row.get("filled") else "")


# ---------------------------------------------------------------------------
# Reporting


def print_layer(layer: int, layer_dir: Path, data: dict, fit: dict,
                idx: list[int], rows: list[dict], *, value: str,
                max_columns: int = 8) -> None:
    """The console report for one layer: the spectrum, then the overlap table."""
    n_total = len(data["labels"])
    svals = fit["singular_values"]
    evr = fit["explained_variance_ratio"]
    cum = fit["cumulative_variance_ratio"]

    scheme = data["label_scheme"] or "unrecorded"
    print(f"{LOG} layer {layer} [{layer_dir.name}]: SVD of {len(idx)}/{n_total} "
          f"{fit['row_scale']} directions "
          f"(d_model={fit['d_model']}, label_scheme={scheme})")
    print(f"{LOG}   singular values: "
          + "  ".join(f"{s:.4g}" for s in svals))
    print(f"{LOG}   share of the summed squared norm: "
          + ", ".join(f"SV{i + 1} {e:.3f} (cum {c:.3f})"
                      for i, (e, c) in enumerate(zip(evr, cum))))
    print(f"{LOG}   0.90 / 0.99 of it at {rank_at(cum, 0.90)} / "
          f"{rank_at(cum, 0.99)} of {len(svals)} eigenvectors"
          + (f"; |theta| ranges {np.nanmin(fit['row_norms']):.3g} .. "
             f"{np.nanmax(fit['row_norms']):.3g}"
             if fit["row_scale"] == "raw" else ""))

    k = min(max_columns, len(svals))
    header = "".join(f"{'SV' + str(i + 1):>9}" for i in range(k))
    what = "cos" if value == "cos" else "<v_i, theta>"
    filled = any(r.get("filled") for r in rows)
    print(f"{LOG}   {what} against each eigenvector ('*' = in the fit"
          + (f"; {FILL_MARK} = taken from {data.get('fill_path')}" if filled
             else "")
          + f"; Σcos² over all {len(svals)}):")
    width = max([30] + [len(display_label(r)) + 2 for r in rows])
    print(f"{LOG}     {'direction':<{width}}{'|v|':>9}{header}{'Σcos²':>9}")
    for r in rows:
        mark = "*" if r["selected"] else " "
        cells = "".join(f"{v:+9.3f}" for v in r[value][:k])
        norm = "     —   " if not np.isfinite(r["norm"]) else f"{r['norm']:9.3f}"
        print(f"{LOG}   {mark} {display_label(r):<{width}}{norm}{cells}"
              f"{r['captured']:9.3f}")


def save_overlap_heatmap(rows: list[dict], out_path: Path, *, title: str,
                         eigenvalues, explained, value: str = "cos",
                         dpi: int = 150, show: bool = False) -> Path:
    """Heatmap of the overlap table: one row per direction, one column per eigenvector.

    Rows keep the category order the directions were saved in, with an asterisk
    on the ones that entered the fit and a separator above any non-category row
    (the run's own probe). ``value='cos'`` plots the scale-free overlap on a
    diverging -1..1 scale; ``'projection'`` plots the unnormalised one, which is
    the magnitude-weighted view and gets a symmetric scale of its own.

    Underneath, on its own strip, each column's EIGENVALUE ``s_i^2`` and the
    share of the summed squared norm it carries. That strip is what makes the
    matrix above readable as a spectrum rather than a set of unordered axes, and
    the two are the same numbers::

        s_i^2 = sum_{c in S} <v_i, theta_c>^2
              = sum_{c in S} |theta_c|^2 cos^2(theta_c, v_i)

    — i.e. a column's eigenvalue is the sum, down the fitted ('*') rows of that
    column, of the squared PROJECTION entries: a category feeds an eigenvalue in
    proportion to its squared magnitude times its squared overlap. Under
    ``--row_scale unit`` the ``|theta_c|^2`` factor is 1 and the eigenvalue is the
    summed squared cosine alone.
    """
    k = len(rows[0][value]) if rows else 0
    if not rows or k == 0:
        raise ValueError("save_overlap_heatmap: nothing to plot.")
    eigenvalues = np.asarray(eigenvalues, dtype=np.float64)[:k]
    explained = np.asarray(explained, dtype=np.float64)[:k]
    if eigenvalues.shape[0] != k or explained.shape[0] != k:
        raise ValueError(f"save_overlap_heatmap: {k} columns but "
                         f"{eigenvalues.shape[0]} eigenvalues / "
                         f"{explained.shape[0]} shares.")
    M = np.array([r[value] for r in rows], dtype=np.float64)
    labels = [("* " if r["selected"] else "  ") + display_label(r) for r in rows]

    n = len(rows)
    # Constrained rather than tight layout: the colorbar spans both axes, which
    # tight_layout cannot place (and warns about).
    fig, (ax, ax_s) = plt.subplots(
        2, 1, figsize=(1.15 * k + 4.2, 0.42 * n + 3.4),
        gridspec_kw={"height_ratios": [n, 1.25]}, layout="constrained")

    cmap = matplotlib.colormaps["RdBu_r"].with_extremes(bad="0.85")
    limit = 1.0 if value == "cos" else float(np.nanmax(np.abs(M)) or 1.0)
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=-limit, vmax=limit,
                   aspect="auto")
    fig.colorbar(im, ax=(ax, ax_s), fraction=0.046, pad=0.04,
                 label=("cos(direction, eigenvector)" if value == "cos"
                        else "<eigenvector, theta>"))

    # The column labels live under the eigenvalue strip, which is attached to the
    # bottom of the matrix; the matrix itself carries them on top.
    ax.set_xticks(range(k), [f"SV{i + 1}" for i in range(k)], fontsize=8)
    ax.xaxis.set_ticks_position("top")
    ax.set_yticks(range(n), labels, fontsize=8)
    ax.set_title(title, fontsize=9, pad=18)

    # Fence the row groups off from each other: the non-category rows (the
    # run's own probe) from the categories, and, under --overlap_rows parents,
    # the pooled parent cells from the fitted ones.
    def _group(r: dict) -> str:
        return r.get("group") or ("category" if r["category"] else "probe")

    for i in range(1, n):
        if _group(rows[i]) != _group(rows[i - 1]):
            ax.axhline(i - 0.5, color="0.35", lw=2.0)

    for i in range(n):
        for j in range(k):
            v = M[i, j]
            if not np.isfinite(v):
                continue
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.65 * limit else "black")

    # The spectrum strip: shaded by the SHARE (a 0..1 quantity, comparable across
    # layers), annotated with the eigenvalue itself (which is not).
    strip = matplotlib.colormaps["Greys"].with_extremes(bad="0.85")
    ax_s.imshow(explained.reshape(1, k), cmap=strip, vmin=0.0, vmax=1.0,
                aspect="auto")
    ax_s.set_yticks([0], ["eigenvalue $s_i^2$\n(share)"], fontsize=8)
    ax_s.set_xticks(range(k), [f"SV{i + 1}" for i in range(k)], fontsize=8)
    for j in range(k):
        ax_s.text(j, 0, f"{eigenvalues[j]:.3g}\n{explained[j]:.1%}",
                  ha="center", va="center", fontsize=7,
                  color="white" if explained[j] > 0.55 else "black")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    if show:
        plt.show()
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Per-layer driver


def process_layer(layer: int, layer_dir: Path, path: Path, *, timestamp: str,
                  args) -> dict:
    """Decompose one layer's directions, report them, and write the artifacts."""
    data = load_directions(path, args.key)
    fill_from = getattr(args, "fill_from", None)
    filled: list[str] = []
    if fill_from:
        fill_path = locate_fill_file(
            fill_from, args.output_root, layer=layer,
            model_dir=getattr(args, "fill_model_dir", None))
        filled = fill_from_run(data, fill_path, key=args.key, layer=layer)
    idx = select_rows(data, args.categories, layer=layer)
    fit = fit_direction_svd(data["M"], idx, row_scale=args.row_scale,
                            n_components=args.components)
    extra = ([] if args.no_probe_rows
             else probe_rows(layer_dir, data, fit["d_model"]))
    rows = overlap_table(fit["components"], data, idx, extra)
    shown = restrict_overlap_rows(
        rows, getattr(args, "overlap_rows", "all"),
        ordered=args.categories == FINEGRAINED)
    print_layer(layer, layer_dir, data, fit, idx, shown, value=args.value)

    suffix = f"__{args.out_tag}" if args.out_tag else ""
    stem = f"category_mm_svd_{timestamp}{suffix}"

    blob = {
        "timestamp": timestamp,
        "layer": int(layer),
        "layer_dir": str(layer_dir),
        "source_file": str(path),
        "script": "scripts/category_mm_svd.py",
        # What was decomposed.
        "key": args.key,
        "row_scale": fit["row_scale"],
        "category_labels": data["labels"],
        "categories": data["categories"],
        "present": [bool(p) for p in data["present"]],
        "selected": [int(i) for i in idx],
        "selected_labels": [data["labels"][i] for i in idx],
        "categories_spec": args.categories,
        # Cells borrowed from another run's blob (--fill_from), by label.
        "filled_from": ({"timestamp": fill_from, "path": data.get("fill_path"),
                         "labels": filled} if fill_from else None),
        "overlap_rows": getattr(args, "overlap_rows", "all"),
        "theta_norms": torch.tensor(
            np.linalg.norm(data["M"], axis=1), dtype=torch.float32),
        # The decomposition: orthonormal rows, descending.
        "components": fit["components"],
        "singular_values": torch.tensor(fit["singular_values"],
                                        dtype=torch.float32),
        "eigenvalues": torch.tensor(fit["eigenvalues"], dtype=torch.float32),
        "explained_variance_ratio": torch.tensor(
            fit["explained_variance_ratio"], dtype=torch.float32),
        "cumulative_variance_ratio": torch.tensor(
            fit["cumulative_variance_ratio"], dtype=torch.float32),
        "total_squared_norm": fit["total_squared_norm"],
        "d_model": fit["d_model"],
        # Every original direction against every eigenvector.
        "overlaps": rows,
        "overlap_labels": [r["label"] for r in rows],
        "cos": torch.tensor([r["cos"] for r in rows], dtype=torch.float32),
        "projection": torch.tensor([r["projection"] for r in rows],
                                   dtype=torch.float32),
        "captured": torch.tensor([r["captured"] for r in rows],
                                 dtype=torch.float32),
        # Carried over from the directions, so this file stands on its own.
        "label_scheme": data["label_scheme"],
        "fit_fold": data["fit_fold"],
        "positions": data["positions"],
    }
    out_pt = layer_dir / f"{stem}.pt"
    torch.save(blob, out_pt)

    # The same summary without the (k, d) basis: readable without torch.
    summary = {k: v for k, v in blob.items()
               if not isinstance(v, torch.Tensor)}
    summary["theta_norms"] = [float(x) for x in np.linalg.norm(data["M"], axis=1)]
    summary["singular_values"] = [float(s) for s in fit["singular_values"]]
    summary["eigenvalues"] = [float(s) for s in fit["eigenvalues"]]
    summary["explained_variance_ratio"] = [
        float(s) for s in fit["explained_variance_ratio"]]
    summary["cumulative_variance_ratio"] = [
        float(s) for s in fit["cumulative_variance_ratio"]]
    out_json = layer_dir / f"{stem}.json"
    out_json.write_text(json.dumps(summary, indent=2, default=str))

    out_png = None
    if not args.no_heatmap:
        scheme = data["label_scheme"] or "unrecorded"
        note = (f"\n{FILL_MARK} = direction taken from run {fill_from}"
                f" ({len(filled)} cells)" if filled else "")
        out_png = save_overlap_heatmap(
            shown, layer_dir / f"{stem}_overlap.png",
            title=(f"{'cos' if args.value == 'cos' else 'projection'} of each "
                   f"category mass-mean direction on the eigenvectors of the "
                   f"{len(idx)}-direction SVD — layer {layer}\n"
                   f"{timestamp}, key={args.key}, rows={fit['row_scale']}, "
                   f"labels={scheme}"
                   + (f", categories={args.categories}" if args.categories
                      else "") + note),
            eigenvalues=fit["eigenvalues"],
            explained=fit["explained_variance_ratio"],
            value=args.value, dpi=args.dpi, show=args.show)

    print(f"{LOG}   wrote {out_pt}, {out_json}"
          + (f" and {out_png}" if out_png else ""))
    return blob


def print_spectrum_summary(spectra: list[tuple[int, str, np.ndarray]]) -> None:
    """One line per layer: the singular values side by side down the run."""
    if len(spectra) < 2:
        return
    width = max(len(svals) for _, _, svals in spectra)
    header = "".join(f"{'SV' + str(i + 1):>9}" for i in range(width))
    print(f"{LOG} singular values by layer:")
    print(f"{LOG}   {'layer':<10}{header}")
    for layer, name, svals in spectra:
        cells = "".join(f"{s:9.3f}" for s in svals)
        print(f"{LOG}   {('L' + str(layer)):<10}{cells}")


def parse_args():
    p = argparse.ArgumentParser(
        description="SVD of the per-category mass-mean directions of a probe "
                    "run (category_mm_<ts>.pt), per layer: singular values, an "
                    "orthonormal basis of the span, and every original "
                    "direction's overlap with it.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("timestamp",
                   help="Shared timestamp suffix of the run's L<layer>_<ts> dirs.")
    p.add_argument("--output_root", default="output",
                   help="Root the model dirs live under.")
    p.add_argument("--model_dir", default=None,
                   help="The model dir holding the L<layer>_<ts> dirs "
                        "(default: found under --output_root).")
    p.add_argument("--layers", type=int, nargs="+", default=None,
                   help="Only these layers (default: every layer with a "
                        "category_mm_<ts>.pt).")
    p.add_argument("--categories", default=None,
                   help="Which directions ENTER the SVD, as a comma-separated "
                        "list of dialog/kind/source terms ('*' allowed in any "
                        "field, a leading '-' subtracts): e.g. '*/*/truth' or "
                        "'*/conflict/*,-aligned/conflict/belief'. Default: every "
                        "category the layer has a direction for. The overlap "
                        "table always covers ALL of them, so an excluded "
                        "category is scored against the subspace the others "
                        f"span. The word '{FINEGRAINED}' is a preset: the finest "
                        "non-overlapping cells — claim source x kind x dialog "
                        "x seat, with the aligned conflict cells split further "
                        "by the model's own endorse/disavow/inconsistent answer "
                        "wherever that split was fitted (see the module doc).")
    p.add_argument("--fill_from", default=None, metavar="TIMESTAMP",
                   help="Another run whose category_mm_<TIMESTAMP>.pt supplies "
                        "any cell this run has no direction for (matched by "
                        "label, same layer; label scheme, fit fold and "
                        "positions must agree). Borrowed rows are flagged with "
                        f"{FILL_MARK} and listed under filled_from in the output.")
    p.add_argument("--fill_model_dir", default=None,
                   help="The model dir holding --fill_from's L<layer>_<ts> dirs "
                        "(default: found under --output_root).")
    p.add_argument("--overlap_rows", choices=("all", "selected", "parents"),
                   default="all",
                   help="Which rows the console table and heatmap show: every "
                        "cell of the blob, only the fitted ones, or the fitted "
                        "ones followed by every present 3-field parent cell. "
                        "The .pt/.json always hold the full table.")
    p.add_argument("--row_scale", choices=("raw", "unit"), default="raw",
                   help="'raw' decomposes the directions at the lengths they "
                        "were fitted at, so a cell whose class means are further "
                        "apart weighs proportionally more — the magnitudes are "
                        "part of the answer. 'unit' normalises each direction "
                        "first (the span alone, every cell counting once), which "
                        "reproduces the singular_values already in "
                        "category_mm_<ts>.pt.")
    p.add_argument("--key", choices=("theta", "direction"), default="theta",
                   help="Which stored form of each cell's direction to "
                        "decompose: 'theta', the raw difference of class means "
                        "(whose length is the separation of the means), or "
                        "'direction', the same ray at the calibrated probe's "
                        "scale. Identical under --row_scale unit.")
    p.add_argument("--components", type=int, default=0,
                   help="How many eigenvectors to keep (0 = the full rank of the "
                        "selected directions).")
    p.add_argument("--value", choices=("cos", "projection"), default="cos",
                   help="Which overlap the console table and the heatmap show: "
                        "the scale-free cosine, or the unnormalised projection "
                        "<v_i, theta> in activation units. Both are always saved.")
    p.add_argument("--no_probe_rows", action="store_true",
                   help="Do not score the run's own trained probe (lr.pt / "
                        "mm.pt) against the subspace as an extra row.")
    p.add_argument("--out_tag", default=None,
                   help="Suffix for the output files "
                        "(category_mm_svd_<ts>__<tag>.pt), so a subset fit does "
                        "not overwrite the full-set one.")
    p.add_argument("--no_heatmap", action="store_true",
                   help="Only write the .pt / .json, no PNG.")
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--show", action="store_true",
                   help="Also open each heatmap in a window.")
    return p.parse_args()


def main():
    args = parse_args()
    model_dir, found = find_category_files(
        args.timestamp, args.output_root,
        model_dir=args.model_dir, layers=args.layers)
    print(f"{LOG} {model_dir}: {len(found)} layer dirs with "
          f"category_mm_{args.timestamp}.pt "
          f"(layers {sorted({layer for layer, _, _ in found})})")

    spectra: list[tuple[int, str, np.ndarray]] = []
    for layer, layer_dir, path in found:
        blob = process_layer(layer, layer_dir, path,
                             timestamp=args.timestamp, args=args)
        spectra.append((layer, layer_dir.name,
                        blob["singular_values"].numpy()))
    print_spectrum_summary(spectra)


if __name__ == "__main__":
    main()
