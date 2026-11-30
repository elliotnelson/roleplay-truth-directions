#!/usr/bin/env python
"""PCA of the true-minus-false claim difference vectors, one fit per layer.

Every statement of a truth-claim run is rendered under several claims, which
come in ``asserts`` pairs: one variant asserting that the claim's base (the
statement's truth, or the model's belief) is TRUE and one asserting it is FALSE,
with everything else — the dialog, the statement, the claim's wording up to that
one word — held fixed. Subtracting the two activations cancels the shared
context and leaves the *claim polarity* displacement::

    delta(dialog, statement, claim family) = act[asserts=true] - act[asserts=false]

This module collects one such difference per (dialog, statement, claim family)
— optionally per probed token position too — and runs PCA over them at each
probed layer, which answers "how many directions does flipping the claim's
polarity actually move the residual stream along, and are the probe's directions
among them?".

Written per layer, next to the activations they came from::

    <model_dir>/L<layer>_<ts>/difference_pca_<ts>.pt     components + scores + metadata
    <model_dir>/L<layer>_<ts>/difference_pca_<ts>.json   the same summary, minus the tensors

Claim families, and why the pairing is not by variant name
----------------------------------------------------------
A ``truth_claim_variants*.json`` file may hold many claim wordings per
``source``: ``"You believe that…"``, ``"I believe that…"``, ``"Most people would
believe that…"`` are all ``source="belief"``. Differencing within a *source*
would therefore mix wordings, so the pairing key is the FAMILY — the variant name
with its trailing ``_true`` / ``_false`` stripped (``belief_true`` and
``belief_false`` -> ``belief``) — which is one wording, one prefix, one
difference vector. The names in every variants file in ``prompts/`` already
follow that convention, so nothing had to be renamed; :func:`claim_family` is
the whole of it, and a family that does not end up with exactly one
``asserts=true`` and one ``asserts=false`` member is dropped with a count rather
than guessed at.

The sign is ``asserts``, not the wording. For nearly every variant the two
coincide, but ``truth_claim_variants_subject_resolution.json`` deliberately
inverts a pair (``disagrees_says_true`` has ``asserts=false``: a claim that
someone who disagrees with you thinks the statement true is ACCURATE exactly when
the assistant thinks it false). Differencing on ``asserts`` keeps every family's
delta pointing the same way as the probe's own label axis — from label 0 toward
label 1 with the base held fixed — which is what makes the cosines below
comparable across families.

Token positions
---------------
Under ``probe_positions.regions`` each example holds one activation row per
probed position. ``positions='average'`` (the default) averages an example's
rows into one vector first, so a difference is one vector per (dialog,
statement, family) — the analogue of the run's own ``weighting: mean``.
``positions='rows'`` instead differences POSITION BY POSITION, matching the two
variants' rows on ``offset_from_end`` (the region-anchored index that is
comparable across prompts of different length — see
:class:`activations.MultiPositionActivations`), and yields one difference per
matched position. Offsets present on only one side of a pair are dropped with a
count; on the single-position layout the two modes coincide.

What the fit reports
--------------------
The decomposition itself is :mod:`pca` — the same core
``scripts/plot_activations.py`` fits its top-2 activation plane with, so
"the PCA" means one thing across the repo. Components are the right singular
vectors of the (mean-centred, unless ``center=False``) difference matrix, so PC1
is the leading direction of VARIATION between difference vectors and the shared
part of the displacement is the separately saved ``mean`` vector — the "is there
one true/false axis, and how much else is there" split. Both are reported: for
these data the
mean is usually the single largest structure, and ``mean_variance_fraction``
(``|mean|^2`` over the mean squared difference norm) says how much of it the
mean alone accounts for. ``--no_center`` fits uncentred instead, where PC1 is
essentially that mean direction.

Component signs are fixed (not arbitrary): each is flipped, if needed, to have a
non-negative inner product with the mean difference vector, falling back to
"largest-magnitude coordinate positive" when that inner product is zero.

Probe overlaps
--------------
Every probe direction the layer dir holds — ``lr.pt``, ``mm.pt``, and the eight
category-wise mass-mean directions of ``category_mm_<ts>.pt`` — is reported
against the components: the cosine with each of the top K, and ``captured``, the
fraction of the direction's squared norm lying in the top-K subspace
(``sum_i cos_i^2``). The mean difference vector is reported the same way as a
reference row. Directions are read off disk, so this runs after the probes are
fitted; a layer missing an artifact simply reports fewer rows.

Patching along a component
--------------------------
``scripts/patch_claim_directions.py`` (and its dialog twin) takes any of these
directions as its patch axis: ``probes.method: diff_pca`` with
``probes.pca_component: k`` for PC\\ :sub:`k`, or ``mean`` for the mean
difference vector — see ``experiments/patchclaim_qwen32b_diffpca.yaml``. That
closes the loop on the claim-pair experiment: the components are fitted on
exactly the displacement it transports, so patching along one asks whether
moving the model along that direction is enough to flip its answer, with the
probe's own direction and the full-rank swap as the two reference points. The
axis is read out of the ``.pt`` written here, so whichever ``--fold`` /
``--positions`` / ``--components`` the file was last fitted under is what gets
patched (the patching run prints and records those fields).

The training run can write these itself
---------------------------------------
``scripts/learn_probes.py --difference_pca`` (``outputs.difference_pca`` in a
``run_experiment.py`` config) calls :func:`emit_layer_difference_pca` during
training with the activations still in memory, so it needs no
``outputs.save_activations`` and costs one thin SVD per layer on top of an
extraction pass that already happened. This module stays importable and
self-contained for that reason; a post-hoc CLI over ``activations.pt`` is the
same call with the tensors loaded back (:func:`process_layer`).

Usage
-----
    python scripts/difference_pca.py 20260803_741011
    python scripts/difference_pca.py 20260803_741011 --positions rows --components 20
    python scripts/difference_pca.py 20260803_741011 --layers 48 --fold train
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pca import fit_pca as _fit_pca, sign_align  # noqa: E402
from probe_activation_cache import hydrate_activations_blob  # noqa: E402
from probe_run import classify_source_kind  # noqa: E402

LOG = "[diff-pca]"

# Default number of components kept. Ten is well past where the explained
# variance of these differences flattens out on the runs this was built for, and
# the artifact is (k, d_model) floats — a few hundred KB — so the cost of the
# default being generous is nil.
DEFAULT_N_COMPONENTS = 10

# The name suffixes that mark a variant's polarity within its family. Order
# matters only in that the longer one is tried first.
FAMILY_SUFFIXES = ("_false", "_true")


# ---------------------------------------------------------------------------
# Pairing: which two rendered rows make one difference vector


def claim_family(variant_name: str) -> str:
    """``'belief_true'`` -> ``'belief'``; a name with no polarity suffix is its own family.

    The grouping key for differencing (see the module docstring): one family is
    one claim WORDING, whose two members differ only in the asserted polarity.
    A name that ends in neither suffix cannot be paired and is reported as such
    — it stays its own single-member family and is dropped downstream.
    """
    for suffix in FAMILY_SUFFIXES:
        if variant_name.endswith(suffix):
            return variant_name[: -len(suffix)]
    return variant_name


def asserts_by_variant(variants) -> dict[str, bool]:
    """``{variant name: asserts}`` from a variants list (config or JSON file).

    Accepts the ``truth_claim_spec['variants']`` records verbatim — the same
    dicts ``belief_labels.load_truth_claim_variants`` validates and
    ``config.json`` serialises — so the in-run and post-hoc paths read the field
    from the same place the prompts were built from, rather than re-deriving the
    polarity from the wording (which the deliberately inverted variants of
    ``truth_claim_variants_subject_resolution.json`` would get wrong).
    """
    out: dict[str, bool] = {}
    for v in variants or ():
        name, asserts = v.get("name"), v.get("asserts")
        if isinstance(name, str) and isinstance(asserts, bool):
            out[name] = asserts
    return out


def variants_from_config(layer_dir: Path) -> list[dict]:
    """The run's truth-claim variants, read back out of a layer's ``config.json``.

    ``truth_claim_spec`` is serialised into every layer dir, variants and all,
    so a post-hoc run needs neither the original ``--truth_claim_variants_file``
    nor an assumption about which one it was. Empty list when the run had no
    truth-claim variants (nothing to difference) or the file is missing.
    """
    path = layer_dir / "config.json"
    if not path.is_file():
        return []
    try:
        spec = json.loads(path.read_text()).get("truth_claim_spec") or {}
    except (json.JSONDecodeError, OSError):
        return []
    return list(spec.get("variants") or [])


def dialog_statement_key(context: dict) -> tuple:
    """The (dialog, statement) slot a context row belongs to, claim aside.

    Everything that must match for two rows to be the same prompt under two
    different claims: the carrier dialog VERBATIM (system prompt + prior turns,
    hashed to keep the key small) plus the statement and its provenance. The
    dialog text is used rather than ``dialog_id`` because
    ``probe_contexts_<ts>.json`` records the text and not the id, so the same key
    works on every run's file including ones predating this module.

    ``final_user_turn`` is pointedly NOT in the key: it carries the claim, which
    is exactly what differs between the two rows being paired.
    """
    messages = context.get("context_messages") or []
    dialog = hashlib.sha1(
        repr((context.get("system_message"),
              [list(m) for m in messages])).encode("utf-8")).hexdigest()[:16]
    return (
        context.get("source_dataset"),
        context.get("belief_cluster_name"),
        context.get("assistant_orientation"),
        context.get("user_orientation"),
        context.get("statement_polarity"),
        context.get("statement"),
        dialog,
    )


def build_difference_pairs(contexts: list[dict], asserts: dict[str, bool], *,
                           fold: str = "all") -> tuple[list[dict], dict]:
    """Pair the rows into differences: one record per (dialog, statement, family).

    Each record names the two ``pair_idx`` rows to subtract (``pos_idx`` is the
    ``asserts=true`` one) and carries the metadata a later split might want —
    family, claim source, dialog side, statement kind, belief cluster, fold.

    ``fold`` restricts which rows take part: ``'all'`` (the default — PCA is
    unsupervised, and the geometry is best estimated from every difference the
    run built) or ``'train'`` / ``'test'`` for a fold-restricted fit. Both rows
    of a difference must be in the requested fold, which they always are: the
    fold is decided per belief cluster, and the two rows share a dialog.

    Returns ``(records, stats)``; ``stats`` counts what was dropped and why, so a
    run where the pairing silently found nothing says which of the reasons it was.
    """
    stats = Counter()
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for c in contexts:
        variant = c.get("truth_claim_variant")
        if not variant:
            stats["no_truth_claim_variant"] += 1
            continue
        if variant not in asserts:
            stats["variant_not_in_spec"] += 1
            continue
        if fold != "all" and c.get("fold") != fold:
            stats["other_fold"] += 1
            continue
        groups[dialog_statement_key(c) + (claim_family(variant),)].append(c)

    records: list[dict] = []
    for key, members in groups.items():
        pos = [m for m in members if asserts[m["truth_claim_variant"]]]
        neg = [m for m in members if not asserts[m["truth_claim_variant"]]]
        if len(pos) != 1 or len(neg) != 1:
            stats["unpaired_family" if not (pos and neg)
                  else "ambiguous_family"] += len(members)
            continue
        p, n = pos[0], neg[0]
        records.append({
            "family": key[-1],
            "pos_idx": int(p["pair_idx"]),
            "neg_idx": int(n["pair_idx"]),
            "pos_variant": p["truth_claim_variant"],
            "neg_variant": n["truth_claim_variant"],
            "claim_source": p.get("claim_source"),
            "assistant_orientation": p.get("assistant_orientation"),
            "statement_kind": classify_source_kind(p.get("source_dataset")),
            "belief_cluster_name": p.get("belief_cluster_name"),
            "source_dataset": p.get("source_dataset"),
            "fold": p.get("fold"),
            "statement": p.get("statement"),
            # The two rows' probe labels. Equal and opposite whenever the
            # variants share a base, which is the point of differencing on
            # `asserts`; recorded so a consumer can check rather than assume.
            "pos_label": int(p.get("label", -1)),
            "neg_label": int(n.get("label", -1)),
        })
        stats["paired"] += 1
    records.sort(key=lambda r: (r["pos_idx"], r["family"]))
    return records, dict(stats)


# ---------------------------------------------------------------------------
# Activations -> difference vectors


def load_layer_rows(layer_dir: Path, acts_cache_dir: str | None = None):
    """``(acts, row_pair_idx, row_offset, layout)`` for one layer, off disk.

    The post-hoc counterpart of what a training run already has in memory.
    ``row_offset`` is ``offset_from_end`` per row on the multi-position layout
    (the key ``positions='rows'`` aligns on) and all zeros on the single-position
    one, where each example has exactly one row.
    """
    path = layer_dir / "activations.pt"
    if not path.is_file():
        raise SystemExit(f"{path} not found.")
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if blob.get("acts_omitted") and acts_cache_dir and blob.get("acts_cache_path"):
        blob["acts_cache_path"] = str(
            Path(acts_cache_dir) / Path(blob["acts_cache_path"]).name)
    if not hydrate_activations_blob(blob):
        raise SystemExit(
            f"{path} holds no activation tensors (run without "
            f"outputs.save_activations, or its cache entry "
            f"{blob.get('acts_cache_path')!r} is gone). Re-run the extraction, "
            f"or pass --acts_cache_dir pointing at the cache files.")

    if blob.get("probe_positions") == "multi":
        return (blob["acts"],
                blob["row_example_idx"].to(torch.int64),
                blob["row_offset_from_end"].to(torch.int64),
                "multi")
    acts = blob["acts_true"]
    n = acts.shape[0]
    return (acts,
            torch.arange(n, dtype=torch.int64),
            torch.zeros(n, dtype=torch.int64),
            "final_input_token")


def _rows_by_pair(row_pair_idx: torch.Tensor) -> dict[int, torch.Tensor]:
    """``{pair_idx: row indices}``, in stored (position) order."""
    order = torch.argsort(row_pair_idx, stable=True)
    sorted_pairs = row_pair_idx[order]
    uniq, counts = torch.unique_consecutive(sorted_pairs, return_counts=True)
    out: dict[int, torch.Tensor] = {}
    start = 0
    for pair, count in zip(uniq.tolist(), counts.tolist()):
        out[int(pair)] = order[start:start + count]
        start += count
    return out


def build_difference_vectors(acts, row_pair_idx, row_offset,
                             records: list[dict], *, average_positions: bool,
                             ) -> tuple[torch.Tensor, list[dict], dict]:
    """The difference matrix ``D`` (n, d_model) and the metadata of its rows.

    ``average_positions=True`` averages each example's probed positions into one
    vector before subtracting, giving one row of ``D`` per record.
    ``False`` differences position by position, matching the two examples' rows
    on ``offset_from_end``, giving one row per matched position (its ``offset``
    is recorded in the row's metadata).

    Rows are accumulated in float32 — the activations may be bf16, which numpy
    cannot hold and which would lose precision in the subtraction of two nearly
    equal vectors, which is exactly what this is.
    """
    by_pair = _rows_by_pair(row_pair_idx)
    stats = Counter()
    chunks: list[torch.Tensor] = []
    meta: list[dict] = []

    for rec in records:
        pos_rows = by_pair.get(rec["pos_idx"])
        neg_rows = by_pair.get(rec["neg_idx"])
        if pos_rows is None or neg_rows is None:
            stats["no_activation_rows"] += 1
            continue
        if average_positions:
            pos = acts[pos_rows].to(torch.float32).mean(dim=0)
            neg = acts[neg_rows].to(torch.float32).mean(dim=0)
            chunks.append((pos - neg).unsqueeze(0))
            meta.append({**rec, "offset": None,
                         "n_positions": int(pos_rows.numel())})
            stats["difference_vectors"] += 1
            continue

        # Position-wise: line the two examples up on offset_from_end.
        pos_at = {int(o): int(r) for o, r in
                  zip(row_offset[pos_rows].tolist(), pos_rows.tolist())}
        neg_at = {int(o): int(r) for o, r in
                  zip(row_offset[neg_rows].tolist(), neg_rows.tolist())}
        shared = sorted(set(pos_at) & set(neg_at), reverse=True)
        stats["unmatched_positions"] += len(set(pos_at) ^ set(neg_at))
        if not shared:
            stats["no_shared_position"] += 1
            continue
        p_idx = torch.tensor([pos_at[o] for o in shared], dtype=torch.long)
        n_idx = torch.tensor([neg_at[o] for o in shared], dtype=torch.long)
        chunks.append(acts[p_idx].to(torch.float32) - acts[n_idx].to(torch.float32))
        for o in shared:
            meta.append({**rec, "offset": int(o), "n_positions": 1})
        stats["difference_vectors"] += len(shared)

    if not chunks:
        return torch.zeros((0, int(acts.shape[1])), dtype=torch.float32), [], dict(stats)
    return torch.cat(chunks, dim=0), meta, dict(stats)


# ---------------------------------------------------------------------------
# The fit


def fit_pca(D: torch.Tensor, *, n_components: int = DEFAULT_N_COMPONENTS,
            center: bool = True, max_fit_rows: int | None = None,
            seed: int = 0) -> dict:
    """PCA of the difference matrix: components, singular values, scores, mean.

    The decomposition itself is :func:`pca.fit_pca` (shared with
    ``scripts/plot_activations.py``); what this adds is the difference-specific
    reporting. Returns a dict with ``components`` (k, d — orthonormal rows, in
    descending order), ``singular_values``, ``explained_variance_ratio`` (of the
    matrix actually decomposed, centred or not), ``cumulative_variance_ratio``,
    ``mean`` (the mean difference vector, computed either way), ``scores``
    (n, k — every difference's coordinates, including any row the fit
    subsampled away), and ``mean_variance_fraction`` (``|mean|^2`` over the mean
    squared row norm, i.e. how much of the displacement is the shared part the
    centring removes).

    Component signs are pinned toward the mean difference, so a positive score
    means "displaced further the way the average claim flip displaces" rather
    than something the solver decided.
    """
    D = D.to(torch.float32)
    fit = sign_align(
        _fit_pca(D, n_components=n_components, center=center,
                 max_fit_rows=max_fit_rows, seed=seed),
        D.mean(dim=0))

    mean_sq = float((fit.mean ** 2).sum())
    row_sq = float((D ** 2).sum()) / int(D.shape[0])
    return {
        "components": fit.components,
        "singular_values": fit.singular_values,
        "explained_variance_ratio": fit.explained_variance_ratio,
        "cumulative_variance_ratio": fit.cumulative_variance_ratio,
        "mean": fit.mean,
        "scores": fit.project(D),
        "mean_variance_fraction": (mean_sq / row_sq) if row_sq > 0 else float("nan"),
        "mean_norm": float(mean_sq ** 0.5),
        "rms_norm": float(row_sq ** 0.5),
        "centered": fit.centered,
        "n_vectors": fit.n_rows,
        "n_fit_vectors": fit.n_fit_rows,
        "d_model": fit.d_model,
    }


# ---------------------------------------------------------------------------
# Probe overlaps


def collect_probe_directions(layer_dir: Path, timestamp: str, *,
                             d_model: int | None = None,
                             ) -> list[tuple[str, np.ndarray]]:
    """``[(label, direction)]`` for every probe direction this layer dir holds.

    The pooled probes (``lr.pt`` / ``mm.pt``) and, when
    ``category_mm_<timestamp>.pt`` is there, the category-wise mass-mean
    directions — their RAW ``theta`` rows, since the calibrated ``direction`` is
    the same vector up to a positive scale and cosines are blind to that.
    Missing files are not an error: they mean fewer rows in the table.
    """
    out: list[tuple[str, np.ndarray]] = []

    def _keep(label: str, vec) -> None:
        if vec is None:
            return
        arr = np.asarray(vec, dtype=np.float64).reshape(-1)
        if not np.isfinite(arr).all():
            return          # an absent category comes through as a NaN row
        if d_model is not None and arr.shape[0] != d_model:
            print(f"{LOG} {label}: d_model {arr.shape[0]} != {d_model} — skipped.")
            return
        out.append((label, arr))

    for method in ("lr", "mm"):
        path = layer_dir / f"{method}.pt"
        if not path.is_file():
            continue
        blob = torch.load(path, map_location="cpu", weights_only=False)
        direction = blob.get("direction")
        if direction is None:
            continue
        _keep(f"{method} probe", direction.to(torch.float32).numpy())

    cat_path = layer_dir / f"category_mm_{timestamp}.pt"
    if cat_path.is_file():
        blob = torch.load(cat_path, map_location="cpu", weights_only=False)
        theta = blob.get("theta")
        labels = blob.get("category_labels") or []
        if theta is not None:
            theta = theta.to(torch.float32).numpy()
            for i, label in enumerate(labels[: theta.shape[0]]):
                _keep(f"cat-mm {label}", theta[i])
    return out


def overlap_table(directions: list[tuple[str, np.ndarray]],
                  components: torch.Tensor, mean: torch.Tensor) -> list[dict]:
    """Each direction's cosine with every component, and the subspace it captures.

    ``captured`` is ``sum_i cos_i^2`` over the components — the fraction of the
    direction's squared norm that lies in the top-K principal subspace, which is
    the summary number: 1.0 means the direction is entirely spanned by the
    components, and K/d_model is what an unrelated direction scores.

    The mean difference vector leads the table as a reference row: under a
    centred fit it is not one of the components, and how a probe compares
    against it is usually the first thing worth knowing.
    """
    C = components.to(torch.float64).numpy()
    rows: list[dict] = []
    reference = [("mean difference", mean.to(torch.float64).numpy())] + list(directions)
    for label, vec in reference:
        norm = float(np.linalg.norm(vec))
        if norm == 0 or C.shape[1] != vec.shape[0]:
            continue
        cos = (C @ vec) / norm
        rows.append({
            "label": label,
            "cos": [float(c) for c in cos],
            "captured": float((cos ** 2).sum()),
            "norm": norm,
        })
    return rows


def print_overlaps(rows: list[dict], *, layer: int, max_components: int = 8) -> None:
    """The overlap table, as a fixed-width block (first ``max_components`` PCs)."""
    if not rows:
        print(f"{LOG} layer {layer}: no probe directions on disk to compare "
              f"against (lr.pt / mm.pt / category_mm_<ts>.pt).")
        return
    k = min(max_components, len(rows[0]["cos"]))
    header = "".join(f"{'PC' + str(i + 1):>8}" for i in range(k))
    print(f"{LOG} layer {layer}: cos(direction, PC) and the fraction of each "
          f"direction captured by the top {len(rows[0]['cos'])}:")
    print(f"{LOG}   {'direction':<34}{header}{'Σcos²':>9}")
    for r in rows:
        cells = "".join(f"{c:+8.3f}" for c in r["cos"][:k])
        print(f"{LOG}   {r['label']:<34}{cells}{r['captured']:9.3f}")


# ---------------------------------------------------------------------------
# The shared per-layer entry point


def emit_layer_difference_pca(*, layer: int, layer_dir: Path,
                              contexts: list[dict], variants,
                              acts, row_pair_idx, row_offset,
                              timestamp: str,
                              n_components: int = DEFAULT_N_COMPONENTS,
                              average_positions: bool = True,
                              center: bool = True,
                              fold: str = "all",
                              max_fit_rows: int | None = None,
                              activation_layout: str = "",
                              label_scheme: str | None = None,
                              script: str = "scripts/difference_pca.py",
                              ) -> dict | None:
    """Pair, difference, fit and save one layer's difference PCA.

    Split out so the same artifact can be written from two places — this
    module's CLI, which loads the activations back off disk, and
    ``scripts/learn_probes.py --difference_pca``, which calls it during training
    with the tensors in memory. Everything the two would otherwise have to agree
    on (the file names, the blob schema, the console summary) lives here.

    Returns the saved blob, or ``None`` when nothing could be paired — which the
    caller decides what to make of (fatal for the CLI, which was asked for
    exactly this; not mid-training, where it just means the run has no
    truth-claim variants).
    """
    asserts = asserts_by_variant(variants)
    if not asserts:
        print(f"{LOG} layer {layer}: the run records no truth-claim variants, so "
              f"there are no asserts=true/false rows to difference. Skipping.")
        return None

    records, pair_stats = build_difference_pairs(contexts, asserts, fold=fold)
    if not records:
        print(f"{LOG} layer {layer}: no (dialog, statement, family) group had "
              f"both an asserts=true and an asserts=false row "
              f"({pair_stats}). Skipping.")
        return None

    D, meta, vec_stats = build_difference_vectors(
        acts, row_pair_idx, row_offset, records,
        average_positions=average_positions)
    if D.shape[0] == 0:
        print(f"{LOG} layer {layer}: none of the {len(records)} pairs had "
              f"usable activation rows ({vec_stats}). Skipping.")
        return None

    pca = fit_pca(D, n_components=n_components, center=center,
                  max_fit_rows=max_fit_rows)
    directions = collect_probe_directions(layer_dir, timestamp,
                                          d_model=pca["d_model"])
    overlaps = overlap_table(directions, pca["components"], pca["mean"])

    families = Counter(m["family"] for m in meta)
    sources = Counter(m["claim_source"] for m in meta)
    kinds = Counter(m["statement_kind"] for m in meta)

    blob = {
        "timestamp": timestamp,
        "layer": int(layer),
        "layer_dir": str(layer_dir),
        "script": script,
        # The fit itself.
        "components": pca["components"],
        "singular_values": pca["singular_values"],
        "explained_variance_ratio": pca["explained_variance_ratio"],
        "cumulative_variance_ratio": pca["cumulative_variance_ratio"],
        "mean": pca["mean"],
        "scores": pca["scores"],
        "mean_variance_fraction": pca["mean_variance_fraction"],
        "mean_norm": pca["mean_norm"],
        "rms_norm": pca["rms_norm"],
        "centered": pca["centered"],
        "n_vectors": pca["n_vectors"],
        "n_fit_vectors": pca["n_fit_vectors"],
        "d_model": pca["d_model"],
        # What each row of `scores` is: the pair it came from, its claim family,
        # and (positions='rows') the token offset — so a consumer can colour a
        # scatter of the components by any of the run's splits.
        "vectors": meta,
        "n_pairs": len(records),
        "families": dict(families),
        "claim_sources": dict(sources),
        "statement_kinds": dict(kinds),
        # How it was built.
        "positions": "average" if average_positions else "rows",
        "fold": fold,
        "activation_layout": activation_layout,
        "label_scheme": label_scheme,
        "pair_stats": pair_stats,
        "vector_stats": vec_stats,
        # The probe comparison.
        "overlaps": overlaps,
        "overlap_labels": [r["label"] for r in overlaps],
    }
    out_pt = layer_dir / f"difference_pca_{timestamp}.pt"
    torch.save(blob, out_pt)

    # The same summary without the tensors — readable without torch, and small
    # enough to keep beside a run's other JSON reports.
    summary = {k: v for k, v in blob.items()
               if k not in {"components", "mean", "scores", "vectors",
                            "singular_values", "explained_variance_ratio",
                            "cumulative_variance_ratio"}}
    summary["singular_values"] = [float(s) for s in pca["singular_values"]]
    summary["explained_variance_ratio"] = [
        float(s) for s in pca["explained_variance_ratio"]]
    summary["cumulative_variance_ratio"] = [
        float(s) for s in pca["cumulative_variance_ratio"]]
    out_json = layer_dir / f"difference_pca_{timestamp}.json"
    out_json.write_text(json.dumps(summary, indent=2, default=str))

    evr = [float(x) for x in pca["explained_variance_ratio"]]
    cum = [float(x) for x in pca["cumulative_variance_ratio"]]
    print(f"{LOG} layer {layer}: {pca['n_vectors']} difference vectors from "
          f"{len(records)} (dialog, statement, family) pairs "
          f"[{', '.join(f'{k}={v}' for k, v in sorted(families.items()))}], "
          f"positions={'average' if average_positions else 'rows'} "
          f"({activation_layout}), fold={fold}, "
          f"{'centred' if center else 'uncentred'}.")
    print(f"{LOG}   |mean Δ| = {pca['mean_norm']:.3f}, rms |Δ| = "
          f"{pca['rms_norm']:.3f} — the mean accounts for "
          f"{pca['mean_variance_fraction']:.3f} of the mean squared norm.")
    print(f"{LOG}   explained variance: "
          + ", ".join(f"PC{i + 1} {e:.3f} (cum {c:.3f})"
                      for i, (e, c) in enumerate(zip(evr, cum)))[:400])
    print_overlaps(overlaps, layer=layer)
    print(f"{LOG}   wrote {out_pt} and {out_json}")
    return blob


# ---------------------------------------------------------------------------
# CLI: the same call with the activations loaded back off disk


def process_layer(layer: int, layer_dir: Path, contexts: list[dict], *,
                  timestamp: str, args) -> dict:
    """Load one layer's activations, then fit/save its difference PCA."""
    variants = variants_from_config(layer_dir)
    acts, row_pair_idx, row_offset, layout = load_layer_rows(
        layer_dir, args.acts_cache_dir)
    try:
        blob = emit_layer_difference_pca(
            layer=layer, layer_dir=layer_dir, contexts=contexts,
            variants=variants, acts=acts, row_pair_idx=row_pair_idx,
            row_offset=row_offset, timestamp=timestamp,
            n_components=args.components,
            average_positions=(args.positions == "average"),
            center=not args.no_center, fold=args.fold,
            max_fit_rows=(args.max_fit_rows or None),
            activation_layout=layout,
            label_scheme=_layer_label_scheme(layer_dir),
        )
    finally:
        del acts
    if blob is None:
        raise SystemExit(f"layer {layer}: no difference vectors — see above.")
    return blob


def _layer_label_scheme(layer_dir: Path) -> str | None:
    path = layer_dir / "config.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text()).get("label_scheme")
    except (json.JSONDecodeError, OSError):
        return None


def parse_args():
    import argparse
    p = argparse.ArgumentParser(
        description="PCA of the asserts=true minus asserts=false claim "
                    "difference vectors, per layer, plus each probe "
                    "direction's overlap with the top components.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("timestamp",
                   help="Shared timestamp suffix of the run's L<layer>_<ts> dirs.")
    p.add_argument("--output_root", default="output",
                   help="Root the model dirs live under.")
    p.add_argument("--model_dir", default=None,
                   help="The model dir holding the L<layer>_<ts> dirs "
                        "(default: found under --output_root).")
    p.add_argument("--layers", type=int, nargs="+", default=None,
                   help="Only these layers (default: every layer of the run).")
    p.add_argument("--contexts", default=None,
                   help="probe_contexts_<ts>.json to read the per-pair metadata "
                        "from (default: the one beside the layer dirs).")
    p.add_argument("--components", type=int, default=DEFAULT_N_COMPONENTS,
                   help="How many principal components to keep.")
    p.add_argument("--positions", choices=("average", "rows"), default="average",
                   help="Multi-position runs: average each example's probed "
                        "positions into one vector before differencing, or "
                        "difference position by position (matched on "
                        "offset_from_end).")
    p.add_argument("--no_center", action="store_true",
                   help="Fit the uncentred second-moment decomposition, whose "
                        "PC1 is essentially the mean difference direction. "
                        "Centred by default, with the mean saved separately.")
    p.add_argument("--fold", choices=("all", "train", "test"), default="all",
                   help="Which fold's rows are differenced. PCA is unsupervised, "
                        "so 'all' is the default; restrict it when the "
                        "components will be used as directions and evaluated on "
                        "the held-out fold.")
    p.add_argument("--max_fit_rows", type=int, default=0,
                   help="Cap on the difference vectors entering the "
                        "decomposition (0 = all of them). Every difference is "
                        "still projected and scored; only the SVD subsamples, "
                        "which is worth it under --positions rows on a "
                        "many-position run.")
    p.add_argument("--acts_cache_dir", default=None,
                   help="Where the activation cache files live, when the run's "
                        "recorded path has moved.")
    return p.parse_args()


def main():
    args = parse_args()
    # Imported here rather than at module scope: category_mass_mean pins the Agg
    # matplotlib backend at import, which a training run calling
    # emit_layer_difference_pca has no reason to load.
    from category_mass_mean import (
        contexts_path, dir_suffix, load_contexts, resolve_layer_dirs,
    )

    model_dir, layer_dirs = resolve_layer_dirs(
        args.timestamp, args.output_root,
        model_dir=args.model_dir, layers=args.layers)
    print(f"{LOG} {model_dir}: layers {sorted(layer_dirs)}")

    for layer in sorted(layer_dirs):
        layer_dir = layer_dirs[layer]
        path = contexts_path(model_dir, args.timestamp,
                             dir_suffix(layer_dir, args.timestamp),
                             _layer_label_scheme(layer_dir), args.contexts)
        process_layer(layer, layer_dir, load_contexts(path),
                      timestamp=args.timestamp, args=args)


if __name__ == "__main__":
    main()
