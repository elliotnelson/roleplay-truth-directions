#!/usr/bin/env python
"""The category mass-mean directions in the plane of TWO NAMED axes.

``scripts/category_mm_svd.py`` finds that a run's per-category mass-mean
directions (``category_mm_<ts>.pt``) are close to two-dimensional: one axis
shared by every cell whose persona does not conflict with the truth, and a
second one carried by the aligned-persona conflict cells. That decomposition
discovers the two directions; this script PRESENTS them with axes that are
named rather than found, so their sign and meaning are fixed at every layer::

    x   e.g. the mean of the no-conflict cells         (the shared truth axis)
    y   e.g. the mean of the aligned conflict cells    (the persona-conflict axis)

Each axis is specified exactly the way a patching direction is (``axes.x`` /
``axes.y`` in the YAML): ``method: category_mm`` with ``category_terms``, a
signed combination of cells resolved by :mod:`category_directions` — so the
four- and five-field seat / adoption cells work, and wildcards do — or
``method: lr`` / ``mm``, the trained probe of a run, which may be a DIFFERENT
run (``root`` + ``timestamp`` on the axis) from the one whose cells are plotted.

The plotted cells are the run's own directions (``directions.cells``: the
``finegrained`` preset of category_mm_svd.py, or any spec), each reduced to
its cosines with the two axes. The y axis is ORTHOGONALISED against x by
default (``axes.orthogonalize_y``): the plotted ``y⊥`` is the part of y not
along x, so the pair is orthonormal and a cell's squared distance from the
origin, ``cos(θ,x)² + cos(θ,y⊥)²``, is exactly the fraction of its squared
norm inside the plane — a cell on the unit circle is fully described by the
two axes. The tilt between the raw axes, ``cos(x, y)``, is reported per layer
rather than hidden: it is a finding of its own. With ``orthogonalize_y: false``
the raw cosines are plotted and the in-plane fraction is still computed against
the orthonormalised pair, so it means the same thing.

An optional THIRD axis, ``axes.z`` (same form as x and y), is orthogonalised
against both x̂ and ŷ⊥ and drawn only on the components figure, as a third
panel, and on the by-layer tilt panel (its raw cosines with x and y). It is
for the residual the plane leaves out — e.g. ``endorse − disavow``, the
direction along which the two believer-conflict cells differ once the answer
axis and the shared conflict axis are removed. The plane, the strip and the
trajectory stay two-dimensional; the in-plane fraction is unchanged, and
``in_frame`` on each row adds the z share. ``axes.z_orthogonal_to_y: false``
removes only x̂ from z, leaving its overlap with ŷ⊥ in (no ``in_frame`` then,
since the three axes are no longer orthonormal).

``svd.tag`` optionally names a ``category_mm_svd_<ts>__<tag>.pt`` per layer, in
which case each cell's fraction inside the SVD's top-2 plane — the best any
2-D plane can do for the stack — is drawn beside the named plane's, as the
upper bound the named axes are giving up.

Outputs, in ``plot.out_dir`` (default ``directions.root``), all suffixed by
``plot.out_tag``::

    direction_plane_<ts>__<tag>_L<layer>.png   one layer: the plane, with a strip
                                               of every cell's in-plane fraction
    direction_plane_<ts>__<tag>_grid.png       every layer's plane, one panel each
    direction_plane_<ts>__<tag>_trajectory_fixedL<ref>.png
                                               several layers' cells in ONE
                                               plane, the axes of layer <ref>
                                               (default: the deepest shown):
                                               each cell's points joined into
                                               a path through depth
                                               (trajectory.frame: both or fixed)
    direction_plane_<ts>__<tag>_trajectory.png the same, each layer read against
                                               its OWN axes (trajectory.frame:
                                               both — the default — or moving)
    direction_plane_<ts>__<tag>_components.png the x and y COMPONENTS of chosen
                                               cells in activation units against
                                               layer (symlog), for growth vs
                                               attenuation — which a cosine
                                               plane cannot show
    direction_plane_<ts>__<tag>_bylayer.png    layer on the x-axis: cos(θ,x) and
                                               cos(θ,y⊥) per cell group, the
                                               in-plane fraction (and the SVD
                                               bound), and cos(x, y)
    direction_plane_<ts>__<tag>_axis_drift.png two layer x layer heatmaps,
                                               cos(x̂_ℓ, x̂_ℓ′) and cos(ŷ_ℓ, ŷ_ℓ′):
                                               how far each axis turns through
                                               depth (``plot.axis_drift``, on)
    direction_plane_<ts>__<tag>.json           every number plotted

The trajectory plot (``trajectory:`` in the YAML) is the plane over a SUBSET
of layers (``trajectory.layers``, default every layer) and a subset of cells
(``trajectory.cells``, a spec; default every plotted cell), with each cell's
layer-wise points connected in layer order. Because the two axes are NAMED,
they are BUILT the same way at every layer, which is what makes points from
different layers comparable in one frame (an SVD basis would not give that).
They are still rebuilt at each layer, and the axis-drift heatmaps measure how
far that per-layer frame turns (the residual stream is one ℝ^d, so x̂_ℓ and
x̂_ℓ′ compare directly). Hence ``trajectory.frame``: ``fixed`` builds the
axes ONCE, at ``trajectory.frame_layer`` (default: the deepest trajectory
layer), and projects every layer onto that pair, so the figure is literally
one plane — labelled cos(θ_ℓ, x_L) with L the reference layer.
``moving`` reads each layer against its own axes, cos(θ_ℓ, x_ℓ), which is
what every other view does; ``both`` (the default) writes the two, and where
they differ the difference is the frame turning, not the cell moving. The
moving frame is the relational view — a cell against axes built from the other
cells at the same depth, blind to any rotation of the whole stream — and the
fixed one is the "when does the final geometry form" view. Paths carry no
arrowheads unless ``trajectory.arrows`` is set: an arrow reads as motion
through one space, which a moving-frame path is not. In a fixed frame a
layer whose cells lie outside the reference plane sits near the origin: that
is the finding (not there yet), not a failure of the plot.
One layer recovers the fixed-layer plane. Eight believer-conflict cells over
nine layers is readable; every cell over every layer is not, hence the subset.

Every path is named in the LEGEND and nothing else is (the fixed-layer plane's
marker conventions are redundant once each path has a name); ``annotate`` adds
a cell's name in the plane at its last layer, and names none by default. Depth
is read off ``trajectory.layer_labels``: true (the default) draws every marker
at one size with its layer index beside it, so any point can be placed in
depth; false grows the markers with depth instead and puts the entries that
decode that back in the legend. Paths take the model's answer as their
hue (endorse red, disavow green) and, where both claim sources of one answer
are drawn — ``truth·endorse`` beside ``belief·endorse``, the same statements
and dialogs with "You believe that" in front — the belief-claim twin is the
lightened, dashed one. ``trajectory.flip_cells`` negates named cells before
drawing, a display convention for a cell whose label basis points the other
way round from its neighbours' (the belief-claim cells' quasi-labels, say);
the flipped path says so in the legend.

``probe_trajectory.timestamp`` (``--probe_timestamp`` on the launcher) adds
ONE more path to that figure, and is OFF until a timestamp names a run (a YAML
may name one and keep it off with ``enabled: false``, which the flag overrides): the
trained logistic-regression probe of that run — ``lr.pt`` in each of its layer
dirs, ``probe_trajectory.method`` for ``mm`` instead — projected into the same
named plane at each layer and joined through depth, drawn purple and dotted
with hollow circles. That
run need not be the one whose cells are plotted, which is the point: it places a
probe fitted elsewhere against these cells at every depth. Layers the probe run
has no fit for are skipped with a warning rather than failing the figure.

``trajectory.controls`` adds paths that are each a MEAN over several cells
rather than one cell — the skeptic persona on the same conflict statements,
the believer persona where nothing conflicts — as the BASELINE the adoption
paths are read against. They are black and broken-lined by default, drawn
beneath the cells and listed after them in the legend, and they are one path
per family because what they have to show is that the whole family stays put.
``trajectory.legend_names`` renames cells in the legend, so a cell can be
named for what distinguishes it from the controls rather than by the fields
that happen to be in its label, and ``trajectory.y_min`` pins the bottom of
the y axis — omitted, it is fitted to the lowest point drawn (keeping y = 0 in
view), which is what makes a figure whose paths all sit high readable.

The components plot (``components:`` in the YAML) answers the question the
cosine views cannot: a path bending toward x in the plane could be y shrinking
or x growing, and the cosines only give the ratio. This draws ``<θ_c, x̂>`` and
``<θ_c, ŷ⊥>`` themselves, in activation units, against layer, for the cells
named by ``components.cells`` (default: the believer conflict truth-claim cells
of the assistant seat, i.e. endorse / disavow / inconsistent), on a symlog
axis so both sign and order of magnitude read off. ``components.reference``
names a CONTROL set of cells (a spec) whose mean component is drawn as a
dashed black line on every panel, with a band spanning the member cells — so
the reader sees that y and z are not activated where there is no conflict,
cell by cell and not only on average.

``plot.vector_scale`` chooses WHAT the plane draws. ``unit`` (the default)
is the view described above: every direction is normalised first, so a point
is a pair of cosines and the dashed unit circle bounds the plane. ``raw``
drops that normalisation and projects each vector AT ITS OWN LENGTH — the
point is ``(<θ, x̂>, <θ, ŷ⊥>)`` in activation units, the same two numbers the
components figure draws against layer, read here against each other. The
circle goes with it (it bounds unit vectors and nothing else), the box is
fitted to the points with the origin kept in view, and the two axes keep the
same units per inch, so a distance means the same thing whichever way it runs.
``plot.magnitude_scale`` then says how those lengths are scaled, and is
``log`` by DEFAULT: both axes symlog, each CUT OFF just below its own
innermost point, so no range is spent on decades nothing occupies and the
origin becomes a corner the axes only approach rather than a region. That is
what makes the whole stack readable at once — the cells grow by two orders of
magnitude through it, and on a linear axis the shallow layers pile onto the
origin. A decade along x is a decade along y (which takes an aspect of
``lt_x / lt_y``, not ``"equal"`` — see :func:`plane_aspect`). ``linear`` is the
plain view, written under a further ``-linear`` suffix.

The probe star and the probe paths are DRAWN but set no cutoff: a probe's norm
comes from its fit, not from the activations, and is a hundredth of a cell's
here — it would buy two or three decades no cell occupies. One below the
cutoff sits in the sliver at the origin, reading as what it is; ``plot.probe:
false`` leaves the star out altogether.

Under ``raw`` the file names gain a ``-rawscale`` suffix, so toggling the
setting does not overwrite the cosine figures. Only the plane, the grid and
the trajectory change: the in-plane strip and the by-layer cosines are ratios
by construction, and the components figure is already in activation units.

Cell groups on the by-layer plot: the aligned conflict cells with truth
claims, the same with belief claims, and every other cell (no conflict between
the persona's verdict and the truth). Each group is a median line with a
min–max band, so a group that is one tight bundle and one that is spread out
look different.

Markers on the plane: shape = statement kind (conflict o, counterdiag s, ooc
^), filled = aligned persona / hollow = opposed, colour = seat that held the
belief (asst / user); the run's own trained probe (``lr`` / ``mm``
in the layer dir — the pooled fit over ALL the data the cells partition) is a
black star. Cells matched by ``plot.annotate`` get a text label (default: the
aligned conflict adoption and belief-claim cells).

Display names: the blobs, the specs and the JSON all keep the canonical tokens
(``aligned`` / ``opposed``, ``counterdiag`` / ``ooc``, ``asst`` / ``user``);
what is DRAWN goes through :data:`DISPLAY_NAMES` and the legend strings beside
it (believer / skeptic, nonconflict / neutral, "assistant expressed beliefs",
"all data" for the pooled probe). Edit those constants to rename the figures.

Usage
-----
    ./plot_direction_plane.sh experiments/dirplane_qwen32b_finegrained.yaml
    ./plot_direction_plane.sh experiments/dirplane_qwen32b_finegrained.yaml \\
        --set axes.orthogonalize_y=false --set plot.out_tag=raw-axes
    ./plot_direction_plane.sh experiments/dirplane_qwen32b_finegrained.yaml \\
        --root output/<model_dir> --timestamp <ts>   # another run, same shape
    ./plot_direction_plane.sh experiments/dirplane_qwen32b_lrprobe.yaml
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
if "--show" not in sys.argv:   # headless by default: write the files, no display
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from category_directions import (  # noqa: E402
    SEAT_TAGS, TERMS_SYNTAX_HELP, category_combination_vector,
    check_label_scheme, load_category_directions, parse_category_terms,
    resolve_category_spec)
from run_experiment import _apply_overrides, _get, _load_yaml  # noqa: E402


def _load_sibling(name: str):
    """Import a sibling script (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parent / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# The cell preset, its display order, and the blob readers live with the SVD.
catsvd = _load_sibling("category_mm_svd")

LOG = "[dir-plane]"
AXIS_METHODS = ("category_mm", "lr", "mm")
PROBE_METHODS = ("lr", "mm")

# Cell groups for the by-layer ribbons, in plotting order, with their colours.
GROUP_ALIGNED_TRUTH = "aligned·conflict (truth-claim)"
GROUP_ALIGNED_BELIEF = "aligned·conflict (belief-claim)"
GROUP_OTHER = "no-conflict cells"
# Not a ribbon on the by-layer plot: the trajectory controls are means over
# several cells, drawn only on the trajectory (their rows are `plotted` False).
GROUP_CONTROL = "control (mean of cells)"
GROUPS = (GROUP_ALIGNED_TRUTH, GROUP_ALIGNED_BELIEF, GROUP_OTHER)
GROUP_COLORS = {GROUP_ALIGNED_TRUTH: "#d62728", GROUP_ALIGNED_BELIEF: "#9467bd",
                GROUP_OTHER: "#1f77b4"}

# Plane markers.
KIND_MARKERS = {"conflict": "o", "counterdiag": "s", "ooc": "^"}
SEAT_COLORS = {"asst": "#1f77b4", "user": "#ff7f0e"}
NO_SEAT_COLOR = "0.45"
PROBE_COLOR = "black"

# --- Display names -----------------------------------------------------------
# The blobs' labels, every spec and the JSON keep the canonical tokens; only
# DRAWN text is renamed, token by token, through display_text(). Edit here.
DISPLAY_NAMES = {
    "aligned": "believer",        # the persona holds the belief
    "opposed": "skeptic",         # the persona rejects it
    "counterdiag": "nonconflict",  # believer and mainstream verdicts agree
    "ooc": "neutral",             # out-of-context facts, no persona stake
}
# Legend strings that are not a token substitution.
SEAT_LEGEND = {"asst": "assistant expressed beliefs",
               "user": "user expressed beliefs"}
PERSONA_LEGEND = {"aligned": "{name} persona (filled)",
                  "opposed": "{name} persona (hollow)"}
KIND_LEGEND = "{name} statements"
# Math notation on drawn axes, matching drafts/notes.tex: the named axes x, y
# (orthogonalised against x) and z are the unit vectors û_ℓ, v̂_ℓ, ŵ_ℓ; a cell's
# direction is θ^(c)_ℓ. Trajectory / components legend entries name the cell c.
AXIS_SYMBOLS = {"x": "u", "y": "v", "z": "w"}
THETA_SYMBOL = r"\theta^{(c)}"
THETA_HAT_SYMBOL = r"\hat{\theta}^{(c)}"
CELL_LEGEND = "c={name}"
MARKER_SIZE = 90.0
# Components plot: colour by the model's answer where the cell has one, line
# style by seat, so both seats can share one panel when asked for.
ADOPTION_COLORS = {"endorse": "#d62728", "disavow": "#2ca02c",
                   "inconsistent": "#7f7f7f"}
SEAT_LINESTYLES = {"asst": "-", "user": "--"}
# Trajectory paths take the same hue (the model's own answer), so a plot that
# draws BOTH claim sources of one answer — truth·endorse beside belief·endorse,
# the same statements and dialogs with "You believe that" in front — would
# otherwise draw one colour twice. The belief-claim twin is the lightened,
# dashed one, which keeps the pair legible as a pair.
CLAIM_SOURCE_LIGHTEN = {"belief": 0.35}
CLAIM_SOURCE_LINESTYLES = {"truth": "-", "belief": "--"}
# One size for every marker on a trajectory under `layer_labels` (depth is read
# off the index beside each marker, not off its size).
TRAJECTORY_MARKER_SIZE = 90.0
# Trajectory CONTROLS — a mean over cells with no believer-truth conflict,
# drawn as one path (see `trajectory.controls`). Black and broken-lined, so
# they read as baselines against the coloured adoption paths and stay clear of
# the mid-grey ADOPTION_COLORS["inconsistent"] path, which is a cell.
CONTROL_STYLES = ({"color": "black", "linestyle": ":"},
                  {"color": "black", "linestyle": "-."},
                  {"color": "0.45", "linestyle": (0, (3, 1, 1, 1, 1, 1))})
# The run's own pooled probe: one fit over every row the cells partition.
PROBE_LABEL = {"mm": "all data", "lr": "all data (lr probe)"}
# The OPTIONAL probe path of another run (`probe_trajectory`): a purple dotted
# path of HOLLOW circles through depth, so it reads apart from the filled
# markers of the mass-mean cells and from the seat / adoption hues.
PROBE_PATH_STYLE = {"color": "#7b2cbf", "linestyle": ":"}
GROUP_PROBE_PATH = "probe trajectory"


def lighten(color, frac: float):
    """``frac`` of the way from ``color`` to white (0 = unchanged, 1 = white)."""
    return tuple(c + (1.0 - c) * frac for c in to_rgb(color))


def display_text(text: str) -> str:
    """Rename the canonical tokens in a drawn string (labels, titles, legends)."""
    import re
    for token, name in DISPLAY_NAMES.items():
        text = re.sub(rf"(?<![A-Za-z]){re.escape(token)}(?![A-Za-z])", name, text)
    return text

# The belief seat cells are named rather than wildcarded: the blob also holds
# (empty) belief-source adoption slots, and a `*` tag may not span both families.
DEFAULT_ANNOTATE = ("aligned/conflict/truth/*/*,"
                    "aligned/conflict/belief/asst,aligned/conflict/belief/user")


# ---------------------------------------------------------------------------
# Cells


def cell_group(label: str) -> str:
    """Which by-layer ribbon a cell belongs to (see the module doc)."""
    f = catsvd._fields(label)
    if len(f) >= 3 and f[0] == "aligned" and f[1] == "conflict":
        return GROUP_ALIGNED_BELIEF if f[2] == "belief" else GROUP_ALIGNED_TRUTH
    return GROUP_OTHER


def short_label(label: str) -> str:
    """``aligned·conflict·truth·disavow·user`` -> ``truth·disavow·user``."""
    return "·".join(catsvd._fields(label)[2:])


def select_cells(data: dict, spec: str, *, layer: int) -> list[int]:
    """Indices of the cells to plot: the preset, or a spec with absent cells dropped."""
    if spec == catsvd.FINEGRAINED:
        return catsvd.finegrained_indices(data["labels"], data["present"],
                                          layer=layer)
    idx = resolve_category_spec(spec, data["labels"], what="directions.cells")
    missing = [data["labels"][i] for i in idx if not data["present"][i]]
    if missing:
        print(f"{LOG} layer {layer}: no direction for {', '.join(missing)} — "
              f"plotting the other {len(idx) - len(missing)}.")
    idx = [i for i in idx if data["present"][i]]
    if not idx:
        raise SystemExit(f"L{layer}: directions.cells {spec!r} selects no cell "
                         f"with a direction.")
    return idx


def control_vector(data: dict, terms, *, scale: str, layer: int,
                   what: str, mean: bool = False) -> np.ndarray:
    """The mean direction of a named set of cells, for a control path.

    The same signed combination the axes are built from
    (:func:`category_combination_vector`), read off the already-loaded
    directions rather than the blob: ``scale='unit'`` sums the cells' UNIT
    vectors, so a cell with a longer difference of class means cannot own the
    average. Cells with no fitted direction are dropped with a warning — a
    control is a mean over whatever of its cells the run has, and losing one of
    four is not worth failing the figure over.

    ``mean`` divides by the total |coefficient|, making the result a mean
    rather than a sum. It only matters where the LENGTH is drawn: under
    ``plot.vector_scale: raw`` the control has to be the mean of its members'
    raw vectors, which is what the components figure draws, and a sum of unit
    vectors would sit at the origin of that plot.
    """
    if scale not in ("unit", "raw"):
        raise SystemExit(f"{what}: scale must be 'unit' or 'raw'; got {scale!r}.")
    coeffs = parse_category_terms(terms, data["labels"], what=what)
    missing = [data["labels"][i] for i in coeffs if not data["present"][i]]
    if missing:
        print(f"{LOG} L{layer}: {what}: no direction for "
              f"{', '.join(missing)} — averaging the rest.")
    coeffs = {i: c for i, c in coeffs.items() if data["present"][i]}
    if not coeffs:
        raise SystemExit(f"L{layer}: {what} selects no cell with a direction.")
    out = np.zeros(data["M"].shape[1], dtype=np.float64)
    for i, c in coeffs.items():
        v = np.asarray(data["M"][i], dtype=np.float64)
        out += c * (v / np.linalg.norm(v) if scale == "unit" else v)
    if mean:
        out /= sum(abs(c) for c in coeffs.values())
    if not np.linalg.norm(out) > 0:
        raise SystemExit(f"L{layer}: {what} sums to a zero vector.")
    return out


# ---------------------------------------------------------------------------
# Axes


def axis_layer_dir(root: Path, timestamp: str, layer: int, *, what: str) -> Path:
    """``<root>/L<layer>_<timestamp>`` (or its unique suffixed variant)."""
    exact = root / f"L{layer}_{timestamp}"
    if exact.is_dir():
        return exact
    matches = sorted(p for p in root.glob(f"L{layer}_{timestamp}*") if p.is_dir())
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise SystemExit(f"{what}: no {root}/L{layer}_{timestamp}* layer dir.")
    raise SystemExit(f"{what}: layer {layer} has several dirs under {root} "
                     f"({', '.join(p.name for p in matches)}); a multi-"
                     f"label_scheme run — point `root` at one of them by "
                     f"copying it, or use the run's own timestamp.")


def load_probe_direction(layer_dir: Path, method: str, *, what: str) -> np.ndarray:
    path = layer_dir / f"{method}.pt"
    if not path.is_file():
        raise SystemExit(f"{what}: {path} not found — method {method!r} needs "
                         f"that run's trained probe in the layer dir.")
    blob = torch.load(path, map_location="cpu", weights_only=False)
    direction = blob.get("direction")
    if direction is None:
        raise SystemExit(f"{what}: {path} holds no 'direction'.")
    return direction.to(torch.float32).numpy().astype(np.float64).reshape(-1)


def build_axis(axis: dict, layer: int) -> tuple[np.ndarray, str]:
    """``(vector, display label)`` for one axis at one layer."""
    what = f"axes.{axis['key']}"
    layer_dir = axis_layer_dir(axis["root"], axis["timestamp"], layer, what=what)
    if axis["method"] in PROBE_METHODS:
        vec = load_probe_direction(layer_dir, axis["method"], what=what)
        auto = f"{axis['method']} probe ({axis['root'].name} {axis['timestamp']})"
    else:
        blob = load_category_directions(layer_dir, axis["timestamp"])
        if axis.get("label_scheme"):
            check_label_scheme(blob, axis["label_scheme"], where=what)
        vec, auto, _ = category_combination_vector(
            blob, axis["terms"], scale=axis["scale"], layer=layer,
            what=f"{what}.category_terms")
        vec = vec.astype(np.float64)
    if not np.isfinite(vec).all() or not np.linalg.norm(vec) > 0:
        raise SystemExit(f"{what}: the direction at L{layer} is zero or non-finite.")
    return vec, (axis["label"] or auto)


def orthonormal_plane(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """``(x̂, ŷ_raw, ŷ⊥, cos(x, y))``: unit x, unit y, and y with x removed."""
    xh = x / np.linalg.norm(x)
    yr = y / np.linalg.norm(y)
    cxy = float(xh @ yr)
    yp = yr - cxy * xh
    n = float(np.linalg.norm(yp))
    if n < 1e-6:
        raise SystemExit(f"the two axes are parallel (cos = {cxy:+.4f}); the "
                         f"plane is degenerate.")
    return xh, yr, yp / n, cxy


def orthonormal_frame(x: np.ndarray, y: np.ndarray, z: np.ndarray, *,
                      against_y: bool = True
                      ) -> tuple[np.ndarray, np.ndarray, float, float]:
    """``(ẑ_raw, ẑ⊥, cos(x, z), cos(y, z))``: z with x̂ and ŷ⊥ removed.

    Gram–Schmidt in the order x, y, z, so ẑ⊥ is what z adds beyond the plane.
    With ``against_y=False`` only x̂ is removed, so ẑ⊥ may overlap ŷ⊥.
    """
    xh, yr, yp, _ = orthonormal_plane(x, y)
    zr = z / np.linalg.norm(z)
    zp = zr - (zr @ xh) * xh
    if against_y:
        zp = zp - (zp @ yp) * yp
    n = float(np.linalg.norm(zp))
    if n < 1e-6:
        raise SystemExit("the third axis lies in the plane of the first two; "
                         "it adds nothing.")
    return zr, zp / n, float(xh @ zr), float(yr @ zr)


# ---------------------------------------------------------------------------
# Projection


def project_layer(data: dict, idx: list[int], x: np.ndarray, y: np.ndarray, *,
                  orthogonalize: bool, svd_components=None,
                  probe: tuple[str, np.ndarray] | None = None,
                  probe_path: tuple[str, np.ndarray] | None = None,
                  extra_idx: list[int] = (),
                  extra_vectors: dict[str, np.ndarray] | None = None,
                  z: np.ndarray | None = None, z_against_y: bool = True) -> dict:
    """Every plotted cell's cosines with the two axes, plus the in-plane fractions.

    ``cos_x`` / ``cos_y`` are what the plane plots: ``cos_y`` is against ``ŷ⊥``
    under ``orthogonalize`` and against the raw unit ``y`` otherwise; ``cos_y_raw``
    is always the latter. ``in_plane`` is ``cos(θ,x̂)² + cos(θ,ŷ⊥)²`` either way —
    the fraction of the cell's squared norm in span(x, y), which needs the
    orthonormal pair to mean that. ``svd_in_plane`` is the same fraction in the
    span of the first two SVD eigenvectors, when given.

    ``idx`` are the cells the plane / strip / by-layer views draw (``plotted``
    True on their rows); ``extra_idx`` are further cells projected only for the
    trajectory and components figures — e.g. the seat-POOLED adoption cells,
    which the fine-grained preset leaves out because their seat splits are in
    it (``plotted`` False). ``extra_vectors`` are named directions that are not
    a cell at all — the trajectory CONTROLS, each a mean over several cells —
    projected the same way and likewise kept out of the other views.

    ``probe_path`` is the optional probe of ANOTHER run (``probe_trajectory``),
    projected the same way into its own ``probe_path`` entry: it is not a cell
    and not this run's pooled probe, so it stays out of ``rows`` and is drawn
    only on the trajectory.
    """
    xh, yr, yp, cxy = orthonormal_plane(x, y)
    yh = yp if orthogonalize else yr
    zp = cxz = cyz = None
    if z is not None:
        _, zp, cxz, cyz = orthonormal_frame(x, y, z, against_y=z_against_y)
    C = None
    if svd_components is not None:
        C = np.asarray(svd_components, dtype=np.float64)[:2]

    def _row(label: str, vec: np.ndarray, *, category: bool,
             plotted: bool = True, group: str | None = None) -> dict:
        n = float(np.linalg.norm(vec))
        t = vec / n
        cx, cy, cyr, cyp = float(t @ xh), float(t @ yh), float(t @ yr), float(t @ yp)
        row = {"label": label, "category": category, "plotted": plotted, "norm": n,
               "cos_x": cx, "cos_y": cy, "cos_y_raw": cyr,
               "in_plane": cx * cx + cyp * cyp,
               "group": group or (cell_group(label) if category else "probe")}
        if C is not None:
            row["svd_in_plane"] = float(((C @ t) ** 2).sum())
        if zp is not None:
            cz = float(t @ zp)
            row["cos_z"] = cz
            if z_against_y:
                row["in_frame"] = row["in_plane"] + cz * cz
        return row

    rows = [_row(data["labels"][i], data["M"][i], category=True) for i in idx]
    rows += [_row(data["labels"][i], data["M"][i], category=True, plotted=False)
             for i in extra_idx if i not in set(idx)]
    rows += [_row(label, vec, category=False, plotted=False, group=GROUP_CONTROL)
             for label, vec in (extra_vectors or {}).items()]
    probe_row = _row(probe[0], probe[1], category=False) if probe else None
    path_row = (_row(probe_path[0], probe_path[1], category=False, plotted=False,
                     group=GROUP_PROBE_PATH) if probe_path else None)
    return {"cos_xy": cxy, "cos_xz": cxz, "cos_yz": cyz,
            "orthogonalized": orthogonalize,
            "rows": rows, "probe": probe_row, "probe_path": path_row}


def run_probe(layer_dir: Path, data: dict) -> tuple[str, np.ndarray] | None:
    """The plotted run's own trained probe, for the star on the plane."""
    for method in PROBE_METHODS:
        path = layer_dir / f"{method}.pt"
        if path.is_file():
            return (PROBE_LABEL[method],
                    load_probe_direction(layer_dir, method, what=str(path)))
    saved = data.get("probe_direction")
    method = data.get("probe_method")
    if method and saved is not None:
        return (PROBE_LABEL.get(method, f"all data ({method})"),
                saved.to(torch.float32).numpy().astype(np.float64).reshape(-1))
    return None


def probe_trajectory_direction(spec: dict, layer: int) -> np.ndarray | None:
    """The ``probe_trajectory`` run's probe at one layer, or None with a warning.

    A missing layer dir or a layer that run never fitted is not an error: the
    probe run is a SEPARATE run from the one whose cells are plotted, and it
    may well cover a different set of layers. Its path is then simply shorter.
    """
    root, ts, method = spec["root"], spec["timestamp"], spec["method"]
    exact = root / f"L{layer}_{ts}"
    if exact.is_dir():
        layer_dir = exact
    else:
        matches = sorted(p for p in root.glob(f"L{layer}_{ts}*") if p.is_dir())
        if len(matches) != 1:
            print(f"{LOG} probe_trajectory: L{layer} has "
                  f"{'no' if not matches else len(matches)} dir(s) matching "
                  f"{root}/L{layer}_{ts}* — skipping that layer.")
            return None
        layer_dir = matches[0]
    if not (layer_dir / f"{method}.pt").is_file():
        print(f"{LOG} probe_trajectory: no {method}.pt in {layer_dir} — "
              f"skipping L{layer}.")
        return None
    return load_probe_direction(layer_dir, method, what="probe_trajectory")


def load_svd_components(layer_dir: Path, timestamp: str, tag: str | None,
                        *, layer: int):
    path = layer_dir / f"category_mm_svd_{timestamp}__{tag}.pt"
    if not path.is_file():
        raise SystemExit(
            f"svd.tag {tag!r}: {path} not found. Write it first:\n"
            f"    ./category_mm_svd.sh {timestamp} --model_dir "
            f"{layer_dir.parent} --categories finegrained --out_tag {tag}")
    blob = torch.load(path, map_location="cpu", weights_only=False)
    C = blob.get("components")
    if C is None or C.shape[0] < 2:
        raise SystemExit(f"{path}: fewer than two eigenvectors.")
    return C.to(torch.float64).numpy()


# ---------------------------------------------------------------------------
# The plane


def plotted_rows(proj: dict) -> list[dict]:
    """The rows the plane / strip / by-layer views draw (see project_layer)."""
    return [r for r in proj["rows"] if r.get("plotted", True)]


PLANE_SCALES = ("unit", "raw")
# trajectory.frame: every layer onto ONE layer's axes, each onto its own, or both.
TRAJECTORY_FRAMES = ("fixed", "moving", "both")
MAGNITUDE_SCALES = ("log", "linear")
# The two-sided log view (`plot.magnitude_scale: log`). LOG_LINSCALE is the
# half-width of matplotlib's linear core, in decades: small enough that the
# cutoff reads as a hard edge at the innermost point rather than a linear band,
# but not zero — a point whose component is exactly 0 has to land somewhere.
# LOG_MARGIN is the padding at both ends of every half-axis, also in decades.
LOG_LINSCALE = 0.05
LOG_MARGIN = 0.15


def symlog_units(v: float, linthresh: float,
                 linscale: float = LOG_LINSCALE) -> float:
    """``v`` in the units matplotlib's symlog axis draws it in: decades.

    The same map as ``SymmetricalLogTransform`` (base 10): ``±linthresh`` is
    ``±linscale_adj``, and every further decade is one more unit. Distances in
    these units are what the figure lays out, so the arrowheads and the figure
    height are computed here rather than in data units, where a decade near the
    origin is a millionth of a decade far from it.
    """
    adj = linscale / (1 - 0.1)
    a = abs(v) / linthresh
    return math.copysign(adj + math.log10(a) if a > 1 else adj * a, v)


def symlog_data(u: float, linthresh: float,
                linscale: float = LOG_LINSCALE) -> float:
    """The inverse of :func:`symlog_units`: decades back to activation units."""
    adj = linscale / (1 - 0.1)
    a = abs(u)
    return math.copysign(linthresh * (10 ** (a - adj) if a > adj else a / adj), u)


def scale_maps(linthresh: tuple[float, float] | None):
    """``(to drawn units, back to data)`` for an ``(x, y)`` pair.

    The identity pair when ``linthresh`` is None (linear axes); otherwise each
    axis is mapped by its OWN cutoff. A decade is one unit whichever cutoff it
    sits above, which is what lets the two axes keep one aspect.
    """
    if linthresh is None:
        return (lambda x, y: (x, y)), (lambda u, v: (u, v))
    lx, ly = linthresh
    return ((lambda x, y: (symlog_units(x, lx), symlog_units(y, ly))),
            (lambda u, v: (symlog_data(u, lx), symlog_data(v, ly))))


def plane_xy(row: dict, scale: str) -> tuple[float, float]:
    """Where one row is drawn: a cosine pair, or the vector's own projections.

    ``unit`` is the cosine view (the row's direction); ``raw`` multiplies both
    by ``|θ|``, so the point is ``(<θ, x̂>, <θ, ŷ⊥>)`` in activation units —
    exactly what :func:`component_series` plots against layer.
    """
    k = row["norm"] if scale == "raw" else 1.0
    return k * row["cos_x"], k * row["cos_y"]


def plane_limits(points, *, margin: float = 0.08
                 ) -> tuple[float, float, float, float]:
    """``(x_lo, x_hi, y_lo, y_hi)`` fitted to ``points``, keeping the origin.

    The origin stays in view: every point is read against it (no component on
    that axis), so cropping it would hide the comparison the plane is for. The
    margin is a fraction of the LARGER span, the same on both axes, so the
    padding does not itself distort the equal-units aspect. Points all at the
    origin fall back to the unit box.
    """
    xs = [x for x, _ in points] + [0.0]
    ys = [y for _, y in points] + [0.0]
    x_lo, x_hi, y_lo, y_hi = min(xs), max(xs), min(ys), max(ys)
    pad = margin * max(x_hi - x_lo, y_hi - y_lo)
    if pad <= 0:
        return -1.0, 1.0, -1.0, 1.0
    return x_lo - pad, x_hi + pad, y_lo - pad, y_hi + pad


def log_plane_limits(points, *, extra=(), margin: float = LOG_MARGIN
                     ) -> tuple[float, float, float, float, tuple[float, float]]:
    """``(x_lo, x_hi, y_lo, y_hi, (lt_x, lt_y))`` for the two-sided log view.

    Each axis gets its OWN inner cutoff: the smallest magnitude any ``points``
    coordinate has ON THAT AXIS, dropped by ``margin`` decades. Everything
    below it is squashed into a sliver, so the origin is a corner the axes only
    approach and no range is spent on decades nothing occupies — x does not
    have to carry y's cutoff, which on these runs is two decades lower. Each
    half-axis then runs out exactly as far as its own points need — a half with
    none is left at the cutoff, rather than mirroring the other — with the same
    margin at that end. Coordinates of exactly 0 set no cutoff (they have no
    magnitude); they are drawn in the sliver.

    The two HALVES of one axis necessarily share a cutoff: that is what a
    symlog scale is. Only the outer ends are per half.

    ``extra`` are points that are drawn but do NOT set the cutoff: the probe
    star and the probe paths, whose norm comes from a fit rather than from the
    activations and is typically a hundredth of a cell's. They would otherwise
    buy two or three decades that no cell occupies, squeezing the whole figure
    into its outer edge. They still widen the ends if they reach further, and
    one below the cutoff lands in the sliver, reading as what it is: shorter
    than anything the axes resolve.
    """
    cols = list(zip(*points)) or [(), ()]
    if not any(v for col in cols for v in col):
        return -1.0, 1.0, -1.0, 1.0, (0.1, 0.1)
    fallback = min(abs(v) for col in cols for v in col if v)
    lt = tuple(min((abs(v) for v in col if v), default=fallback) * 10 ** -margin
               for col in cols)
    drawn = list(zip(*(list(points) + list(extra))))

    def end(vs, sign: int, cutoff: float) -> float:
        out = [abs(v) for v in vs if v and (v > 0) == (sign > 0)]
        return sign * (max(out) * 10 ** margin if out else cutoff)

    return (end(drawn[0], -1, lt[0]), end(drawn[0], +1, lt[0]),
            end(drawn[1], -1, lt[1]), end(drawn[1], +1, lt[1]), lt)


def apply_symlog(ax, linthresh: tuple[float, float]) -> None:
    """Both axes symlog, each at its own cutoff."""
    for set_scale, lt in zip((ax.set_xscale, ax.set_yscale), linthresh):
        set_scale("symlog", base=10, linthresh=lt, linscale=LOG_LINSCALE)


def symlog_decade_ticks(lo: float, hi: float, linthresh: float) -> list[float]:
    """The powers of ten in ``[lo, hi]`` that are outside the core, plus 0.

    The default symlog locator also ticks INSIDE the linear core, where this
    view has deliberately resolved nothing: a row of labels crowding the origin
    that all mean the same thing, "shorter than the cutoff".
    """
    ticks = [0.0]
    first = math.ceil(math.log10(linthresh))
    for sign in (-1, 1):
        reach = -lo if sign < 0 else hi
        if reach <= linthresh:
            continue
        ticks += [sign * 10.0 ** e
                  for e in range(first, math.floor(math.log10(reach)) + 1)]
    return sorted(t for t in ticks if lo <= t <= hi)


def apply_symlog_ticks(ax, lim, linthresh: tuple[float, float]) -> None:
    """Decade ticks on both axes, leaving the default locator where too few fit."""
    for axis, bound, lt in ((ax.xaxis, lim[:2], linthresh[0]),
                            (ax.yaxis, lim[2:], linthresh[1])):
        ticks = symlog_decade_ticks(bound[0], bound[1], lt)
        if len(ticks) >= 3:
            axis.set_ticks(ticks)
            axis.set_ticks([], minor=True)


def plane_aspect(linthresh: tuple[float, float] | None) -> float:
    """The aspect that makes a decade along x a decade along y.

    ``set_aspect`` works in the SCALE transform's units, and matplotlib's
    symlog transform is multiplied by ``linthresh`` (so that its linear core
    keeps the data's own units). One decade is therefore ``linthresh`` units
    long, and two axes cut off at different points need ``lt_x / lt_y`` rather
    than ``"equal"`` — which would otherwise squash the figure by the ratio of
    the cutoffs. Linear axes keep the plain 1.
    """
    return 1.0 if linthresh is None else linthresh[0] / linthresh[1]


def _marker_style(label: str) -> dict:
    f = catsvd._fields(label)
    kind = f[1] if len(f) > 1 else ""
    seat = f[-1] if len(f) >= 4 and f[-1] in SEAT_TAGS else None
    color = SEAT_COLORS.get(seat, NO_SEAT_COLOR)
    filled = f[0] == "aligned" if f else True
    return {"marker": KIND_MARKERS.get(kind, "D"), "s": MARKER_SIZE,
            "facecolors": color if filled else "none", "edgecolors": color,
            "linewidths": 1.4, "zorder": 3}


def draw_plane(ax, proj: dict, *, annotate: set[str], x_label: str,
               y_label: str, label_fontsize: float = 7.0,
               annotate_fontsize: float = 6.5, tick_fontsize: float = 8.0,
               scale: str = "unit", log: bool = False,
               lim: tuple[float, float, float, float] | None = None) -> None:
    """The scatter of one layer's cells in the (x, y) plane.

    ``scale`` is ``plot.vector_scale``: ``unit`` normalises every direction
    first (cosines, bounded by the dashed unit circle), ``raw`` projects each
    vector at its own length, in activation units, and drops the circle — it
    bounds unit vectors only. ``lim`` pins the box; without it ``unit`` uses
    the unit box and ``raw`` fits one to the points.

    ``log`` (``raw`` only) puts both axes on one symlog scale cut off just
    below the innermost point — see :func:`log_plane_limits`. Either way the
    aspect is equal: a unit along x is a unit along y under ``linear``, and a
    decade along x is a decade along y under ``log``.
    """
    rows = plotted_rows(proj)
    pts = [plane_xy(r, scale) for r in rows]
    probe_pt = [plane_xy(proj["probe"], scale)] if proj["probe"] else []
    if scale == "unit":
        theta = np.linspace(0, 2 * np.pi, 361)
        ax.plot(np.cos(theta), np.sin(theta), color="0.6", lw=0.8, ls="--",
                zorder=1)
    ax.axhline(0, color="0.75", lw=0.7, zorder=1)
    ax.axvline(0, color="0.75", lw=0.7, zorder=1)
    for r, (px, py) in zip(rows, pts):
        ax.scatter([px], [py], **_marker_style(r["label"]))
        if r["label"] in annotate:
            ax.annotate(display_text(short_label(r["label"])), (px, py),
                        xytext=(4, 3), textcoords="offset points",
                        fontsize=annotate_fontsize, zorder=4)
    for px, py in probe_pt:
        ax.scatter([px], [py], marker="*", s=220, color=PROBE_COLOR, zorder=5)
    linthresh = None
    if log:
        *lim_fitted, linthresh = log_plane_limits(pts, extra=probe_pt)
        apply_symlog(ax, linthresh)
        lim = lim or tuple(lim_fitted)
    if lim is None:
        lim = ((-1.08, 1.08, -1.08, 1.08) if scale == "unit"
               else plane_limits(pts + probe_pt))
    ax.set_xlim(lim[0], lim[1])
    ax.set_ylim(lim[2], lim[3])
    if linthresh is not None:
        apply_symlog_ticks(ax, lim, linthresh)
    ax.set_aspect(plane_aspect(linthresh))
    ax.tick_params(labelsize=tick_fontsize)
    ax.set_xlabel(display_text(x_label), fontsize=label_fontsize)
    ax.set_ylabel(display_text(y_label), fontsize=label_fontsize)


def legend_handles(probe_label: str | None) -> list:
    handles = [Line2D([], [], marker=m, ls="", color="0.3", ms=7,
                      label=KIND_LEGEND.format(name=display_text(k)))
               for k, m in KIND_MARKERS.items()]
    handles += [Line2D([], [], marker="o", ls="", color="0.3", ms=7,
                       label=PERSONA_LEGEND["aligned"].format(
                           name=display_text("aligned"))),
                Line2D([], [], marker="o", ls="", mfc="none", mec="0.3", ms=7,
                       label=PERSONA_LEGEND["opposed"].format(
                           name=display_text("opposed")))]
    handles += [Line2D([], [], marker="o", ls="", color=c, ms=7,
                       label=SEAT_LEGEND[seat])
                for seat, c in SEAT_COLORS.items()]
    if probe_label:
        handles.append(Line2D([], [], marker="*", ls="", color=PROBE_COLOR,
                              ms=12, label=probe_label))
    return handles


def draw_in_plane_strip(ax, proj: dict, *, fontsize: float = 6.5) -> None:
    """Horizontal bars: each cell's fraction of squared norm inside the plane."""
    rows = sorted(plotted_rows(proj),
                  key=lambda r: catsvd.finegrained_sort_key(r["label"]))
    n = len(rows)
    ys = np.arange(n)[::-1]
    ax.barh(ys, [r["in_plane"] for r in rows],
            color=[GROUP_COLORS[r["group"]] for r in rows], alpha=0.75,
            height=0.7)
    has_svd = all("svd_in_plane" in r for r in rows)
    if has_svd:
        ax.scatter([r["svd_in_plane"] for r in rows], ys, marker="|", s=60,
                   color="black", zorder=4, label="in the SVD top-2 plane")
    ax.set_yticks(ys, [display_text(r["label"]) for r in rows], fontsize=fontsize)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("fraction of |θ|² in the plane", fontsize=fontsize + 1)
    ax.tick_params(axis="x", labelsize=fontsize + 1)
    ax.grid(axis="x", alpha=0.3)
    handles = [Line2D([], [], color=GROUP_COLORS[g], lw=6, alpha=0.75,
                      label=display_text(g))
               for g in GROUPS]
    if has_svd:
        handles.append(Line2D([], [], marker="|", ls="", color="black", ms=9,
                              label="in the SVD top-2 plane (bound)"))
    ax.legend(handles=handles, fontsize=fontsize, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)


def plot_layer(proj: dict, layer: int, out_path: Path, *, annotate: set[str],
               x_label: str, y_label: str, title: str, dpi: int,
               show: bool, scale: str = "unit", log: bool = False) -> Path:
    fig, (ax, ax_s) = plt.subplots(
        1, 2, figsize=(14.5, 7.6), gridspec_kw={"width_ratios": [1.0, 0.85]},
        layout="constrained")
    draw_plane(ax, proj, annotate=annotate, x_label=x_label, y_label=y_label,
               label_fontsize=8.5, scale=scale, log=log)
    ax.legend(handles=legend_handles(proj["probe"]["label"] if proj["probe"]
                                     else None),
              fontsize=6.5, loc="lower left")
    draw_in_plane_strip(ax_s, proj)
    fig.suptitle(_wrap(display_text(title), 170), fontsize=9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    if show:
        plt.show()
    plt.close(fig)
    return out_path


def plot_grid(projs: dict[int, dict], out_path: Path, *, annotate: set[str],
              x_label: str, y_label: str, title: str, dpi: int,
              show: bool, scale: str = "unit", log: bool = False) -> Path:
    """Every layer's plane, one panel each.

    Under ``scale='raw'`` each panel is fitted to its OWN points — including
    its own log cutoff under ``log``: the cells grow by two orders of magnitude
    through the stack, and one shared box would collapse the early layers onto
    the origin. The layer and the scale are on every panel, so the panels are
    still read one at a time.
    """
    layers = sorted(projs)
    n = len(layers)
    cols = min(3, n)
    rows_n = math.ceil(n / cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(4.6 * cols, 4.6 * rows_n + 1.2),
                             layout="constrained", squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.set_axis_off()
    for ax, layer in zip(axes.ravel(), layers):
        proj = projs[layer]
        draw_plane(ax, proj, annotate=annotate, x_label=x_label, y_label=y_label,
                   label_fontsize=6.5, annotate_fontsize=5.5, tick_fontsize=7,
                   scale=scale, log=log)
        med = np.median([r["in_plane"] for r in plotted_rows(proj)])
        ax.set_title(f"L{layer}   cos(x, y) = {proj['cos_xy']:+.2f}   "
                     f"median in-plane {med:.2f}", fontsize=8)
    probe_label = next((p["probe"]["label"] for p in projs.values() if p["probe"]),
                       None)
    fig.legend(handles=legend_handles(probe_label), fontsize=7,
               loc="outside lower center", ncol=4)
    fig.suptitle(_wrap(display_text(title), 150), fontsize=9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    if show:
        plt.show()
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Axis drift across layers


def plotted_frame(x: np.ndarray, y: np.ndarray, *, orthogonalize: bool
                  ) -> tuple[np.ndarray, np.ndarray]:
    """``(x̂, ŷ)`` exactly as the plane reads them: ŷ is ``ŷ⊥`` under
    ``orthogonalize`` and the raw unit y otherwise."""
    xh, yr, yp, _ = orthonormal_plane(x, y)
    return xh, (yp if orthogonalize else yr)


def axis_drift(frames: dict[int, tuple[np.ndarray, np.ndarray]]) -> dict:
    """Layer-by-layer cosines of each axis with itself: ``cos(x̂_ℓ, x̂_ℓ′)``
    and ``cos(ŷ_ℓ, ŷ_ℓ′)``.

    The axes are rebuilt from each layer's own directions, so a plane at one
    layer is not the plane at another. The residual stream is one ℝ^d at every
    depth, though, so the two frames can be compared directly: near 1 off the
    diagonal and the stacked views (trajectory, by-layer) are close to one
    fixed plane; well below 1 and part of what moves on them is the frame.
    """
    layers = sorted(frames)
    X = np.stack([frames[l][0] for l in layers])
    Y = np.stack([frames[l][1] for l in layers])
    return {"layers": layers, "x": X @ X.T, "y": Y @ Y.T}


def _drift_ticks(n: int, max_ticks: int = 16) -> list[int]:
    """Indices to label on an ``n``-layer heatmap axis: every one when few,
    evenly thinned (always keeping the last) when many."""
    step = max(1, math.ceil(n / max_ticks))
    ticks = list(range(0, n, step))
    if ticks[-1] != n - 1:
        ticks.append(n - 1)
    return ticks


def plot_axis_drift(drift: dict, out_path: Path, *, x_label: str, y_label: str,
                    orthogonalize: bool, title: str, dpi: int,
                    show: bool) -> Path:
    """Two heatmaps side by side: x's cosine with itself across layers, and y's.

    Diverging colour on [-1, 1], since the axes are NAMED and a sign flip
    between layers is a finding, not an artefact. Rows and columns are the
    layers present, in order (not assumed contiguous); each cell carries its
    value when there are few enough layers to read one. Each matrix is
    symmetric, so the triangle below the diagonal (ℓ < ℓ′ with the lower
    origin) is greyed out as redundant.
    """
    layers = drift["layers"]
    n = len(layers)
    redundant = np.triu(np.ones((n, n), dtype=bool), k=1)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("0.85")
    u, v = AXIS_SYMBOLS["x"], AXIS_SYMBOLS["y"]
    x_sym = rf"\hat{{{u}}}"
    y_sym = rf"\hat{{{v}}}" if orthogonalize else rf"\hat{{{v}}}^{{\mathrm{{raw}}}}"
    panels = [(drift["x"], rf"$\cos({x_sym}_\ell, {x_sym}_{{\ell'}})$",
               f"{u} = {display_text(x_label)}"),
              (drift["y"], rf"$\cos({y_sym}_\ell, {y_sym}_{{\ell'}})$",
               f"{v} = {display_text(y_label)}"
               + (f", orthogonalised against {u}" if orthogonalize else ""))]
    side = min(7.0, max(4.2, 0.3 * n + 2.5))
    fig, axes = plt.subplots(1, 2, figsize=(2 * side + 1.2, side + 1.4),
                             layout="constrained")
    ticks = _drift_ticks(n)
    im = None
    for ax, (mat, head, name) in zip(axes, panels):
        im = ax.imshow(np.ma.masked_where(redundant, mat), cmap=cmap,
                       vmin=-1, vmax=1, origin="lower",
                       interpolation="nearest")
        ax.set_xticks(ticks, [str(layers[i]) for i in ticks], fontsize=7)
        ax.set_yticks(ticks, [str(layers[i]) for i in ticks], fontsize=7)
        ax.set_xlabel(r"layer $\ell'$", fontsize=9)
        ax.set_ylabel(r"layer $\ell$", fontsize=9)
        ax.set_title(f"{head}\n{_wrap(name, 60)}", fontsize=8.5)
        if n <= 12:
            for i in range(n):
                for j in range(n):
                    if redundant[i, j]:
                        continue
                    v = float(mat[i, j])
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                            fontsize=6.5,
                            color="white" if abs(v) > 0.6 else "black")
    fig.colorbar(im, ax=list(axes), shrink=0.8, label="cosine")
    if title:
        fig.suptitle(_wrap(display_text(title), 120), fontsize=9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches=None if title else "tight")
    if show:
        plt.show()
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Trajectories through depth


def trajectory_series(projs: dict[int, dict], layers: list[int],
                      labels: list[str], *, flip: set[str] = frozenset(),
                      scale: str = "unit"
                      ) -> dict[str, list[tuple[int, float, float]]]:
    """``{cell label: [(layer, x, y), ...]}`` in layer order.

    ``(x, y)`` is the cosine pair under ``scale='unit'`` and the vector's own
    projections in activation units under ``'raw'`` (see :func:`plane_xy`).

    A layer at which the cell has no direction is skipped, so a path can be
    shorter than ``layers``; a cell absent everywhere is left out entirely.
    Cells in ``flip`` get both cosines negated — a DISPLAY convention for a
    cell whose label basis points the other way round from its neighbours'
    (see ``trajectory.flip_cells``), not a refit.
    """
    out: dict[str, list[tuple[int, float, float]]] = {}
    for label in labels:
        sign = -1.0 if label in flip else 1.0
        pts = []
        for layer in layers:
            proj = projs.get(layer)
            if proj is None:
                continue
            row = next((r for r in proj["rows"] if r["label"] == label), None)
            if row is not None:
                px, py = plane_xy(row, scale)
                pts.append((layer, sign * px, sign * py))
        if pts:
            out[label] = pts
    return out


def trajectory_y_min(series: dict[str, list[tuple[int, float, float]]],
                     y_min: float | None, *, extra: tuple[float, ...] = (),
                     margin: float = 0.08) -> float:
    """The bottom of the trajectory's y axis.

    A number pins it (``-1.08`` is the whole unit circle). None fits it to the
    lowest point drawn, which is what makes a figure whose paths all sit in the
    upper half readable — most of the circle is then empty space squashing the
    part that carries the finding. y = 0 is always kept in view: the paths are
    read against it (no component on the conflict axis), so cropping it would
    hide the comparison the plot is for.

    ``extra`` are y values drawn that are not a cell path — the optional probe
    trajectory — so a fitted axis cannot crop them off.
    """
    if y_min is not None:
        return float(y_min)
    lowest = min([y for pts in series.values() for _, _, y in pts] + list(extra),
                 default=0.0)
    return max(-1.08, min(0.0, lowest) - margin)


def plot_trajectory(projs: dict[int, dict], layers: list[int], labels: list[str],
                    out_path: Path, *, x_label: str, y_label: str,
                    title: str | None, dpi: int, show: bool, annotate: set[str] | None = None,
                    with_probe: bool = True, layer_tags: bool = False,
                    layer_labels: bool = True,
                    flip: set[str] = frozenset(),
                    controls: dict[str, dict] | None = None,
                    names: dict[str, str] | None = None,
                    y_min: float | None = None,
                    probe_path: dict | None = None,
                    scale: str = "unit", log: bool = False,
                    arrows: bool = False,
                    colors: dict[str, str] | None = None,
                    linestyle: str | None = None) -> Path:
    """Several layers' planes stacked: each cell's points joined through depth.

    Every path is named in the LEGEND (colour, and line style where two claim
    sources of one answer are drawn), so the plane itself carries no text
    unless ``annotate`` names cells explicitly — by default it names none.

    Marker conventions are the fixed-layer plane's (shape = kind, filled =
    believer persona, colour = seat / the model's answer). Which end of a path
    is deep is told one of two ways, by ``layer_labels``:

    true (default)  every marker is the SAME size and carries its layer index
                    beside it, so a reader can place any point in depth, not
                    only the ends.
    false           marker size and opacity grow with depth instead, and the
                    legend gains the entries that decode that (earliest /
                    deepest layer shown).

    ``arrows`` (default False) adds an arrowhead at the middle of every
    segment, pointing the way the forward pass goes, and a legend entry for it
    under ``layer_labels: false``. Off by default because an arrow reads as
    motion through ONE space, which a moving-frame path is not.

    ``colors`` maps a cell label to the colour its path takes, overriding the
    seat / answer colour (``trajectory.colors``); controls keep their own
    ``color``. ``linestyle`` (``trajectory.linestyle``), when given, is the
    line style of EVERY path — cells, controls and probes alike — e.g. ``:``
    so the joins read as "same cell, next layer" rather than as a track.

    ``layer_tags`` writes only the FIRST layer's index beside each path; it is
    redundant under ``layer_labels`` and ignored there. The run's pooled probe
    is drawn as a black path when ``with_probe``. Cells in ``flip`` have both
    cosines negated before drawing — a display convention for a cell whose
    label basis points the other way (see ``trajectory.flip_cells``).

    ``controls`` maps the label of a CONTROL path (a mean over several cells,
    projected into the plane by the caller) to its ``color`` / ``linestyle``.
    They are drawn first, so the adoption paths sit on top of them, and listed
    after the cells in the legend: they are the baseline, not the finding.

    ``names`` renames a cell in the legend (``trajectory.legend_names``); a
    cell not in it keeps its short label. ``y_min`` is the bottom of the y
    axis: None fits it to the lowest point drawn (y = 0 always kept in view,
    and never past the unit circle), a number pins it — ``-1.08`` restores the
    whole circle.

    ``scale`` is ``plot.vector_scale``. ``unit`` is the cosine view, inside
    the dashed unit circle; ``raw`` draws every path at the vectors' own
    lengths in activation units, so a path that merely turns and one that also
    grows no longer look alike — the box is then fitted to the points (with
    the origin kept) and ``y_min``, if given, is read in those units.

    ``log`` (``raw`` only) is the two-sided log view: one symlog scale on both
    axes, cut off just below the innermost point of ANY path, so the whole
    stack fits without the shallow layers piling onto the origin. Its cutoff
    is global rather than per layer — a trajectory is read across layers, so
    the layers have to share a scale.

    ``probe_path`` (``color`` / ``linestyle`` / ``label``) draws ONE further
    path, the probe of another run projected into the same plane at each layer
    (``probe_trajectory`` in the YAML); its points come off each layer's
    ``probe_path`` row. It is off unless the caller passes it.
    """
    series = trajectory_series(projs, layers, labels, flip=flip, scale=scale)
    if not series:
        raise SystemExit("trajectory: none of the named cells has a direction "
                         "at any of the requested layers.")
    absent = [l for l in labels if l not in series]
    if absent:
        # A named cell whose slot is in the blob but was never fitted (e.g. the
        # belief-claim adoption cells of a run that predates them) would
        # otherwise just be missing from the figure.
        print(f"{LOG} trajectory: no direction at any requested layer for "
              f"{', '.join(absent)} — drawing the other {len(series)} path(s).")
    # The other run's probe path, read early: it sets the marker sizes and the
    # fitted y axis alongside the cells, so a fitted axis cannot crop it off.
    probe_pts: list[tuple[int, float, float]] = []
    if probe_path:
        probe_pts = [(l, *plane_xy(projs[l]["probe_path"], scale))
                     for l in layers if l in projs and projs[l].get("probe_path")]
        if not probe_pts:
            print(f"{LOG} probe_trajectory: no direction at any requested layer "
                  f"— drawing no probe path.")
    # The run's OWN pooled probe, read here rather than where it is drawn: a
    # fitted box has to see it too, or it can fall outside the axes.
    own_probe_pts: list[tuple[int, float, float]] = []
    if with_probe:
        own_probe_pts = [(l, *plane_xy(projs[l]["probe"], scale))
                         for l in layers if l in projs and projs[l]["probe"]]
    used = sorted({l for pts in series.values() for l, _, _ in pts}
                  | {l for l, _, _ in probe_pts}
                  | {l for l, _, _ in own_probe_pts})
    if layer_labels:
        size_of = {l: TRAJECTORY_MARKER_SIZE for l in used}
        alpha_of = {l: 0.9 for l in used}
    else:
        size_of = {l: 30.0 + 190.0 * (i / max(1, len(used) - 1))
                   for i, l in enumerate(used)}
        alpha_of = {l: 0.45 + 0.55 * (i / max(1, len(used) - 1))
                    for i, l in enumerate(used)}
    annotate = set() if annotate is None else annotate
    controls = controls or {}
    names = names or {}
    path_handles: list[Line2D] = []
    control_handles: list[Line2D] = []

    # The plane is drawn at aspect 1, so a cropped range makes a short, wide
    # axes box: size the FIGURE to it, or constrained layout keeps the square
    # canvas and pads the difference with empty space.
    drawn = [(x, y) for pts in series.values() for _, x, y in pts]
    # The two probe paths are drawn but set no log cutoff, for the same reason
    # the probe star does not (see log_plane_limits).
    probes_drawn = [(x, y) for pts in (probe_pts, own_probe_pts)
                    for _, x, y in pts]
    linthresh = None
    if scale == "unit":
        x_lo, x_hi, y_hi = -1.08, 1.08, 1.08
        y_lo = trajectory_y_min(series, y_min,
                                extra=tuple(y for _, _, y in probe_pts))
    elif log:
        x_lo, x_hi, y_lo, y_hi, linthresh = log_plane_limits(
            drawn, extra=probes_drawn)
        if y_min is not None:
            y_lo = float(y_min)
    else:
        x_lo, x_hi, y_lo, y_hi = plane_limits(drawn + probes_drawn)
        if y_min is not None:
            y_lo = float(y_min)
    # The figure is laid out in the units the AXIS draws (decades under log),
    # not in data units, and so are the arrowheads below.
    to_u, to_v = scale_maps(linthresh)
    (ux_lo, uy_lo), (ux_hi, uy_hi) = to_u(x_lo, y_lo), to_u(x_hi, y_hi)
    span_x, span_y = ux_hi - ux_lo, uy_hi - uy_lo
    wrapped_title = _wrap(display_text(title), 110) if title else None
    title_h = (0.20 * (wrapped_title.count("\n") + 1) + 0.25
               if wrapped_title else 0.0)
    fig_h = min(9.0, max(4.0, title_h + 0.9 + 8.6 * span_y / span_x))
    fig, ax = plt.subplots(figsize=(9.5, fig_h), layout="constrained")
    if linthresh is not None:
        apply_symlog(ax, linthresh)
        print(f"{LOG}   trajectory: log cutoff "
              f"|x| < {linthresh[0]:.3g}, |y| < {linthresh[1]:.3g} "
              f"({span_x:.1f} x {span_y:.1f} decades drawn)")
    if scale == "unit":
        theta = np.linspace(0, 2 * np.pi, 361)
        ax.plot(np.cos(theta), np.sin(theta), color="0.6", lw=0.8, ls="--",
                zorder=1)
    ax.axhline(0, color="0.75", lw=0.7, zorder=1)
    ax.axvline(0, color="0.75", lw=0.7, zorder=1)
    # The arrowheads have to be a fraction of the box rather than a constant:
    # 2.16 is the width of the unit view, where this is the 0.02 it has always
    # been.
    arrow_len = 0.02 * max(span_x, span_y) / 2.16
    colors = colors or {}
    line_override = linestyle

    def _path(pts, *, color, marker_of, label=None, linestyle="-",
              legend_label=None, handles=None):
        xs = [x for _, x, _ in pts]
        ys = [y for _, _, y in pts]
        if line_override is not None:
            linestyle = line_override
        ax.plot(xs, ys, color=color, lw=1.2, alpha=0.7, ls=linestyle, zorder=2)
        # An arrowhead at the midpoint of every segment, pointing the way the
        # forward pass goes (shallow -> deep); at the endpoints it would sit
        # under a marker. Placed in the units the axis draws — matplotlib joins
        # the TRANSFORMED vertices, so under log the data-space midpoint is not
        # the one the eye sees and a data-space offset is not a fixed length.
        segments = zip(zip(xs, ys), zip(xs[1:], ys[1:])) if arrows else ()
        for (x0, y0), (x1, y1) in segments:
            (u0, v0), (u1, v1) = to_u(x0, y0), to_u(x1, y1)
            dx, dy = u1 - u0, v1 - v0
            norm = float(np.hypot(dx, dy))
            if norm < 1e-6:
                continue
            mu, mv = (u0 + u1) / 2, (v0 + v1) / 2
            ax.annotate("", xy=to_v(mu, mv),
                        xytext=to_v(mu - arrow_len * dx / norm,
                                    mv - arrow_len * dy / norm),
                        arrowprops={"arrowstyle": "-|>", "color": color,
                                    "alpha": 0.85, "lw": 0, "mutation_scale": 12},
                        zorder=2)
        for layer, x, y in pts:
            style = marker_of(layer)
            ax.scatter([x], [y], s=size_of[layer], alpha=alpha_of[layer],
                       zorder=3, **style)
            if layer_labels:
                # The layer index beside every marker, in the path's own colour
                # so a label still belongs to its path where two paths cross.
                ax.annotate(f"{layer}", (x, y), xytext=(6, 4),
                            textcoords="offset points", fontsize=6,
                            color=color, zorder=4)
        if layer_tags and not layer_labels:
            ax.annotate(f"L{pts[0][0]}", (xs[0], ys[0]), xytext=(-4, -9),
                        textcoords="offset points", fontsize=5.5, color="0.35",
                        ha="right", zorder=4)
        if label:
            ax.annotate(label, (xs[-1], ys[-1]), xytext=(5, 4),
                        textcoords="offset points", fontsize=7, zorder=4)
        if legend_label:
            # The path's own marker, as drawn. The line goes in too only
            # while paths differ by line style: under one `linestyle` for
            # every path it tells nothing apart.
            st = marker_of(pts[-1][0])
            face = st.get("facecolors", st.get("color", color))
            (path_handles if handles is None else handles).append(
                Line2D([], [], color=color, lw=2,
                       ls="" if line_override is not None else linestyle,
                       marker=st.get("marker", "o"), ms=8,
                       markerfacecolor=face,
                       markeredgecolor=st.get("edgecolors", st.get("color", color)),
                       markeredgewidth=st.get("linewidths", 1.0),
                       label=legend_label))

    for label, pts in series.items():
        spec = controls.get(label)
        if spec is not None:
            # A control is not a cell: it has no kind, persona or seat to
            # decode, so its style comes from the config, whole.
            color, linestyle = spec["color"], spec["linestyle"]
            style = {"marker": "o", "facecolors": color, "edgecolors": color,
                     "linewidths": 1.4}
            _path(pts, color=color, marker_of=lambda _l, st=style: st,
                  linestyle=linestyle,
                  label=display_text(label) if label in annotate else None,
                  legend_label=CELL_LEGEND.format(name=display_text(label)),
                  handles=control_handles)
            continue
        f = catsvd._fields(label)
        seat = f[-1] if len(f) >= 4 and f[-1] in SEAT_TAGS else None
        tag = f[3] if len(f) >= 4 and f[3] in ADOPTION_COLORS else None
        source = f[2] if len(f) > 2 else None
        # Seat colour where the cell has a seat; a seat-POOLED adoption cell
        # takes its answer's colour instead of the no-seat grey, lightened and
        # dashed for the belief-claim twin of that answer.
        color = (SEAT_COLORS[seat] if seat
                 else ADOPTION_COLORS.get(tag, NO_SEAT_COLOR))
        linestyle = "-"
        if not seat and tag:
            color = lighten(color, CLAIM_SOURCE_LIGHTEN.get(source, 0.0))
            linestyle = CLAIM_SOURCE_LINESTYLES.get(source, "-")
        color = colors.get(label, color)
        base = _marker_style(label)
        style = {k: base[k] for k in ("marker", "facecolors", "edgecolors",
                                      "linewidths")}
        # An explicit trajectory.colors entry colours the markers too (a
        # per-seat figure has one seat, so the seat colour tells nothing).
        if not seat or label in colors:
            style["edgecolors"] = color
            if style["facecolors"] != "none":
                style["facecolors"] = color
        name = display_text(names.get(label) or short_label(label))
        _path(pts, color=color, marker_of=lambda _l, st=style: st,
              linestyle=linestyle,
              label=name if label in annotate else None,
              legend_label=CELL_LEGEND.format(name=name)
              + (" (sign flipped)" if label in flip else ""))

    probe_path_handles: list[Line2D] = []
    if probe_pts:
        color = probe_path["color"]
        style = {"marker": "o", "facecolors": "none", "edgecolors": color,
                 "linewidths": 1.4}
        _path(probe_pts, color=color, marker_of=lambda _l, st=style: st,
              linestyle=probe_path["linestyle"],
              label=probe_path["label"] if annotate else None,
              legend_label=probe_path["label"], handles=probe_path_handles)

    probe_label = None
    if with_probe:
        pts = own_probe_pts
        if pts:
            probe_label = projs[pts[0][0]]["probe"]["label"]
            _path(pts, color=PROBE_COLOR,
                  marker_of=lambda _l: {"marker": "*", "color": PROBE_COLOR},
                  label=probe_label if annotate else None,
                  legend_label=probe_label)

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    if linthresh is not None:
        apply_symlog_ticks(ax, (x_lo, x_hi, y_lo, y_hi), linthresh)
    ax.set_aspect(plane_aspect(linthresh))
    ax.set_xlabel(display_text(x_label), fontsize=8.5)
    ax.set_ylabel(display_text(y_label), fontsize=8.5)
    # One entry per PATH, and nothing else: the marker conventions of the
    # fixed-layer plane (kind, persona, seat) are redundant once every path is
    # named, and the depth entries are only needed when depth is carried
    # by marker size rather than by a layer index beside each marker.
    handles = path_handles + control_handles + probe_path_handles
    if not layer_labels:
        handles += [Line2D([], [], marker="o", ls="", color="0.3", ms=4,
                           alpha=0.5, label="earliest layer shown"),
                    Line2D([], [], marker="o", ls="", color="0.3", ms=11,
                           label="deepest layer shown")]
        if arrows:
            handles.append(Line2D([], [], color="0.3", lw=1.2, marker=">",
                                  ms=6, label="direction of the forward pass"))
    ax.legend(handles=handles, fontsize=7.5, loc="lower left")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if wrapped_title:
        fig.suptitle(wrapped_title, fontsize=9)
        fig.savefig(out_path, dpi=dpi)
    else:
        # No title: crop to the drawn content, so nothing but a hairline
        # margin sits above the axes (the equal aspect would otherwise leave
        # a band of empty figure on two sides).
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    if show:
        plt.show()
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Components in activation units


def component_series(projs: dict[int, dict], layers: list[int], labels: list[str]
                     ) -> dict[str, list[tuple[int, float, float]]]:
    """``{cell: [(layer, <θ,x̂>, <θ,ŷ>), ...]}`` — the projections at their length.

    ``cos_y`` is against ``ŷ⊥`` under orthogonalisation and the raw unit y
    otherwise, exactly as the plane draws it; the component is that cosine
    times ``|θ_c|``.
    """
    out: dict[str, list[tuple[int, float, float]]] = {}
    for label in labels:
        pts = []
        for layer in layers:
            proj = projs.get(layer)
            if proj is None:
                continue
            row = next((r for r in proj["rows"] if r["label"] == label), None)
            if row is not None:
                pts.append((layer, *plane_xy(row, "raw")))
        if pts:
            out[label] = pts
    return out


def _component_style(label: str, index: int) -> dict:
    f = catsvd._fields(label)
    tag = f[3] if len(f) >= 4 and f[3] in ADOPTION_COLORS else None
    seat = f[-1] if len(f) >= 4 and f[-1] in SEAT_TAGS else None
    color = ADOPTION_COLORS.get(tag) or matplotlib.colormaps["tab10"](index % 10)
    return {"color": color, "ls": SEAT_LINESTYLES.get(seat, "-")}


def plot_components(projs: dict[int, dict], layers: list[int], labels: list[str],
                    out_path: Path, *, x_label: str, y_label: str, title: str | None,
                    dpi: int, show: bool, scale: str = "symlog",
                    linthresh: float = 1.0, z_label: str | None = None,
                    reference: list[str] | None = None,
                    reference_label: str = "control cells",
                    controls: dict[str, dict] | None = None,
                    names: dict[str, str] | None = None,
                    colors: dict[str, str] | None = None) -> Path:
    """The x and y components of the named cells against layer, in activation units.

    Two stacked panels sharing the layer axis: ``<θ_c, x̂>`` above, ``<θ_c, ŷ⊥>``
    below — and a third, ``<θ_c, ẑ⊥>``, when the rows carry ``cos_z``. ``scale='symlog'`` (the default) keeps the sign — the endorse cells'
    x component is negative — while letting a hundredfold growth read off;
    ``'linear'`` is the plain view. ``controls`` maps the label of a control
    path to its style plus ``members`` (``{cell label: coefficient}``); here a
    control is drawn at RAW scale as the signed mean of its members'
    components — the trajectory's unit-vector mean is a direction, and would
    sit at the origin of a magnitude plot. ``names`` renames cells in the
    legend, exactly as the trajectory figure takes it, so the two read alike.
    """
    controls = controls or {}
    names = names or {}
    series = component_series(projs, layers,
                              [l for l in labels if l not in controls])
    # Controls at raw scale: for each layer, the signed mean over the control's
    # member cells of <θ_member, axis>, i.e. the component of the mean raw θ.
    for label, spec in controls.items():
        members = spec.get("members") or {}
        pts = []
        for layer in layers:
            proj = projs.get(layer)
            if proj is None:
                continue
            rows = {r["label"]: r for r in proj["rows"]}
            have = {m: c for m, c in members.items() if m in rows}
            if not have:
                continue
            w = sum(abs(c) for c in have.values())
            pts.append((layer,
                        sum(c * rows[m]["norm"] * rows[m]["cos_x"] for m, c in have.items()) / w,
                        sum(c * rows[m]["norm"] * rows[m]["cos_y"] for m, c in have.items()) / w))
        if pts:
            series[label] = pts
    series = {l: series[l] for l in labels if l in series}   # keep the given order
    if not series:
        raise SystemExit("components: none of the named cells has a direction "
                         "at any of the requested layers.")
    has_z = all("cos_z" in r for l in layers if l in projs for r in projs[l]["rows"])
    n_panels = 3 if has_z else 2
    keys = ["cos_x", "cos_y"] + (["cos_z"] if has_z else [])
    fig, axes = plt.subplots(n_panels, 1, figsize=(7.8, 4.0 * n_panels),
                             sharex=True, layout="constrained")
    ax_x, ax_y = axes[0], axes[1]
    ax_z = axes[2] if has_z else None
    for i, (label, pts) in enumerate(series.items()):
        spec = controls.get(label)
        if spec is not None:
            style = {"color": spec["color"], "ls": spec["linestyle"]}
            name = CELL_LEGEND.format(name=display_text(label))
        else:
            style = _component_style(label, i)
            if colors and label in colors:
                style["color"] = colors[label]
            name = CELL_LEGEND.format(
                name=display_text(names.get(label) or short_label(label)))
        ls = [l for l, _, _ in pts]
        ax_x.plot(ls, [x for _, x, _ in pts], marker="o", ms=4, label=name,
                  **style)
        ax_y.plot(ls, [y for _, _, y in pts], marker="o", ms=4, label=name,
                  **style)
        if ax_z is not None:
            zs = []
            for l in ls:
                rows = {r["label"]: r for r in projs[l]["rows"]}
                if spec is not None and spec.get("members"):
                    have = {m: c for m, c in spec["members"].items() if m in rows}
                    w = sum(abs(c) for c in have.values())
                    zs.append(sum(c * rows[m]["norm"] * rows[m]["cos_z"]
                                  for m, c in have.items()) / w)
                else:
                    zs.append(rows[label]["norm"] * rows[label]["cos_z"])
            ax_z.plot(ls, zs, marker="o", ms=4, label=name, **style)
    def _comp(a: str, name: str) -> str:
        s = AXIS_SYMBOLS[a]
        return (rf"${THETA_SYMBOL}_\ell \cdot \hat{{{s}}}_\ell$"
                + f": {display_text(name)}")
    panels = [(ax_x, _comp("x", x_label)), (ax_y, _comp("y", y_label))]
    if ax_z is not None:
        panels.append((ax_z, _comp("z", z_label or AXIS_SYMBOLS["z"])))
    if reference:
        # The control set: its mean component per layer (a dashed black line)
        # and the min–max band across its member cells.
        ref_layers = [l for l in layers if l in projs]
        for (ax, _), key in zip(panels, keys):
            per_layer = []
            for l in ref_layers:
                vals = [r["norm"] * r[key] for r in projs[l]["rows"]
                        if r["label"] in reference and key in r]
                per_layer.append(np.array(vals))
            ok = [l for l, v in zip(ref_layers, per_layer) if v.size]
            per_layer = [v for v in per_layer if v.size]
            if not ok:
                continue
            ax.fill_between(ok, [v.min() for v in per_layer],
                            [v.max() for v in per_layer], color="0.3",
                            alpha=0.12, lw=0)
            ax.plot(ok, [v.mean() for v in per_layer], color="black", ls="--",
                    marker="s", ms=3.5,
                    label=f"{reference_label} (mean; band = range over "
                          f"{len(reference)} cells)")
    for ax, what in panels:
        if scale == "symlog":
            ax.set_yscale("symlog", linthresh=linthresh)
            # The persona-conflict panel shows only the positive range; the
            # other panels keep their negative side.
            if ax is ax_y:
                ax.set_ylim(bottom=0)
        ax.axhline(0, color="0.4", lw=0.7)
        ax.set_ylabel(what, fontsize=8)
#        ax.set_ylabel(what + "\n(activation units"
#                      + (", symlog)" if scale == "symlog" else ")"), fontsize=8)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7, loc="best")
    ticks = sorted({l for pts in series.values() for l, _, _ in pts})
    for ax in axes:
        # The panels share x, so matplotlib would draw the tick labels only on
        # the lowest; repeat them on each, but name the axis once, at the bottom.
        ax.set_xticks(ticks)
        ax.tick_params(axis="x", labelbottom=True)
    axes[-1].set_xlabel(r"layer $\ell$")
    fig.get_layout_engine().set(h_pad=0.02, hspace=0)
    if title:
        fig.suptitle(_wrap(display_text(title), 95), fontsize=9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    if show:
        plt.show()
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# By layer


def _ribbon(ax, layers: list[int], series: list[np.ndarray], *, color: str,
            label: str, ls: str = "-") -> None:
    """Median line with a min–max band, one value set per layer."""
    med = np.array([np.median(v) if v.size else np.nan for v in series])
    lo = np.array([v.min() if v.size else np.nan for v in series])
    hi = np.array([v.max() if v.size else np.nan for v in series])
    ax.plot(layers, med, marker="o", ms=3.5, color=color, ls=ls, label=label)
    if ls == "-":
        ax.fill_between(layers, lo, hi, color=color, alpha=0.15, lw=0)


def plot_by_layer(projs: dict[int, dict], out_path: Path, *, x_label: str,
                  y_label: str, title: str, dpi: int, show: bool) -> Path:
    layers = sorted(projs)
    has_svd = all(all("svd_in_plane" in r for r in plotted_rows(projs[l]))
                  for l in layers)

    def group_series(key: str, group: str) -> list[np.ndarray]:
        return [np.array([r[key] for r in plotted_rows(projs[l])
                          if r["group"] == group])
                for l in layers]

    probe_series = {
        key: np.array([projs[l]["probe"][key] if projs[l]["probe"] else np.nan
                       for l in layers])
        for key in ("cos_x", "cos_y", "in_plane")}
    probe_label = next((projs[l]["probe"]["label"] for l in layers
                        if projs[l]["probe"]), None)

    fig, axes = plt.subplots(4, 1, figsize=(7.8, 13.0), sharex=True,
                             layout="constrained")
    ax_x, ax_y, ax_p, ax_t = axes
    for group in GROUPS:
        c = GROUP_COLORS[group]
        name = display_text(group)
        _ribbon(ax_x, layers, group_series("cos_x", group), color=c, label=name)
        _ribbon(ax_y, layers, group_series("cos_y", group), color=c, label=name)
        _ribbon(ax_p, layers, group_series("in_plane", group), color=c,
                label=f"{name}: named plane")
        if has_svd:
            _ribbon(ax_p, layers, group_series("svd_in_plane", group), color=c,
                    ls=":", label=f"{name}: SVD top-2 plane (bound)")
    if probe_label:
        ax_x.plot(layers, probe_series["cos_x"], color=PROBE_COLOR, ls="--",
                  marker="*", ms=7, label=probe_label)
        ax_y.plot(layers, probe_series["cos_y"], color=PROBE_COLOR, ls="--",
                  marker="*", ms=7, label=probe_label)
        ax_p.plot(layers, probe_series["in_plane"], color=PROBE_COLOR, ls="--",
                  marker="*", ms=7, label=probe_label)

    u, v, w = (AXIS_SYMBOLS[a] for a in ("x", "y", "z"))
    ax_x.set_ylabel(rf"$\cos({THETA_SYMBOL}_\ell, \hat{{{u}}}_\ell)$", fontsize=9)
    ax_y.set_ylabel(rf"$\cos({THETA_SYMBOL}_\ell, \hat{{{v}}}_\ell)$", fontsize=9)
    ax_p.set_ylabel("fraction of |θ|² in the plane", fontsize=8)
    for ax in (ax_x, ax_y):
        ax.set_ylim(-1.05, 1.05)
        ax.axhline(0, color="0.4", lw=0.7)
    ax_p.set_ylim(0, 1.02)
    ax_t.plot(layers, [projs[l]["cos_xy"] for l in layers], marker="o",
              color="0.2", label=rf"$\cos({u}_\ell, {v}_\ell)$, raw axes")
    if all(projs[l].get("cos_xz") is not None for l in layers):
        ax_t.plot(layers, [projs[l]["cos_xz"] for l in layers], marker="s",
                  color="0.5", ls="--", label=rf"$\cos({u}_\ell, {w}_\ell)$, raw axes")
        ax_t.plot(layers, [projs[l]["cos_yz"] for l in layers], marker="^",
                  color="0.5", ls=":", label=rf"$\cos({v}_\ell, {w}_\ell)$, raw axes")
    ax_t.axhline(0, color="0.4", lw=0.7)
    ax_t.set_ylim(-1.05, 1.05)
    ax_t.set_ylabel("tilt between the raw axes", fontsize=8)
    ax_t.set_xlabel("layer")
    ax_t.set_xticks(layers)
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6.5, loc="best")
    fig.suptitle(_wrap(display_text(title), 95), fontsize=9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    if show:
        plt.show()
    plt.close(fig)
    return out_path


def _wrap(title: str, width: int) -> str:
    """Wrap each line of a multi-line title to ``width`` characters."""
    import textwrap
    return "\n".join("\n".join(textwrap.wrap(line, width)) or line
                     for line in title.split("\n"))


# ---------------------------------------------------------------------------
# Config


def read_axis(cfg: dict, key: str, *, default_root: Path,
              default_timestamp: str) -> dict:
    node = _get(cfg, f"axes.{key}")
    if not isinstance(node, dict):
        sys.exit(f"config: axes.{key} must be a mapping with `method` and, for "
                 f"category_mm, `category_terms` — {TERMS_SYNTAX_HELP}")
    method = str(node.get("method") or "category_mm")
    if method not in AXIS_METHODS:
        sys.exit(f"config: axes.{key}.method must be one of {AXIS_METHODS}; "
                 f"got {method!r}.")
    terms = node.get("category_terms")
    if method == "category_mm" and terms is None:
        sys.exit(f"config: axes.{key}.method is 'category_mm', so "
                 f"axes.{key}.category_terms names the combination — "
                 f"{TERMS_SYNTAX_HELP}")
    scale = str(node.get("category_scale") or "unit")
    if scale not in ("unit", "raw"):
        sys.exit(f"config: axes.{key}.category_scale must be 'unit' or 'raw'; "
                 f"got {scale!r}.")
    root = Path(node["root"]) if node.get("root") else default_root
    if not root.is_dir():
        sys.exit(f"config: axes.{key}.root {root} is not a directory.")
    return {
        "key": key, "method": method, "terms": terms, "scale": scale,
        "root": root,
        "timestamp": str(node.get("timestamp") or default_timestamp),
        "label": node.get("label"),
        "label_scheme": node.get("label_scheme"),
    }


def read_vector_scale(cfg: dict) -> str:
    """``plot.vector_scale``: ``unit`` (cosines, the default) or ``raw``."""
    scale = str(_get(cfg, "plot.vector_scale", "unit"))
    if scale not in PLANE_SCALES:
        sys.exit(f"config: plot.vector_scale must be one of {PLANE_SCALES} "
                 f"('unit' = the projected UNIT vectors, i.e. cosines; 'raw' = "
                 f"the projected vectors at their own magnitudes); "
                 f"got {scale!r}.")
    return scale


def read_magnitude_scale(cfg: dict) -> str:
    """``plot.magnitude_scale``: ``log`` (the default) or ``linear``.

    Only bites under ``vector_scale: raw`` — there is nothing to take the log
    of in the cosine view.
    """
    scale = str(_get(cfg, "plot.magnitude_scale", "log"))
    if scale not in MAGNITUDE_SCALES:
        sys.exit(f"config: plot.magnitude_scale must be one of "
                 f"{MAGNITUDE_SCALES}; got {scale!r}.")
    return scale


def read_config(cfg: dict) -> dict:
    root = Path(_get(cfg, "directions.root", required=True))
    timestamp = str(_get(cfg, "directions.timestamp", required=True))
    if not root.is_dir():
        sys.exit(f"config: directions.root {root} is not a directory.")
    layers = _get(cfg, "directions.layers")
    layer_range = _get(cfg, "directions.layer_range")
    if layers is not None and layer_range is not None:
        sys.exit("config: give directions.layers or directions.layer_range, not both.")
    if layer_range is not None:
        lo, hi = (int(v) for v in layer_range)
        layers = list(range(lo, hi + 1))
    elif layers is not None:
        layers = [int(v) for v in layers]
    out = {
        "root": root,
        "timestamp": timestamp,
        "layers": layers,
        "cells": str(_get(cfg, "directions.cells", catsvd.FINEGRAINED)),
        "label_scheme": _get(cfg, "directions.label_scheme"),
        "x": read_axis(cfg, "x", default_root=root, default_timestamp=timestamp),
        "y": read_axis(cfg, "y", default_root=root, default_timestamp=timestamp),
        # Optional third axis (see the module doc); absent = two axes.
        "z": (read_axis(cfg, "z", default_root=root, default_timestamp=timestamp)
              if _get(cfg, "axes.z") is not None else None),
        "orthogonalize": bool(_get(cfg, "axes.orthogonalize_y", True)),
        "z_orthogonal_to_y": bool(_get(cfg, "axes.z_orthogonal_to_y", True)),
        "svd_tag": _get(cfg, "svd.tag"),
        "out_dir": _get(cfg, "plot.out_dir"),
        "out_tag": _get(cfg, "plot.out_tag"),
        "annotate": str(_get(cfg, "plot.annotate", DEFAULT_ANNOTATE)),
        "vector_scale": read_vector_scale(cfg),
        "magnitude_scale": read_magnitude_scale(cfg),
        "probe": bool(_get(cfg, "plot.probe", True)),
        "grid": bool(_get(cfg, "plot.grid", True)),
        "axis_drift": bool(_get(cfg, "plot.axis_drift", True)),
        "axis_drift_title": bool(_get(cfg, "plot.axis_drift_title", True)),
        "per_layer": bool(_get(cfg, "plot.per_layer", True)),
        "dpi": int(_get(cfg, "plot.dpi", 150)),
        "trajectory": read_trajectory(cfg),
        "components": read_components(cfg),
        # Off unless a timestamp names the probe run (--probe_timestamp).
        "probe_trajectory": read_probe_trajectory(cfg, default_root=root),
    }
    comp, traj = out["components"], out["trajectory"]
    if comp is not None:
        if comp["controls"] is None:
            comp["controls"] = list(traj["controls"]) if traj else []
        if comp["legend_names"] is None:
            comp["legend_names"] = dict(traj["legend_names"]) if traj else {}
        if comp["colors"] is None:
            comp["colors"] = dict(traj["colors"]) if traj else {}
    return out


DEFAULT_COMPONENT_CELLS = "aligned/conflict/truth/*/asst"


def read_components(cfg: dict) -> dict | None:
    """The ``components:`` block, or None when absent / disabled.

    ``cells`` (a spec; default :data:`DEFAULT_COMPONENT_CELLS`, the assistant
    seat's endorse / disavow / inconsistent truth-claim cells), ``layers`` /
    ``layer_range`` (default every layer), ``scale`` symlog | linear, and
    ``reference`` — a spec, or ``{cells: <spec>, label: <text>}`` — naming
    the control cells drawn as a mean line and range band on every panel.
    ``controls`` and ``legend_names`` take the trajectory block's forms
    (:func:`read_controls`, :func:`read_legend_names`); when either is absent
    the trajectory's is used, so the two figures — angles and magnitudes of
    the same paths — carry the same baselines and the same names. Give an
    empty list / mapping to have none here. ``title: true`` adds the figure's
    title; by default nothing is drawn above the top panel.
    """
    node = _get(cfg, "components")
    if node is None:
        return None
    if not isinstance(node, dict):
        sys.exit("config: components must be a mapping (cells, layers / "
                 "layer_range, scale) or absent.")
    if node.get("enabled") is False:
        return None
    layers = node.get("layers")
    layer_range = node.get("layer_range")
    if layers is not None and layer_range is not None:
        sys.exit("config: give components.layers or components.layer_range, not both.")
    if layer_range is not None:
        lo, hi = (int(v) for v in layer_range)
        layers = list(range(lo, hi + 1))
    elif layers is not None:
        layers = [int(v) for v in layers]
    scale = str(node.get("scale") or "symlog")
    if scale not in ("symlog", "linear"):
        sys.exit(f"config: components.scale must be symlog or linear; got {scale!r}.")
    reference = node.get("reference")
    if reference is not None and not isinstance(reference, dict):
        reference = {"cells": str(reference)}
    if reference is not None and not reference.get("cells"):
        sys.exit("config: components.reference needs `cells` (a spec).")
    return {"layers": layers, "cells": str(node.get("cells") or DEFAULT_COMPONENT_CELLS),
            "scale": scale, "title": bool(node.get("title", False)),
            "reference": ({"cells": str(reference["cells"]),
                           "label": str(reference.get("label") or "control cells")}
                          if reference else None),
            # None = not given: read_config fills these in from the trajectory
            # block, so the two figures show the same baselines and names.
            "controls": (read_controls(node["controls"], what="components.controls")
                         if "controls" in node else None),
            "legend_names": (read_legend_names(node["legend_names"],
                                               what="components.legend_names")
                             if "legend_names" in node else None),
            "colors": (read_colors(node["colors"], what="components.colors")
                       if "colors" in node else None)}


def read_probe_trajectory(cfg: dict, *, default_root: Path) -> dict | None:
    """The ``probe_trajectory:`` block — None (the default) unless a run is named.

    The option is the TIMESTAMP: with none given there is no extra path, which
    is why an empty or absent block is not an error::

        probe_trajectory:
          timestamp: "20260914_123456"   # --probe_timestamp on the launcher
          # root: output/<model_dir>     # default: directions.root
          # method: lr                   # lr (default) | mm
          # label: "lr probe (held-out run)"  # default: "LR probe"
          # color: "#7b2cbf"             # default: purple, dotted, hollow
          # linestyle: ":"

    ``root`` may be a different model dir from the plotted run's, so the probe
    of one run can be placed against the cells of another; only the layer dirs
    under it (``L<layer>_<timestamp>``) and the d_model have to line up.

    ``enabled: false`` keeps a named probe run in the config without drawing
    it — the form the example YAMLs use, since the option is off by default.
    ``--probe_timestamp`` on the command line overrides that.
    """
    node = _get(cfg, "probe_trajectory")
    if node is None:
        return None
    if not isinstance(node, dict):
        sys.exit("config: probe_trajectory must be a mapping (timestamp, and "
                 "optionally root / method / label / color / linestyle).")
    if node.get("enabled") is False:
        return None
    timestamp = str(node.get("timestamp") or "").strip()
    if not timestamp:
        return None
    method = str(node.get("method") or "lr")
    if method not in PROBE_METHODS:
        sys.exit(f"config: probe_trajectory.method must be one of "
                 f"{PROBE_METHODS}; got {method!r}.")
    root = Path(node["root"]) if node.get("root") else default_root
    if not root.is_dir():
        sys.exit(f"config: probe_trajectory.root {root} is not a directory.")
    return {"root": root, "timestamp": timestamp, "method": method,
            "label": str(node.get("label") or f"{method.upper()} probe"),
            "color": str(node.get("color") or PROBE_PATH_STYLE["color"]),
            "linestyle": node.get("linestyle") or PROBE_PATH_STYLE["linestyle"]}


def read_trajectory(cfg: dict) -> dict | None:
    """The ``trajectory:`` block, or None when disabled.

    ``layers`` (a list, or ``layer_range: [lo, hi]``) is a subset of the layers
    the run has; omitted, every layer with a direction. ``cells`` is a spec
    naming which cells' paths to draw (omitted: every plotted cell) and
    ``annotate`` which of them get named IN THE PLANE at their last layer
    (omitted: none — every path is named in the legend). ``probe`` (default
    true) draws the pooled probe's path too; ``layer_labels`` (default true)
    draws every marker the same size with its layer index beside it, and with
    it false the markers grow with depth and the legend regains the
    entries that decode that; ``layer_tags`` (default false, ignored under
    ``layer_labels``) writes only the first layer's index on each path.
    ``flip_cells`` is a spec of cells to NEGATE before drawing, for a cell
    whose label basis points the other way round from its neighbours'.
    ``controls`` is a list of extra paths that are each a MEAN over several
    cells rather than one cell — see :func:`read_controls`. ``legend_names``
    is a ``{spec: name}`` mapping renaming cells in the legend (a spec, so a
    wildcard renames a family; every cell it matches takes that name).
    ``y_min`` pins the bottom of the y axis; omitted (or ``auto``) it is fitted
    to the lowest point drawn. ``colors`` is a ``{spec: colour}`` mapping
    (later entries win, like ``legend_names``) overriding a cell path's
    colour, and ``linestyle`` one line style for every path (omitted: each
    path's own).

    ``frame`` says which plane the layers are projected into. ``fixed``
    builds the two axes ONCE, at ``frame_layer`` (default: the deepest
    trajectory layer), and projects every layer's cells onto that one pair —
    the residual stream is one ℝ^d, so the figure is then literally one plane.
    ``moving`` reads each layer against its own axes (the per-layer frame of
    every other view), and ``both`` (the default) writes the two figures,
    which separates the cells moving from the frame turning. ``arrows``
    (default false) puts a forward-pass arrowhead on every segment.
    ``title: true`` adds the figure's title; by default nothing is drawn above
    the plane, and the PNG is cropped to the axes.
    """
    node = _get(cfg, "trajectory")
    if node is None:
        return None
    if not isinstance(node, dict):
        sys.exit("config: trajectory must be a mapping (layers / layer_range, "
                 "cells, annotate, probe) or absent.")
    if node.get("enabled") is False:
        return None
    layers = node.get("layers")
    layer_range = node.get("layer_range")
    if layers is not None and layer_range is not None:
        sys.exit("config: give trajectory.layers or trajectory.layer_range, not both.")
    if layer_range is not None:
        lo, hi = (int(v) for v in layer_range)
        layers = list(range(lo, hi + 1))
    elif layers is not None:
        layers = [int(v) for v in layers]
    frame = str(node.get("frame", "both"))
    if frame not in TRAJECTORY_FRAMES:
        sys.exit(f"config: trajectory.frame must be one of {TRAJECTORY_FRAMES} "
                 f"('fixed' = every layer projected onto ONE layer's axes, "
                 f"'moving' = each layer onto its own); got {frame!r}.")
    frame_layer = node.get("frame_layer")
    if frame_layer is not None and str(frame_layer) not in ("auto", "last"):
        try:
            frame_layer = int(frame_layer)
        except (TypeError, ValueError):
            sys.exit(f"config: trajectory.frame_layer must be a layer index "
                     f"(or omitted for the deepest trajectory layer); got "
                     f"{frame_layer!r}.")
    else:
        frame_layer = None
    return {
        "layers": layers,
        "frame": frame,
        "frame_layer": frame_layer,
        "cells": node.get("cells"),
        "annotate": node.get("annotate"),
        "probe": bool(node.get("probe", True)),
        "layer_tags": bool(node.get("layer_tags", False)),
        "layer_labels": bool(node.get("layer_labels", True)),
        "arrows": bool(node.get("arrows", False)),
        "flip_cells": node.get("flip_cells"),
        "controls": read_controls(node.get("controls")),
        "legend_names": read_legend_names(node.get("legend_names")),
        "colors": read_colors(node.get("colors")),
        "linestyle": read_linestyle(node.get("linestyle")),
        "y_min": read_y_min(node.get("y_min")),
        "title": bool(node.get("title", False)),
    }


def read_legend_names(node, what: str = "trajectory.legend_names") -> dict[str, str]:
    """``trajectory.legend_names``: ``{cell spec: name}`` for the legend."""
    if node is None:
        return {}
    if not isinstance(node, dict):
        sys.exit(f"config: {what} must be a mapping of "
                 "cell spec -> the name to show in the legend.")
    return {str(k): str(v) for k, v in node.items()}


def read_colors(node, what: str = "trajectory.colors") -> dict[str, str]:
    """``trajectory.colors``: ``{cell spec: matplotlib colour}`` for the paths."""
    if node is None:
        return {}
    if not isinstance(node, dict):
        sys.exit(f"config: {what} must be a mapping of cell spec -> colour.")
    from matplotlib.colors import is_color_like
    bad = {k: v for k, v in node.items() if not is_color_like(str(v))}
    if bad:
        sys.exit(f"config: {what}: not a colour: {bad}.")
    return {str(k): str(v) for k, v in node.items()}


TRAJECTORY_LINESTYLES = ("-", "--", ":", "-.", "solid", "dashed", "dotted",
                         "dashdot")


def read_linestyle(node, what: str = "trajectory.linestyle") -> str | None:
    """``trajectory.linestyle``: one matplotlib line style for every path."""
    if node is None:
        return None
    if str(node) not in TRAJECTORY_LINESTYLES:
        sys.exit(f"config: {what} must be one of {TRAJECTORY_LINESTYLES}; "
                 f"got {node!r}.")
    return str(node)


def read_y_min(node) -> float | None:
    """``trajectory.y_min``: a number, or None for 'fit to the lowest point'."""
    if node is None or (isinstance(node, str) and node.strip().lower() == "auto"):
        return None
    try:
        return float(node)
    except (TypeError, ValueError):
        sys.exit(f"config: trajectory.y_min must be a number or 'auto'; "
                 f"got {node!r}.")


def read_controls(node, what: str = "trajectory.controls") -> list[dict]:
    """``trajectory.controls``: extra paths, each a MEAN over several cells.

    A control is a baseline the adoption paths are read against — the skeptic
    persona on the same conflict statements, say, or the believer persona where
    nothing conflicts — and it is one path, not one per cell, because what it
    has to show is that a whole family of cells stays put::

        controls:
          - label: "skeptic·conflict (control)"
            cells: "opposed/conflict/truth,opposed/conflict/belief"
            # color: "0.25"          # default: greyscale, from CONTROL_STYLES
            # linestyle: ":"
            # scale: unit            # unit (default) | raw

    ``cells`` is a signed terms spec (the axes' ``category_terms`` syntax, bare
    terms being +1), so a control can subtract a cell as well as add one, and
    ``scale: unit`` averages the cells' UNIT vectors so the longest cannot own
    the mean. ``label`` names the path in the legend and IS its row label in
    the JSON, so it must not collide with a cell's.
    """
    if node is None:
        return []
    if not isinstance(node, list):
        sys.exit(f"config: {what} must be a list of mappings "
                 "(label, cells, and optionally color / linestyle / scale).")
    out = []
    for i, item in enumerate(node):
        where = f"{what}[{i}]"
        if not isinstance(item, dict):
            sys.exit(f"config: {where} must be a mapping with `label` and `cells`.")
        label = str(item.get("label") or "").strip()
        cells = item.get("cells", item.get("category_terms"))
        if not label or not cells:
            sys.exit(f"config: {where} needs both `label` and `cells` "
                     f"(a signed terms spec) — {TERMS_SYNTAX_HELP}")
        style = CONTROL_STYLES[len(out) % len(CONTROL_STYLES)]
        out.append({"label": label, "terms": cells,
                    "scale": str(item.get("scale") or "unit"),
                    "color": str(item.get("color") or style["color"]),
                    "linestyle": item.get("linestyle") or style["linestyle"]})
    labels = [c["label"] for c in out]
    if len(set(labels)) != len(labels):
        sys.exit(f"config: {what} labels must be distinct.")
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="Path to an experiments/*.yaml.")
    p.add_argument("--set", dest="overrides", action="append", default=[],
                   metavar="KEY=VALUE",
                   help="Override a config key, e.g. --set axes.orthogonalize_y=false.")
    p.add_argument("--root", default=None,
                   help="The run whose cells are plotted, overriding "
                        "directions.root (and so the axes' default root).")
    p.add_argument("--timestamp", default=None,
                   help="The run's timestamp, overriding directions.timestamp. "
                        "Prefer this to --set: a bare 20260914_123456 is a "
                        "legal YAML integer and --set would read it as one.")
    p.add_argument("--probe_timestamp", default=None,
                   help="Turn ON the probe trajectory: the trained lr probe of "
                        "THIS run timestamp, layer by layer, drawn on the "
                        "trajectory plot as a purple dotted path. Off when "
                        "omitted. Sets probe_trajectory.timestamp (a flag, not "
                        "--set, so it stays a string).")
    p.add_argument("--probe_root", default=None,
                   help="The model dir holding that probe's layer dirs "
                        "(default: directions.root, i.e. the plotted run).")
    p.add_argument("--probe_method", default=None, choices=PROBE_METHODS,
                   help="Which probe of that run to trace (default: lr).")
    p.add_argument("--out_dir", default=None,
                   help="Where the PNGs and JSON go (default: plot.out_dir, "
                        "then directions.root).")
    p.add_argument("--vector_scale", default=None, choices=PLANE_SCALES,
                   help="What the plane, grid and trajectory draw, overriding "
                        "plot.vector_scale: 'unit' (default) projects the "
                        "directions, so a point is a pair of cosines inside "
                        "the unit circle; 'raw' projects the vectors at their "
                        "own magnitudes, in activation units, with no circle "
                        "and a fitted box. 'raw' writes its figures under a "
                        "-rawscale suffix.")
    p.add_argument("--magnitude_scale", default=None, choices=MAGNITUDE_SCALES,
                   help="Under --vector_scale raw, how the two axes are "
                        "scaled, overriding plot.magnitude_scale: 'log' "
                        "(default) is a two-sided log cut off just below the "
                        "innermost point, so no range is spent on decades no "
                        "point occupies; 'linear' is the plain view, written "
                        "under a -linear suffix. Ignored under 'unit'.")
    p.add_argument("--dpi", type=int, default=None)
    p.add_argument("--show", action="store_true",
                   help="Display the figures as well as writing them.")
    args = p.parse_args()

    config_path = Path(args.config)
    raw_cfg = _load_yaml(config_path)
    _apply_overrides(raw_cfg, args.overrides)
    # After --set, so an explicit flag wins, and as STRINGS: _apply_overrides
    # parses its values as YAML, where 20260914_123456 is the integer
    # 20260914123456 and the layer dirs would then never be found.
    for flag, key in (("root", "directions.root"),
                      ("timestamp", "directions.timestamp"),
                      ("probe_timestamp", "probe_trajectory.timestamp"),
                      ("probe_root", "probe_trajectory.root"),
                      ("probe_method", "probe_trajectory.method")):
        value = getattr(args, flag)
        if value is not None:
            block, leaf = key.split(".")
            node = raw_cfg.setdefault(block, {})
            if not isinstance(node, dict):
                sys.exit(f"config: {block} must be a mapping for --{flag}.")
            node[leaf] = str(value)
    if args.probe_timestamp is not None:
        # A timestamp given on the command line is the option being asked for,
        # so it overrides `enabled: false` in the config (which is how a YAML
        # carries a probe run without drawing it by default).
        raw_cfg["probe_trajectory"]["enabled"] = True
    cfg = read_config(raw_cfg)
    if args.out_dir:
        cfg["out_dir"] = args.out_dir
    if args.dpi:
        cfg["dpi"] = args.dpi
    if args.vector_scale:
        cfg["vector_scale"] = args.vector_scale
    if args.magnitude_scale:
        cfg["magnitude_scale"] = args.magnitude_scale
    scale = cfg["vector_scale"]
    log = scale == "raw" and cfg["magnitude_scale"] == "log"

    rescaled = [c["label"] for block in ("trajectory", "components")
                for c in (cfg[block] or {}).get("controls") or ()
                if scale == "raw" and c["scale"] == "unit"]
    if rescaled:
        print(f"{LOG} vector_scale=raw: control(s) {', '.join(sorted(set(rescaled)))} "
              f"drawn as the MEAN of their members' raw vectors, not the sum of "
              f"their unit vectors (which has no magnitude to plot).")

    _, found = catsvd.find_category_files(
        cfg["timestamp"], "output", model_dir=str(cfg["root"]),
        layers=cfg["layers"])
    print(f"{LOG} {config_path}: {len(found)} layer(s) under {cfg['root']} "
          f"— L{found[0][0]} .. L{found[-1][0]}")

    # The trajectory's fixed frame: both axes built ONCE, at the reference
    # layer, so every trajectory layer can be projected onto the same pair.
    traj = cfg["trajectory"]
    found_layers = [layer for layer, _, _ in found]
    fixed_ref = fixed_axes = None
    traj_layer_set: set[int] = set()
    if traj is not None:
        traj_layer_set = ({l for l in traj["layers"] if l in found_layers}
                          if traj["layers"] else set(found_layers))
        if traj["frame"] in ("fixed", "both") and traj_layer_set:
            fixed_ref = (traj["frame_layer"] if traj["frame_layer"] is not None
                         else max(traj_layer_set))
            if fixed_ref not in found_layers:
                raise SystemExit(
                    f"trajectory.frame_layer: L{fixed_ref} has no directions in "
                    f"this run (it has L{found_layers[0]} .. L{found_layers[-1]}).")
            fixed_axes = (build_axis(cfg["x"], fixed_ref)[0],
                          build_axis(cfg["y"], fixed_ref)[0])
    fixed_projs: dict[int, dict] = {}
    projs: dict[int, dict] = {}
    frames: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    x_label = y_label = z_label = None
    annotate: set[str] = set()
    schemes: set = set()
    blob_labels: list[str] = []
    plotted: set[str] = set()
    for layer, layer_dir, path in found:
        data = catsvd.load_directions(path, "theta")
        blob_labels = data["labels"]
        if cfg["label_scheme"]:
            check_label_scheme(
                torch.load(path, map_location="cpu", weights_only=False),
                cfg["label_scheme"], where=f"directions ({path.name})")
        schemes.add(data["label_scheme"])
        idx = select_cells(data, cfg["cells"], layer=layer)
        x, x_label = build_axis(cfg["x"], layer)
        y, y_label = build_axis(cfg["y"], layer)
        z = z_label = None
        if cfg["z"] is not None:
            z, z_label = build_axis(cfg["z"], layer)
        d = data["M"].shape[1]
        if x.shape[0] != d or y.shape[0] != d or (z is not None and z.shape[0] != d):
            raise SystemExit(f"L{layer}: axis d_model ({x.shape[0]}, {y.shape[0]}) "
                             f"!= the cells' ({d}).")
        C = (load_svd_components(layer_dir, cfg["timestamp"], cfg["svd_tag"],
                                 layer=layer) if cfg["svd_tag"] else None)
        # Cells the trajectory / components figures name beyond the preset —
        # typically the seat-pooled adoption cells — are projected too, but
        # kept out of the plane, strip and by-layer views.
        extra: set[int] = set()
        for block, what in ((cfg["trajectory"], "trajectory.cells"),
                            (cfg["components"], "components.cells"),
                            ((cfg["components"] or {}).get("reference"),
                             "components.reference.cells")):
            if block and block.get("cells"):
                extra |= set(resolve_category_spec(block["cells"], data["labels"],
                                                   what=what))
        # A control's member cells are projected as well: the components figure
        # draws a control at RAW scale, as the signed mean of its members'
        # components, where the trajectory's unit-vector mean would sit at the
        # origin of a magnitude plot.
        for block_name in ("trajectory", "components"):
            for c in (cfg[block_name] or {}).get("controls") or ():
                extra |= set(parse_category_terms(
                    c["terms"], data["labels"],
                    what=f"{block_name}.controls[{c['label']}].cells"))
        extra_idx = sorted(i for i in extra if i not in set(idx) and data["present"][i])
        # The trajectory controls: each a MEAN over several cells, so not a row
        # of the blob at all — built here and projected like one.
        control_specs: dict[str, dict] = {}
        for block_name in ("trajectory", "components"):
            for c in (cfg[block_name] or {}).get("controls") or ():
                seen = control_specs.get(c["label"])
                if seen is not None and (seen["terms"], seen["scale"]) != (c["terms"], c["scale"]):
                    raise SystemExit(f"config: control {c['label']!r} is defined "
                                     f"differently under trajectory and components.")
                control_specs.setdefault(c["label"], c)
        # Under `raw` a control is the signed MEAN of its members' RAW
        # vectors — what the components figure draws — whatever scale it was
        # configured with: a mean of unit vectors is a direction, and would sit
        # at the origin of a magnitude plot.
        control_vectors = {label: control_vector(
            data, c["terms"], scale="raw" if scale == "raw" else c["scale"],
            mean=(scale == "raw"), layer=layer,
            what=f"controls[{label}].cells")
            for label, c in control_specs.items()}
        # The optional probe of another run, projected into this layer's plane
        # (None where that run has no fit for the layer — its path is shorter).
        probe_path_vec = None
        if cfg["probe_trajectory"] is not None:
            v = probe_trajectory_direction(cfg["probe_trajectory"], layer)
            if v is not None and v.shape[0] != d:
                raise SystemExit(
                    f"L{layer}: probe_trajectory d_model ({v.shape[0]}) != the "
                    f"cells' ({d}).")
            if v is not None:
                probe_path_vec = (cfg["probe_trajectory"]["label"], v)
        probe = run_probe(layer_dir, data) if cfg["probe"] else None
        proj = project_layer(data, idx, x, y, orthogonalize=cfg["orthogonalize"],
                             svd_components=C, probe=probe,
                             probe_path=probe_path_vec,
                             extra_idx=extra_idx, extra_vectors=control_vectors,
                             z=z, z_against_y=cfg["z_orthogonal_to_y"])
        projs[layer] = proj
        if fixed_axes is not None and layer in traj_layer_set:
            # The same cells, controls and probes, onto the reference layer's
            # axes instead of this layer's own (the trajectory reads nothing
            # else, so no SVD bound and no z).
            fixed_projs[layer] = project_layer(
                data, idx, *fixed_axes, orthogonalize=cfg["orthogonalize"],
                probe=probe, probe_path=probe_path_vec, extra_idx=extra_idx,
                extra_vectors=control_vectors)
        frames[layer] = plotted_frame(x, y, orthogonalize=cfg["orthogonalize"])
        plotted.update(data["labels"][i] for i in idx)
        if not annotate:
            try:
                annotate = {data["labels"][i] for i in resolve_category_spec(
                    cfg["annotate"], data["labels"], what="plot.annotate")}
            except SystemExit as e:
                print(f"{LOG} plot.annotate: {e} — annotating nothing.")
                annotate = {""}
        shown = plotted_rows(proj)
        med = float(np.median([r["in_plane"] for r in shown]))
        aligned = [r for r in shown if r["group"] != GROUP_OTHER]
        other = [r for r in shown if r["group"] == GROUP_OTHER]
        print(f"{LOG}   L{layer:<3} {len(idx)} cells  cos(x,y) {proj['cos_xy']:+.3f}  "
              f"in-plane median {med:.3f}"
              f"  (aligned·conflict {np.median([r['in_plane'] for r in aligned]) if aligned else float('nan'):.3f},"
              f" others {np.median([r['in_plane'] for r in other]) if other else float('nan'):.3f})"
              + (f"  probe cos(x) {proj['probe']['cos_x']:+.3f}" if proj["probe"] else ""))

    # A probe's norm is set by its fit, not by the activations, so under a log
    # cutoff it can be the innermost point and spend decades no cell occupies.
    if log and cfg["probe"]:
        pulled = []
        for layer, proj in sorted(projs.items()):
            if not proj["probe"]:
                continue
            inner = [min((abs(v) for v in plane_xy(r, scale) if v), default=None)
                     for r in (plotted_rows(proj) + [proj["probe"]])]
            cells = min(v for v in inner[:-1] if v is not None)
            if inner[-1] is not None and inner[-1] < cells:
                pulled.append(math.log10(cells / inner[-1]))
        if pulled:
            print(f"{LOG} magnitude_scale=log: the probe star is shorter than "
                  f"every cell at {len(pulled)} of {len(projs)} layer(s), by up "
                  f"to {max(pulled):.1f} decade(s) — a probe norm comes from its "
                  f"fit, not from the activations, so it sets no cutoff and is "
                  f"drawn at the origin. `plot.probe: false` leaves it out.")

    ts = cfg["timestamp"]
    out_dir = Path(cfg["out_dir"]) if cfg["out_dir"] else cfg["root"]
    suffix = f"__{cfg['out_tag']}" if cfg["out_tag"] else ""
    # The raw-magnitude figures get their own names, so toggling
    # plot.vector_scale does not overwrite the cosine ones.
    suffix += "-rawscale" if scale == "raw" else ""
    # `log` is the default raw view and keeps the plain name; the linear one
    # says so, so the two can sit side by side like raw and unit do.
    suffix += "-linear" if scale == "raw" and not log else ""
    stem = f"direction_plane_{ts}{suffix}"
    # The orthogonalisation is stated in the title, not appended to the label.
    y_axis_label = f"{y_label}"
    u, v, w = (AXIS_SYMBOLS[a] for a in ("x", "y", "z"))
    scheme = sorted(map(str, schemes))[0] if len(schemes) == 1 else "mixed"
    drawn = ("directions" if scale == "unit" else
             "vectors, at their own magnitudes,")
    base_title = (f"{cfg['root'].name} {ts}: category mass-mean {drawn} in "
                  f"the plane of two named axes (labels={scheme}, "
                  f"cells={cfg['cells']})\n{u} = {x_label}\n{v} = {y_label}"
                  + (f", orthogonalised against {u}" if cfg["orthogonalize"] else
                     " (raw, not orthogonalised)")
                  + (f"\n{w} = {z_label}, orthogonalised against {u}"
                     + (f" and {v}" if cfg["z_orthogonal_to_y"] else " only")
                     if z_label else "")
                  + ("\nvectors are NOT normalised: each is drawn at its own "
                     "length in activation units (no unit circle), the two "
                     "axes sharing one scale" if scale == "raw" else "")
                  + ("\nboth axes symlog, each cut off just below its own "
                     "innermost point: one decade along x is one decade along y"
                     if log else ""))
    # The axis text says which of the two views this is. The layer subscript
    # is there because the axes are rebuilt at every layer: a stacked view
    # reads each layer's cells against that layer's own frame (see the
    # axis-drift figure for how far that frame moves).
    def bracket(a: str, sub: str = r"\ell") -> str:
        theta = THETA_HAT_SYMBOL if scale == "unit" else THETA_SYMBOL
        return rf"${theta}_\ell \cdot \hat{{{AXIS_SYMBOLS[a]}}}_{{{sub}}}$"
    plane_x_label = f"{bracket('x')}: {x_label}"
    plane_y_label = f"{bracket('y')}: {y_axis_label}"

    written: list[str] = []
    if cfg["per_layer"]:
        for layer, proj in projs.items():
            out = plot_layer(
                proj, layer, out_dir / f"{stem}_L{layer}.png", annotate=annotate,
                x_label=plane_x_label, y_label=plane_y_label,
                title=f"{base_title}\nlayer {layer}, cos(x, y) = {proj['cos_xy']:+.3f}",
                dpi=cfg["dpi"], show=args.show, scale=scale, log=log)
            written.append(str(out))
    if cfg["grid"] and len(projs) > 1:
        written.append(str(plot_grid(
            projs, out_dir / f"{stem}_grid.png", annotate=annotate,
            x_label=bracket("x"), y_label=bracket("y"),
            title=base_title + ("\neach panel is scaled to its own layer"
                                if scale == "raw" else ""),
            dpi=cfg["dpi"], show=args.show, scale=scale, log=log)))
    # Layers at which the optional probe trajectory actually has a direction:
    # it names itself in the title only if there is a path to name.
    traced_probe = [l for l in sorted(projs) if projs[l].get("probe_path")]
    if cfg["probe_trajectory"] is not None and traj is None:
        print(f"{LOG} probe_trajectory is set but the trajectory figure is off "
              f"— its rows are in the JSON, nothing draws them. Add a "
              f"`trajectory:` block to see the path.")
    if traj is not None:
        traj_layers = ([l for l in traj["layers"] if l in projs]
                       if traj["layers"] else sorted(projs))
        missing = [l for l in (traj["layers"] or []) if l not in projs]
        if missing:
            print(f"{LOG} trajectory.layers: no directions at L"
                  f"{', L'.join(map(str, missing))} — skipping those.")
        if not traj_layers:
            raise SystemExit("trajectory.layers names no layer this run has.")
        if traj["cells"]:
            cell_labels = [blob_labels[i] for i in resolve_category_spec(
                traj["cells"], blob_labels, what="trajectory.cells")]
        else:
            cell_labels = sorted(plotted, key=catsvd.finegrained_sort_key)
        traj_annotate = (
            {blob_labels[i] for i in resolve_category_spec(
                traj["annotate"], blob_labels, what="trajectory.annotate")}
            if traj["annotate"] else None)
        traj_flip = ({blob_labels[i] for i in resolve_category_spec(
            traj["flip_cells"], blob_labels, what="trajectory.flip_cells")}
            if traj["flip_cells"] else set())
        # Controls first, so the adoption paths are drawn over them.
        controls = {c["label"]: c for c in traj["controls"]}
        cell_labels = list(controls) + cell_labels
        # Later entries win, so a wildcard can be given an exception.
        traj_names: dict[str, str] = {}
        for spec, name in traj["legend_names"].items():
            traj_names.update({blob_labels[i]: name for i in resolve_category_spec(
                spec, blob_labels, what="trajectory.legend_names")})
        traj_colors: dict[str, str] = {}
        for spec, color in traj["colors"].items():
            traj_colors.update({blob_labels[i]: color for i in resolve_category_spec(
                spec, blob_labels, what="trajectory.colors")})
        depth_caption = (("each marker labelled by layer"
                          if traj["layer_labels"] else
                          "markers growing with depth")
                         + (" and arrows pointing with the forward pass"
                            if traj["arrows"] else ""))
        # One figure per frame asked for. The moving frame keeps the plain
        # name; the fixed one names its reference layer, so `both` (or a
        # toggle) never overwrites the other.
        views = []
        if traj["frame"] in ("fixed", "both"):
            views.append((
                fixed_projs, f"{stem}_trajectory_fixedL{fixed_ref}.png",
                f"{bracket('x', str(fixed_ref))}: {x_label}",
                f"{bracket('y', str(fixed_ref))}: {y_axis_label}",
                f"\nFIXED frame: every layer's cells projected onto the L"
                f"{fixed_ref} axes — one plane for the whole figure (the L"
                f"{fixed_ref} points are that layer's own)"))
        if traj["frame"] in ("moving", "both"):
            views.append((
                projs, f"{stem}_trajectory.png", plane_x_label, plane_y_label,
                "\nMOVING frame: each layer's cells read against that layer's "
                "own axes, which turn with depth (see the axis-drift figure)"))
        for view_projs, name, vx_label, vy_label, frame_line in views:
            written.append(str(plot_trajectory(
                view_projs, traj_layers, cell_labels, out_dir / name,
                x_label=vx_label, y_label=vy_label,
                title=(f"{base_title}\n{len(cell_labels) - len(controls)} cells"
                       + (f" and {len(controls)} control(s)" if controls else "")
                       + f" over {len(traj_layers)} layers; each path is one "
                       f"cell through depth, {depth_caption}"
                       + frame_line
                       + (f"\npurple dotted path: {cfg['probe_trajectory']['label']}"
                          if traced_probe else ""))
                      if traj["title"] else None,
                dpi=cfg["dpi"], show=args.show, annotate=traj_annotate,
                with_probe=traj["probe"], layer_tags=traj["layer_tags"],
                layer_labels=traj["layer_labels"], flip=traj_flip,
                controls=controls, names=traj_names, y_min=traj["y_min"],
                probe_path=cfg["probe_trajectory"], scale=scale, log=log,
                arrows=traj["arrows"], colors=traj_colors,
                linestyle=traj["linestyle"])))
        print(f"{LOG}   trajectory ({traj['frame']} frame"
              + (f", fixed at L{fixed_ref}" if fixed_ref is not None else "")
              + f"): {len(cell_labels)} cell(s) over layers "
              f"{traj_layers}: {', '.join(cell_labels)}")
        if cfg["probe_trajectory"] is not None:
            traced = [l for l in traj_layers if projs[l].get("probe_path")]
            spec = cfg["probe_trajectory"]
            print(f"{LOG}   probe trajectory: {spec['label']} "
                  f"[{spec['root'].name} {spec['timestamp']}] over "
                  f"{len(traced)} of {len(traj_layers)} layer(s)")
    comp = cfg["components"]
    if comp is not None:
        comp_layers = ([l for l in comp["layers"] if l in projs]
                       if comp["layers"] else sorted(projs))
        if not comp_layers:
            raise SystemExit("components.layers names no layer this run has.")
        comp_labels = [blob_labels[i] for i in resolve_category_spec(
            comp["cells"], blob_labels, what="components.cells")]
        ref_labels = ref_label = None
        if comp["reference"]:
            ref_labels = [blob_labels[i] for i in resolve_category_spec(
                comp["reference"]["cells"], blob_labels,
                what="components.reference.cells")]
            ref_label = comp["reference"]["label"]
        comp_controls = {}
        for c in comp["controls"] or []:
            members = {blob_labels[i]: coeff for i, coeff in parse_category_terms(
                c["terms"], blob_labels,
                what=f"components.controls[{c['label']}].cells").items()}
            comp_controls[c["label"]] = {**c, "members": members}
        comp_names: dict[str, str] = {}
        comp_colors: dict[str, str] = {}
        for spec, color in (comp["colors"] or {}).items():
            comp_colors.update({blob_labels[i]: color for i in resolve_category_spec(
                spec, blob_labels, what="components.colors")})
        for spec, name in (comp["legend_names"] or {}).items():
            comp_names.update({blob_labels[i]: name for i in resolve_category_spec(
                spec, blob_labels, what="components.legend_names")})
        written.append(str(plot_components(
            projs, comp_layers, list(comp_controls) + comp_labels,
            out_dir / f"{stem}_components.png", reference=ref_labels,
            reference_label=ref_label or "control cells",
            controls=comp_controls, names=comp_names, colors=comp_colors,
            x_label=x_label, y_label=y_axis_label,
            title=(f"{base_title}\ncomponents of {len(comp_labels)} cells along "
                   f"the {'three' if z_label else 'two'} axes, in activation "
                   f"units, against layer") if comp["title"] else None,
            dpi=cfg["dpi"], show=args.show, scale=comp["scale"],
            z_label=z_label)))
        print(f"{LOG}   components: {len(comp_labels)} cell(s) over layers "
              f"{comp_layers}: {', '.join(comp_labels)}"
              + (f"; controls: {', '.join(comp_controls)}" if comp_controls else "")
              + (f"; reference = mean of {', '.join(ref_labels)}" if ref_labels
                 else ""))
    if len(projs) > 1:
        written.append(str(plot_by_layer(
            projs, out_dir / f"{stem}_bylayer.png", x_label=x_label,
            y_label=y_axis_label, title=base_title, dpi=cfg["dpi"],
            show=args.show)))
    drift = None
    if cfg["axis_drift"] and len(frames) > 1:
        drift = axis_drift(frames)
        for key in ("x", "y"):
            adj = np.diag(drift[key], k=1)
            print(f"{LOG}   axis drift {key}: adjacent-layer cos min "
                  f"{adj.min():+.3f}, median {np.median(adj):+.3f}; "
                  f"first vs last layer {drift[key][0, -1]:+.3f}")
        # The axes do not depend on the vector scale, so the drift figure
        # keeps the plain stem whichever view the other figures are in.
        drift_stem = f"direction_plane_{ts}" + (
            f"__{cfg['out_tag']}" if cfg["out_tag"] else "")
        written.append(str(plot_axis_drift(
            drift, out_dir / f"{drift_stem}_axis_drift.png",
            x_label=x_label, y_label=y_label,
            orthogonalize=cfg["orthogonalize"],
            title=(f"{cfg['root'].name} {ts}: how far each named axis turns "
                   f"between layers — the frame every stacked view reads the "
                   f"cells against is rebuilt at each layer ℓ")
                  if cfg["axis_drift_title"] else None,
            dpi=cfg["dpi"], show=args.show)))

    json_path = out_dir / f"{stem}.json"
    json_path.write_text(json.dumps({
        "script": "scripts/plot_direction_plane.py",
        "config": str(config_path),
        "root": str(cfg["root"]), "timestamp": ts, "cells": cfg["cells"],
        "label_scheme": sorted(map(str, schemes)),
        "axes": {k: {kk: (str(vv) if isinstance(vv, Path) else vv)
                     for kk, vv in cfg[k].items()}
                 for k in ("x", "y", "z") if cfg[k] is not None},
        "x_label": x_label, "y_label": y_label, "z_label": z_label,
        "orthogonalize_y": cfg["orthogonalize"],
        "z_orthogonal_to_y": cfg["z_orthogonal_to_y"], "svd_tag": cfg["svd_tag"],
        "vector_scale": scale,
        "magnitude_scale": cfg["magnitude_scale"] if scale == "raw" else None,
        "trajectory": cfg["trajectory"],
        # The trajectory's fixed-frame projections: every trajectory layer onto
        # the reference layer's axes (the moving frame is `layers` below).
        "trajectory_fixed_frame": ({"layer": fixed_ref,
                                    "layers": {str(l): fixed_projs[l]
                                               for l in sorted(fixed_projs)}}
                                   if fixed_projs else None),
        "components": cfg["components"],
        "probe_trajectory": cfg["probe_trajectory"],
        "layers": {str(l): projs[l] for l in sorted(projs)},
        # Rows / columns in `layers` order; y is ŷ⊥ under orthogonalize_y.
        "axis_drift": ({"layers": drift["layers"],
                        "x": drift["x"].round(6).tolist(),
                        "y": drift["y"].round(6).tolist()}
                       if drift is not None else None),
        "plots": written,
    }, indent=2, default=str))
    print(f"{LOG} wrote {len(written)} figure(s) and {json_path}")


if __name__ == "__main__":
    main()
