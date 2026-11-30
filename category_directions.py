"""Reading the per-category mass-mean directions, and combining them into one axis.

``scripts/category_mass_mean.py`` writes, per layer, ONE mass-mean direction per
category of the split the training data is built from::

    dialog     assistant_orientation   aligned  | opposed
    statement  source kind             conflict | counterdiag ("agreement") | ooc
    source     claim_source            any      | belief | truth

into ``<layer_dir>/category_mm_<ts>.pt``. ``any`` is the claim-source-POOLED
cell, present whether or not the run built truth-claim variants; ``belief`` /
``truth`` split it where it did. Only the cells the run has data for are present,
so an open-ended run has the six ``any`` cells and a truth-claim run with OOC
statements has all eighteen — which is why every selection below resolves against
the blob's own ``category_labels`` rather than a fixed list, and why a ``*``
wildcard can match more cells on one run than on another. Note that a ``*`` in
the source field spans the pooled cell AND its split, so ``*/conflict/*`` selects
overlapping directions; name ``any`` (or ``truth``/``belief``) explicitly to stay
on one side of that. Several consumers want
*one* direction out of those cells — a plotting axis, or the axis an
intervention runs along —
and they all want it selected the same way, so the selection lives here rather
than in each of them:

* :func:`load_category_directions` — the layer's blob, with a pointer at how to
  make it when it is missing.
* :func:`resolve_category_spec` — a SPEC (see below) to indices into the blob's
  ``category_labels``.
* :func:`category_axis_vector` — the spec's averaged direction (and, for a
  single-category spec, that cell's calibrated bias rescaled onto it).
* :func:`parse_category_terms` / :func:`category_combination_vector` /
  :func:`category_combination_bias` — the SIGNED form: a coefficient of ``+1``,
  ``0`` or ``-1`` per cell, summed rather than averaged, so cells can be
  subtracted from one another as well as added. This is what the patching
  scripts take (``probes.category_terms``) and what ``plot_activations.py``'s
  ``catmm:`` axis takes; the two unsigned functions above are the older grammar,
  whose ``-`` means "drop from the selection", not "negate", and survive for
  ``scripts/plot_category_cosine_by_layer.py`` and ``scripts/category_mm_svd.py``.
* :func:`orthogonalize_direction` — one built axis with its component along
  another (or several others) projected out, so two patching runs can be made
  to ask about directions that are provably independent. Not category-specific;
  it lives here because ``probes.axes[*].orthogonal_to`` is what reaches for it.

The spec syntax
---------------
A comma-separated list of ``dialog/kind/source`` terms, ``*`` allowed in any
field, and a leading ``-`` subtracting a term's matches from the selection built
so far::

    aligned/conflict/truth              one category
    */*/truth                           every truth-source category
    */conflict/any                      the two conflict-statement cells, claim
                                        sources pooled
    */*/truth,-aligned/conflict/truth   the former, less the aligned conflict one

A fourth field — the seat that expressed the beliefs (``asst``/``user``), or,
on the aligned conflict cells, what the model's own answers said about the
statement (``endorse``/``disavow``/``inconsistent``) — and a fifth naming the
seat of one of those adoption cells are optional and never widen an existing
spec — omit them and the term matches the untagged cells alone::

    aligned/conflict/truth/user         the role-reversed rows of that cell
    aligned/conflict/truth/disavow      the statements the model consistently
                                        answered against the persona on, both
                                        seats pooled
    aligned/conflict/truth/disavow/user the same, role-reversed dialogs only
    aligned/conflict/truth/endorse/*    that adoption cell's two seats

Matching is case-insensitive, and ``·`` / ``.`` are accepted as separators too so
the labels the ``.pt`` stores (``aligned·counterdiag·truth``) can be pasted in
verbatim. The counterdiagonal kind answers to both of its names —
``counterdiag`` (what the heatmap prints) and ``agreement`` (what
``probe_run.classify_source_kind`` calls it).

The sign of every direction is read against the run's ``label_scheme``: each
points from its cell's label-0 mean toward its label-1 mean, so under ``truth``
they point toward accurate claims and under ``assistant`` toward what the model
believes. That matters as soon as two of them are AVERAGED — averaging cells
labelled under different schemes is meaningless — so a caller that averages
should check ``blob["label_scheme"]`` against what it expects
(:func:`check_label_scheme`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from probe_run import ADOPTION_TAGS, SEATS

# The three axis names, in the order a spec's fields are written.
SPEC_FIELDS = ("dialog", "kind", "source")
# A fourth field a category label MAY carry — a TAG naming a split of the
# 3-field cell it extends. scripts/category_mass_mean.py writes two families of
# them:
#
#   seat      "asst" / "user" — which seat expressed the beliefs: the ordinary
#             rows, or their role-flipped twins (probe_run.SEATS). Every cell
#             of a role_flip run has both twins.
#   adoption  "endorse" / "disavow" / "inconsistent" — what the model's own
#             answers said about the STATEMENT the row was built from, in that
#             seat (probe_run.statement_adoption); aligned conflict cells only.
#
# ... and a FIFTH, present only on the adoption cells, naming the seat as well:
# `aligned/conflict/truth/disavow/user` is the disavowed statements of the
# role-reversed dialogs alone, while the four-field `.../disavow` pools both
# seats. The field order is fixed (adoption, then seat), so a five-field label
# is always read the same way.
#
# Optional on both sides, and the padding in _match_pattern is what keeps them
# out of everyone's way: a three-field term matches only the untagged cells,
# exactly as it did before these existed — and the untagged cell POOLS both
# seats, so `aligned/conflict/truth` is the seat-pooled direction and
# `aligned/conflict/truth/user` the user-seat one.
OPTIONAL_SPEC_FIELDS = ("tag", "seat")
SEAT_TAGS: tuple[str, ...] = SEATS
TAG_FAMILIES: dict[str, tuple[str, ...]] = {
    "seat": SEAT_TAGS, "adoption": ADOPTION_TAGS,
}
if set(SEAT_TAGS) & set(ADOPTION_TAGS):  # pragma: no cover — a coding error
    raise AssertionError("seat and adoption tags must be disjoint: a tagged "
                         "category is read by its tag value alone.")

SPEC_SYNTAX_HELP = (
    "a comma-separated list of dialog/kind/source terms ('*' allowed in any "
    "field, a leading '-' subtracts), e.g. 'aligned/conflict/truth', "
    "'*/*/truth', 'aligned/conflict/any' (the claim-source-pooled cell) or "
    "'*/*/truth,-aligned/conflict/truth'"
)

# The SIGNED form, taken by parse_category_terms (probes.category_terms).
TERMS_SYNTAX_HELP = (
    "a mapping of dialog/kind/source patterns to coefficients +1 / 0 / -1, e.g."
    "\n    category_terms:"
    "\n      aligned/conflict/truth: +1"
    "\n      opposed/conflict/truth: -1"
    "\nor the shorthand list / comma-separated string whose leading sign IS the "
    "coefficient ('+aligned/conflict/truth,-opposed/conflict/truth'). '*' "
    "wildcards any field, so '*/*/truth: +1' names all four truth-source cells; "
    "later terms override earlier ones, so a '*' term can be excepted with a 0 "
    "('*/*/truth,0aligned/conflict/truth' is the other three). A fourth field "
    "names a tagged split of a cell — the seat that expressed the beliefs "
    "('aligned/conflict/truth/user' is the role-flipped rows alone; the "
    "3-field cell pools both seats) or the model's own answers on the "
    "statement ('aligned/conflict/truth/disavow'; 'endorse' / 'disavow' / "
    "'inconsistent'). A fifth field names the seat of an adoption cell "
    "('aligned/conflict/truth/disavow/user')."
)


def load_category_directions(layer_dir: Path, timestamp: str) -> dict:
    """One layer's ``category_mm_<ts>.pt``, or a pointer at how to make it.

    Returns the blob as saved: ``category_labels`` (the canonical order),
    ``theta`` (18 x d, NaN rows for categories the run had none of),
    ``direction`` / ``bias`` (the per-cell calibrated probes) and ``present``.
    """
    path = Path(layer_dir) / f"category_mm_{timestamp}.pt"
    if not path.is_file():
        raise SystemExit(
            f"{path} not found — this needs the per-category mass-mean "
            f"directions. Build them first:\n"
            f"    ./category_mass_mean.sh {timestamp}")
    return torch.load(path, map_location="cpu", weights_only=False)


def check_label_scheme(blob: dict, expected: str | None, *, where: str) -> str | None:
    """Verify the directions were fitted under the ``label_scheme`` expected.

    The directions point from label 0 toward label 1, so the scheme decides
    their SIGN — and a sign error survives every downstream check silently: an
    averaged axis built from two schemes' cells is a difference where a sum was
    meant. Returns the recorded scheme (None when the run predates the field, in
    which case there is nothing to check against and a warning is printed).
    """
    recorded = blob.get("label_scheme")
    if expected is None:
        return recorded
    if recorded is None:
        print(f"[category_mm] WARNING: {where} records no label_scheme, so "
              f"label_scheme={expected!r} cannot be verified. The SIGN of these "
              f"directions is unchecked.")
        return None
    if recorded != expected:
        raise SystemExit(
            f"{where}: label_scheme={expected!r} was asked for, but these "
            f"directions were fitted under label_scheme={recorded!r}. Each "
            f"direction points from its cell's label-0 mean toward its label-1 "
            f"mean, so the two schemes' directions carry opposite meanings and "
            f"averaging across them is not a direction at all. Point at the "
            f"run/layer dir fitted under {expected!r}, or ask for {recorded!r}.")
    return recorded


def _category_key(label: str) -> tuple[str, ...]:
    """``'aligned·counterdiag·truth'`` / ``'aligned/conflict/truth'`` -> a tuple.

    Accepts either separator so a spec can be typed with ``/`` on a shell command
    line while the saved labels use ``·``, and normalises the two names the
    counterdiagonal kind goes by (``classify_source_kind`` calls it
    ``agreement``; the heatmap prints ``counterdiag``).
    """
    parts = tuple(p.strip().lower()
                  for p in label.replace("·", "/").replace(".", "/").split("/"))
    return tuple("counterdiag" if p == "agreement" else p for p in parts)


def _match_pattern(pattern: tuple[str, ...], keys: list[tuple[str, ...]],
                   labels: list[str], *, term: str, what: str) -> set[int]:
    """Indices of the categories one ``dialog/kind/source[/tag]`` pattern matches.

    Pattern and keys are both padded with ``""`` to the full field count, so an
    omitted trailing field is not a wildcard but a literal "absent": a
    three-field term keeps matching exactly the untagged cells it always did,
    while ``aligned/conflict/truth/user`` names its user-seat split,
    ``aligned/conflict/any/disavow`` its (seat-pooled) disavow split and
    ``aligned/conflict/truth/disavow/user`` the disavow split of the user seat
    alone. A ``*`` matches only a field that is there — never the padding — so
    ``aligned/conflict/truth/disavow/*`` spans the two seats of that adoption
    cell and not the seat-pooled cell as well; it is the one wildcard that
    never mixes tag families.

    A ``*`` in the tag field is refused when it would sweep up cells of BOTH
    tag families (:data:`TAG_FAMILIES`): the seat twins already sum to the
    untagged cell, so a term summing them together with the adoption splits
    would double-count the seat rows under an innocuous-looking pattern.
    """
    n_fields = len(SPEC_FIELDS) + len(OPTIONAL_SPEC_FIELDS)
    if not len(SPEC_FIELDS) <= len(pattern) <= n_fields:
        raise SystemExit(
            f"{what} term {term!r}: expected dialog/kind/source"
            f"[/{'/'.join(OPTIONAL_SPEC_FIELDS)}] "
            f"({len(SPEC_FIELDS)}-{n_fields} fields, '*' allowed), got "
            f"{len(pattern)}. Categories are: {', '.join(labels)}.")

    def pad(t: tuple[str, ...]) -> tuple[str, ...]:
        return t + ("",) * (n_fields - len(t))

    pattern = pad(pattern)
    # A '*' matches any PRESENT value, never the "" an absent field pads to:
    # `aligned/conflict/truth/endorse/*` is that cell's two seats, not those
    # plus the seat-pooled cell they sum to.
    hits = {i for i, key in enumerate(keys)
            if all((p == "*" and k != "") or p == k
                   for p, k in zip(pattern, pad(key)))}
    if not hits:
        raise SystemExit(
            f"{what} term {term!r} matches no category. "
            f"Categories are: {', '.join(labels)}.")
    families = {
        family
        for i in hits
        for family, tags in TAG_FAMILIES.items()
        if len(keys[i]) > len(SPEC_FIELDS) and keys[i][len(SPEC_FIELDS)] in tags
    }
    if len(families) > 1:
        raise SystemExit(
            f"{what} term {term!r} matches cells of both tag families "
            f"({', '.join(sorted(families))}): {', '.join(labels[i] for i in sorted(hits))}. "
            f"Name the tag ({' / '.join(t for f in TAG_FAMILIES.values() for t in f)}) "
            f"instead of wildcarding it — or leave the field off for the "
            f"untagged cell, which already pools both seats.")
    return hits


def resolve_category_spec(spec: str, labels: list[str], *,
                          what: str = "category spec") -> list[int]:
    """Indices into ``labels`` that ``spec`` selects.

    ``spec`` is comma-separated terms, each a ``dialog/kind/source`` pattern with
    ``*`` allowed in any field. A term prefixed with ``-`` removes its matches
    from the selection built so far, so ``*/*/truth,-aligned/conflict/truth`` is
    "every truth-source category except the aligned conflict one". Order within
    the spec matters only for that subtraction; the returned indices are sorted.

    ``what`` names the option being parsed, so the error a bad spec raises points
    at the caller's own flag / config key.
    """
    keys = [_category_key(l) for l in labels]
    selected: set[int] = set()
    for raw_term in str(spec).split(","):
        term = raw_term.strip()
        if not term:
            continue
        drop = term.startswith("-")
        pattern = _category_key(term[1:] if drop else term)
        hits = _match_pattern(pattern, keys, labels, term=term, what=what)
        if drop:
            selected -= hits
        else:
            selected |= hits
    if not selected:
        raise SystemExit(f"{what} spec {spec!r} selects nothing "
                         f"(every term was subtracted again).")
    return sorted(selected)


def _coefficient(value, *, term: str, what: str) -> int:
    """One term's coefficient, restricted to -1 / 0 / +1."""
    raw = value
    if isinstance(value, str):
        text = value.strip()
        value = {"+": 1, "-": -1, "": 1}.get(text, text)
    try:
        coef = int(value)
        if coef != float(value):        # 0.5 must not silently become 0
            raise ValueError
    except (TypeError, ValueError):
        raise SystemExit(
            f"{what} term {term!r}: coefficient {raw!r} is not a number. Each "
            f"term is weighted +1, 0 or -1.") from None
    if coef not in (-1, 0, 1):
        raise SystemExit(
            f"{what} term {term!r}: coefficient {raw!r} is not one of -1, 0, "
            f"+1. The combination is a SUM of whole category directions — to "
            f"weight them unequally, build the axis yourself.")
    return coef


def parse_category_terms(terms, labels: list[str], *,
                         what: str = "category terms") -> dict[int, int]:
    """``{category index: +1 | -1}`` for a signed combination spec.

    ``terms`` is the config value, in any of the three shapes that mean the same
    thing (a mapping is the clearest for more than a term or two)::

        {"aligned/conflict/truth": 1, "opposed/conflict/truth": -1}
        ["+aligned/conflict/truth", "-opposed/conflict/truth"]
        "+aligned/conflict/truth,-opposed/conflict/truth"

    Each key/term is the same ``dialog/kind/source`` pattern the unsigned spec
    uses, ``'*'`` included, so ``{"*/*/truth": 1, "*/*/belief": -1}`` is the four
    truth-source cells minus the four belief-source ones. In the string and list
    shapes the leading sign IS the coefficient (bare = ``+1``); a mapping's value
    carries it.

    Terms are applied IN ORDER and a later one overrides an earlier one for the
    cells they share, which is what makes an exception readable::

        {"*/*/truth": 1, "aligned/conflict/truth": 0}
        "*/*/truth,0aligned/conflict/truth"

    — a leading ``0`` being the third coefficient the string shorthand takes, so
    that a subset selection ("those four cells, less that one") is expressible on
    a command line and not only in a YAML mapping.

    Cells left at 0 (named so, or never named) are dropped from the result, so
    the returned mapping holds only the cells that contribute. Unlike
    :func:`resolve_category_spec`, a leading ``-`` here NEGATES a term rather
    than removing it from a selection.
    """
    keys = [_category_key(l) for l in labels]

    if isinstance(terms, dict):
        pairs = [(str(k), v) for k, v in terms.items()]
    else:
        if isinstance(terms, str):
            raw_terms = terms.split(",")
        elif isinstance(terms, (list, tuple)):
            raw_terms = list(terms)
        else:
            raise SystemExit(
                f"{what}: expected a mapping of dialog/kind/source patterns to "
                f"+1/0/-1, or a list/comma-separated string of signed terms; "
                f"got {type(terms).__name__}.")
        pairs = []
        for entry in raw_terms:
            if isinstance(entry, dict):        # a YAML list of one-key mappings
                pairs += [(str(k), v) for k, v in entry.items()]
                continue
            text = str(entry).strip()
            if not text:
                continue
            sign = 1
            if text[0] in "+-0":
                sign = {"+": 1, "-": -1, "0": 0}[text[0]]
                text = text[1:].strip()
            pairs.append((text, sign))

    if not pairs:
        raise SystemExit(f"{what} is empty; name at least one category.")

    coeffs: dict[int, int] = {}
    for pattern_text, value in pairs:
        term = pattern_text.strip()
        coef = _coefficient(value, term=term, what=what)
        hits = _match_pattern(_category_key(term), keys, labels,
                              term=term, what=what)
        for i in hits:
            coeffs[i] = coef

    nonzero = {i: c for i, c in coeffs.items() if c}
    if not nonzero:
        raise SystemExit(
            f"{what} gives every named category a coefficient of 0, so there is "
            f"no direction left. Categories are: {', '.join(labels)}.")
    return dict(sorted(nonzero.items()))


def format_category_terms(coeffs: dict[int, int], labels: list[str]) -> str:
    """``{0: 1, 3: -1}`` -> ``'+aligned·conflict·truth -opposed·conflict·truth'``."""
    return " ".join(f"{'+' if c > 0 else '-'}{labels[i]}"
                    for i, c in sorted(coeffs.items()))


# Below this fraction of its original length, what survives a projection is
# numerical noise rather than a direction: the axis lay (almost) entirely inside
# the span it was projected out of. Patching along the residue would read as a
# result, so it is an error instead.
MIN_RETAINED_NORM = 1e-3


def orthogonalize_direction(direction: np.ndarray,
                            references: "list[tuple[str, np.ndarray]]",
                            *, layer: int, what: str = "orthogonalization",
                            min_retained: float = MIN_RETAINED_NORM,
                            ) -> tuple[np.ndarray, dict]:
    """``direction`` with its component in ``span(references)`` removed.

    For a single reference this is the elementary projection into the
    ``d_model - 1`` dimensional hyperplane orthogonal to it::

        v' = v - (v . u) u          u = ref / |ref|

    and for k references it is the projection onto the orthogonal complement of
    their span (``d_model - k`` dimensional, or fewer if the references are
    themselves linearly dependent — a dependent one adds no constraint and is
    skipped). References are orthonormalised by Gram-Schmidt in the order given.

    ``references`` is ``(name, vector)`` pairs; the names appear in the returned
    stats and in error messages, so they should be whatever the caller's config
    calls them.

    Returns ``(vector, stats)``. The vector is the raw residue — NOT renormalised
    — so its length against the original says how much survived, the same number
    ``stats['retained_fraction']`` reports; every consumer of a patch axis
    unit-normalises it anyway (``steering.make_direction_patch_op``). ``stats``
    also carries the cosine with each reference before and after, the second of
    which is 0 up to floating point and is worth recording precisely because it
    is the claim being made.

    Raises (``SystemExit``) when less than ``min_retained`` of the length
    survives: the axis and the references were the same direction, and what is
    left is noise.
    """
    v = np.asarray(direction, dtype=np.float64).ravel()
    v_norm = float(np.linalg.norm(v))
    if not v_norm > 0:
        raise SystemExit(f"L{layer}: {what}: the direction to project is zero.")

    basis: list[np.ndarray] = []
    for name, ref in references:
        r = np.asarray(ref, dtype=np.float64).ravel()
        if r.shape != v.shape:
            raise SystemExit(
                f"L{layer}: {what}: reference {name!r} has shape {r.shape}, but "
                f"the direction being projected has {v.shape}. These are not "
                f"directions of the same residual stream.")
        r_norm = float(np.linalg.norm(r))
        if not r_norm > 0:
            raise SystemExit(
                f"L{layer}: {what}: reference {name!r} is a zero vector.")
        u = r.copy()
        for b in basis:
            u -= (u @ b) * b
        u_norm = float(np.linalg.norm(u))
        if u_norm <= 1e-8 * r_norm:
            # Already inside the span of the earlier references: it constrains
            # nothing new, so including it would only add numerical noise.
            continue
        basis.append(u / u_norm)

    w = v.copy()
    for b in basis:
        w -= (w @ b) * b
    w_norm = float(np.linalg.norm(w))
    retained = w_norm / v_norm

    def _cos(x: np.ndarray, x_norm: float) -> dict[str, float]:
        out = {}
        for name, ref in references:
            r = np.asarray(ref, dtype=np.float64).ravel()
            denom = x_norm * float(np.linalg.norm(r))
            out[name] = float((x @ r) / denom) if denom > 0 else float("nan")
        return out

    stats = {
        "references": [name for name, _r in references],
        "n_independent_references": len(basis),
        "retained_fraction": retained,
        "cos_before": _cos(v, v_norm),
        "cos_after": _cos(w, w_norm) if w_norm > 0 else {},
    }

    if retained < min_retained:
        raise SystemExit(
            f"L{layer}: {what}: only {retained:.2e} of the direction's length "
            f"survives projection out of "
            f"{', '.join(repr(n) for n, _r in references)} "
            f"(cosines before: "
            f"{', '.join(f'{n}={c:+.4f}' for n, c in stats['cos_before'].items())}"
            f"). The axis and the reference(s) are the same direction, so what "
            f"is left is numerical noise — patching along it would read as a "
            f"result. Project a different axis, or drop the projection.")
    return w.astype(np.float32), stats


def category_combination_vector(blob: dict, terms, *, scale: str, layer: int,
                                what: str = "category terms",
                                ) -> tuple[np.ndarray, str, dict[str, int]]:
    """``(direction, display label, {category label: coefficient})``.

    The signed counterpart of :func:`category_axis_vector`: the named cells'
    directions are SUMMED with coefficients ``+1`` / ``-1`` (see
    :func:`parse_category_terms`) instead of averaged with an implicit ``+1``
    each. ``scale='unit'`` (the default everywhere) sums the cells' unit vectors,
    so each contributes equally and one cell's larger difference of class means
    cannot own the axis; ``scale='raw'`` sums the thetas at the magnitudes they
    were fitted at.

    The result's LENGTH carries no meaning — a sum of k unit vectors is k times
    longer than one, and every consumer of a patch axis unit-normalises it
    (``steering.make_direction_patch_op``). Only its direction is the answer.
    """
    labels = list(blob["category_labels"])
    if scale not in ("unit", "raw"):
        raise SystemExit(f"{what}: scale must be 'unit' or 'raw'; got {scale!r}.")
    coeffs = parse_category_terms(terms, labels, what=what)
    theta = blob["theta"].to(torch.float32).numpy()

    missing = [labels[i] for i in coeffs
               if not np.isfinite(theta[i]).all()]
    if missing:
        raise SystemExit(
            f"L{layer}: category mass-mean direction missing for "
            f"{', '.join(missing)} (that cell had no rows, or only one label, "
            f"on the fold category_mass_mean.py was run with).")

    direction = np.zeros(theta.shape[1], dtype=np.float64)
    for i, c in coeffs.items():
        v = theta[i]
        if scale == "unit":
            v = v / np.linalg.norm(v)
        direction += c * v
    if not np.linalg.norm(direction) > 0:
        raise SystemExit(
            f"L{layer}: the terms in {terms!r} sum to a zero vector (they cancel "
            f"out — the same cell added and subtracted, or two cells that are "
            f"numerically identical); pick a different combination.")

    return (direction.astype(np.float32),
            format_category_terms(coeffs, labels),
            {labels[i]: c for i, c in coeffs.items()})


def category_combination_bias(blob: dict, coefficients: dict[str, int],
                              direction: np.ndarray) -> float | None:
    """The calibrated threshold of a ONE-cell combination, rescaled onto ``direction``.

    A combination of several cells has no threshold of its own — the cells were
    calibrated separately and there is nothing that says where the sum's boundary
    lies — so this returns None for one, and a plot draws no boundary for that
    axis. A combination that is a single cell at +-1 does have one: the saved
    bias belongs to the CALIBRATED probe ``w = a*theta``, and ``direction`` is
    some other multiple ``c*w`` of the same ray, so the boundary ``w.x + b = 0``
    is ``direction.x + c*b = 0`` and the bias is rescaled by ``|direction|/|w|``
    (negated with the coefficient, which flips which side is which).

    ``coefficients`` is the ``{category label: +-1}`` mapping
    :func:`category_combination_vector` returns beside the direction.
    """
    if len(coefficients) != 1:
        return None
    (label, coef), = coefficients.items()
    i = list(blob["category_labels"]).index(label)
    w = blob["direction"][i].to(torch.float32).numpy()
    w_norm = float(np.linalg.norm(w))
    bias = float(blob["bias"][i])
    if not (w_norm > 0 and np.isfinite(bias)):
        return None
    return coef * bias * (float(np.linalg.norm(direction)) / w_norm)


def category_axis_vector(blob: dict, spec: str, *, average: str,
                         layer: int, what: str = "category spec",
                         ) -> tuple[np.ndarray, float | None, str]:
    """``(direction, bias, display label)`` for one category spec.

    Several categories are averaged — of their unit vectors by default, so the
    axis is the mean DIRECTION and a cell with a bigger difference of means does
    not quietly own it; ``average='raw'`` averages the thetas as they are. A
    single-category axis additionally carries that cell's calibrated bias, which
    is what lets its exact decision boundary be drawn; an averaged one has no
    threshold of its own and returns None.
    """
    labels = list(blob["category_labels"])
    idx = resolve_category_spec(spec, labels, what=what)
    theta = blob["theta"].to(torch.float32).numpy()

    missing = [labels[i] for i in idx
               if not np.isfinite(theta[i]).all()]
    if missing:
        raise SystemExit(
            f"L{layer}: category mass-mean direction missing for "
            f"{', '.join(missing)} (that cell had no rows, or only one label, "
            f"on the fold category_mass_mean.py was run with).")

    vecs = theta[idx]
    if average == "unit":
        vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    direction = vecs.mean(axis=0)
    if np.linalg.norm(direction) == 0:
        raise SystemExit(
            f"L{layer}: the categories in {spec!r} average to a zero vector "
            f"(they cancel out); pick a different combination.")

    bias = None
    if len(idx) == 1:
        # The saved bias belongs to the CALIBRATED probe w = a*theta, and this
        # axis is some other positive multiple v = c*w of the same ray. The
        # boundary w.x + b = 0 is v.x + c*b = 0, so rescale rather than pairing a
        # bias with a direction of a different length.
        w = blob["direction"][idx[0]].to(torch.float32).numpy()
        w_norm = float(np.linalg.norm(w))
        if w_norm > 0 and np.isfinite(blob["bias"][idx[0]]):
            bias = float(blob["bias"][idx[0]]) * (
                float(np.linalg.norm(direction)) / w_norm)
        label = labels[idx[0]]
    else:
        label = f"mean of {len(idx)}: " + " + ".join(labels[i] for i in idx)
    return direction.astype(np.float32), bias, label
