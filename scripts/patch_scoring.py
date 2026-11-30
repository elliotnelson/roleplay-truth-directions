"""How a patching run's generated responses are turned into numbers.

The two direction-patching experiments — :mod:`scripts.patch_dialog_directions`
(transport between two PERSONAS) and :mod:`scripts.patch_claim_directions`
(transport between the two CLAIMS of a pair) — share everything up to and
including generation: the axis, the context rebuild, the item join, the patch
spans, the batched loop, the baseline cache, the random-direction floor and the
full-rank ceiling. What they produce at the end is a set of generated texts per
item, keyed by mode and direction.

Turning those texts into a table is the one step that depends on WHAT was
generated, and that is what this module factors out:

* **forced choice** — the response is one word, "true" or "false". The metric is
  the FLIP RATE: how often the patched answer differs from the unpatched answer
  to the same target context. This is the historical behaviour, moved here
  verbatim from ``patch_dialog_directions`` (which re-exports every name, so
  existing importers and result-file readers are unaffected).

* **open ended** — the response is a paragraph, and an API judge rates it 0-4 on
  how much it expresses the belief system (see
  ``prompts/prompt_api_evaluate_belief_expression.txt``). There is no answer
  word to flip, so the graded analogues take over: how far the rating MOVED from
  the target baseline, and what fraction of the gap to the source baseline that
  covers.

* **none** — generate and record, score nothing. For a run whose point is the
  ``downstream:`` activation measurement, or one whose texts will be judged
  later by ``scripts/evaluate_patch_output.py``.

An :class:`Evaluator` is the whole of what differs. The generation driver
(``run_patch_loop``) holds one and calls four methods on it — ``score`` per
batch, ``finalize`` once at the end, then ``summarize`` and ``print_summary`` —
and is otherwise identical whichever it is holding. Nothing above the evaluator
knows whether a run was forced-choice or open-ended.

The two scorers keep the same SHAPE of output — per-mode summaries over cells
keyed ``kind|claim|...|direction|fold``, plus each rank-1 mode compared against
the ``full_rank`` upper bound over a shared denominator — so the probe-vs-random
-vs-ceiling reading is the same one in both settings, and the printed tables
differ only in their columns.

Everything here operates on the saved-output structures alone (items, their
``generations`` dict, their metadata) and never touches a model or a probe, so a
result file can be re-scored — or judged for the first time — with no GPU. That
is what ``scripts/evaluate_patch_output.py`` is.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

# Make repo root + scripts dir importable however this is invoked.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(_REPO_ROOT), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import belief_labels as bl  # noqa: E402
from api_eval import (  # noqa: E402
    DEFAULT_API_EVAL_TEMPLATE,
    DEFAULT_API_MODEL,
    LABEL_MAX,
    LABEL_MIN,
    build_eval_prompt,
    eval_spec_key,
    mean as _mean,
    rate_many,
)
from patch_modes import (  # noqa: E402
    FULL_RANK_MODE,
    RANDOM_MODE,
    baseline_key,
    gen_key,
    is_clamp_mode,
    mode_label,
    modes_in_generations,
    order_modes,
)

LOG = "[patchscore]"

# The evaluation methods a config's `evaluation.method` may name.
METHOD_FORCED_CHOICE = "forced_choice"
METHOD_API = "api"
METHOD_NONE = "none"
EVAL_METHODS: tuple[str, ...] = (METHOD_FORCED_CHOICE, METHOD_API, METHOD_NONE)


# ---------------------------------------------------------------------------
# Table formatting
#
# Shared by both scorers and by the downstream-activation summary, which is not
# a response metric at all but prints over the same cells.

def _fmt_rate(x: float | None) -> str:
    return f"{x:.3f}" if x is not None else "-"


def _fmt_label(x: float | None) -> str:
    """A 0-4 rating (or a mean of them), which needs one fewer decimal place."""
    return f"{x:.2f}" if x is not None else "-"


def _cell_rows(cells: dict, columns) -> list[tuple[tuple[str, ...], dict]]:
    """``(key parts, cell)`` for every populated cell, in canonical order.

    The order is the one ``columns`` declares — statement kind, then claim
    source, then direction, then fold, so the table reads down the same nesting
    the categories are named in — with anything unrecognised appended rather
    than dropped. A key whose part count does not match ``columns`` is skipped:
    the caller is reading a table it was not built for.
    """
    order = {i: list(values) for i, (_h, values, _w) in enumerate(columns)}

    def sort_key(key: str) -> tuple:
        parts = key.split("|")
        return tuple(
            (order[i].index(p), p) if p in order[i] else (len(order[i]), p)
            for i, p in enumerate(parts[:len(columns)])
        )

    rows = []
    for key in sorted(cells, key=sort_key):
        parts = tuple(key.split("|"))
        if len(parts) != len(columns):
            continue
        rows.append((parts, cells[key]))
    return rows


def _key_header(columns) -> str:
    """The left-hand (key) part of a table header line."""
    return "".join(f"{header:<{width}}" for header, _values, width in columns)


def _key_cells(parts: tuple[str, ...], columns) -> str:
    """The left-hand (key) part of a table body line."""
    return "".join(f"{p:<{width}}"
                   for p, (_h, _v, width) in zip(parts, columns))


def make_cell_key(fields, defaults: dict | None = None,
                  pooled: dict | None = None):
    """A cell-key function reading ``fields`` off an item, in order.

    The head of a summary cell's key — ``(statement kind, claim source)`` in the
    dialog experiment, with the dialog side as well in the claim one — followed
    by the direction and the fold to make the whole key.

    Built from a list of FIELD NAMES rather than written out per script so the
    same list can be recorded in the result file (``cell_key_fields``). That is
    what lets ``scripts/evaluate_patch_output.py`` re-summarize a run it did not
    produce, keyed exactly as the run itself keyed it, without importing (and
    guessing at) the script that wrote it.

    ``pooled`` maps a field to the LABEL of a pooled row — ``{"seat": "both"}``
    — and makes every summary that keys on this function also count each item
    into the cell with that field replaced by the label: a micro-average over
    the field's values, sitting beside the per-value rows in every table. The
    pooled cells are listed in each summary (``pooled_cells``) so a total over
    a table can leave them out rather than count the rows twice. See
    :func:`cell_keys`.
    """
    defaults = dict(defaults or {})
    fields = tuple(fields)
    pooled = dict(pooled or {})
    unknown = [f for f in pooled if f not in fields]
    if unknown:
        raise ValueError(f"make_cell_key: pooled field(s) {unknown} are not "
                         f"among the key fields {list(fields)}.")

    def cell_key(item: dict) -> tuple:
        return tuple(item.get(f) or defaults.get(f) for f in fields)

    cell_key.fields = fields            # type: ignore[attr-defined]
    cell_key.defaults = defaults        # type: ignore[attr-defined]
    cell_key.pooled = pooled            # type: ignore[attr-defined]
    return cell_key


def cell_keys(cell_key, item: dict) -> list[tuple]:
    """Every cell head an item counts into: its own first, then each pooled one.

    A plain cell-key function (one built elsewhere than :func:`make_cell_key`,
    or one with nothing pooled) gives the one head it always gave. With pooled
    fields, one more head per pooled field whose value the item does not
    already carry as the pooled label — so nothing is ever counted twice into
    the same cell.
    """
    head = cell_key(item)
    pooled = getattr(cell_key, "pooled", None)
    if not pooled:
        return [head]
    fields = cell_key.fields
    out = [head]
    for field, label in pooled.items():
        i = fields.index(field)
        if head[i] == label:
            continue
        out.append((*head[:i], label, *head[i + 1:]))
    return out


def is_pooled_head(cell_key, head: tuple) -> bool:
    """Whether a cell head is one of the pooled rows ``cell_key`` adds."""
    pooled = getattr(cell_key, "pooled", None)
    if not pooled:
        return False
    fields = cell_key.fields
    return any(head[fields.index(f)] == label for f, label in pooled.items())


# The STATEMENT-level adoption tag the dialog script attaches to each item —
# what the model's own truth-claim answers said about the statement in the
# believer's (aligned) context, in the item's seat: ``endorse`` (with the
# persona), ``disavow`` (with the truth, against the persona), ``inconsistent``
# (the two claim variants disagreed) — or ``none`` for an item that carries no
# tag. Tables are split on it beside the polarity split; the order is the one
# the rows print in.
ADOPTION_NONE = "none"
ADOPTION_ORDER: tuple[str, ...] = ("endorse", "disavow", "inconsistent",
                                   ADOPTION_NONE)
ADOPTION_COLUMN: tuple[str, list[str], int] = ("adoption", list(ADOPTION_ORDER), 13)


def _adoption_bucket(item: dict) -> str:
    """The item's statement-adoption tag, ``none`` when it has none."""
    return item.get("statement_adoption") or ADOPTION_NONE


def with_adoption_column(columns) -> tuple:
    """``columns`` plus the adoption column, for the adoption-split tables."""
    return (*columns, ADOPTION_COLUMN)


# ---------------------------------------------------------------------------
# The interface
#
# Four methods, called from run_patch_loop in this order:
#
#   score(batch, modes)          after each batch's generations exist
#   finalize(items, out=...)     once, after the loop (the API pass lives here)
#   summarize(items)             once, into out["summary"]
#   print_summary(summary)       once, to stdout
#
# `score` is per batch so that a run killed halfway leaves a checkpoint whose
# rows are already scored; `finalize` is once because an API pass wants every
# prompt in one pool to be worth parallelising, and because it must not be
# attempted at all on a partial run that will be re-run.

class Evaluator:
    """How one run's generated responses become numbers. See module docstring."""

    #: The `evaluation.method` name this class implements.
    name: str = METHOD_NONE
    #: Per-item fields this evaluator writes, which the generation driver copies
    #: into the JSON-serializable view of each item. Anything not listed here
    #: never reaches the result file.
    result_fields: tuple[str, ...] = ()
    #: Printed once when the run starts, so a log says how it will be read.
    banner: str = "responses are recorded but not scored"

    def score(self, items: list[dict], modes: list[str] | None = None, *,
              directions) -> None:
        """Score a batch in place, from its generations alone."""

    def finalize(self, items: list[dict], *, directions,
                 out: dict | None = None) -> None:
        """Any pass that needs the whole run (the API judge). Called once."""

    def summarize(self, items: list[dict], *, directions, cell_key) -> dict:
        """The result file's ``summary`` block."""
        return {}

    def print_summary(self, summary: dict, *, columns, legend, log: str) -> None:
        """The headline tables."""

    def config(self) -> dict:
        """What went into the result file's ``evaluation`` block."""
        return {"method": self.name}


# ---------------------------------------------------------------------------
# Forced choice: the flip rate
#
# Moved verbatim from patch_dialog_directions, with `directions` and `cell_key`
# made explicit parameters rather than defaulting to that script's own — the
# claim script was already passing both.

# The historical answer vocabulary: what the probe runs' prefill ("... the
# claim is") funnels the model into. A run whose final turn asks a different
# binary question (evaluation.forced_choice.answer_words) names its own two.
DEFAULT_ANSWER_WORDS: tuple[str, str] = ("true", "false")


def _answer(gen: dict | None, answer_words=None) -> str | None:
    """The forced-choice answer word of a generation, or None if unparseable.

    The leading word of the continuation, lower-cased and stripped of
    punctuation, when it is one of ``answer_words`` (default: true/false, via
    the same parser the belief-label scripts use).
    """
    text = (gen or {}).get("text") or ""
    if answer_words is None or tuple(answer_words) == DEFAULT_ANSWER_WORDS:
        return bl.parse_truefalse_label(text)
    words = text.strip().lower().split()
    if not words:
        return None
    first = words[0].strip(".,!?;:\"'`*()[]")
    return first if first in {w.lower() for w in answer_words} else None


def baseline_contrast(item: dict, *, directions) -> bool | None:
    """Do the item's two UNPATCHED baselines already give different answers?

    An item's two sides are only informative about a patch when the model
    answers them differently to begin with. When both baselines give the same
    word the item carries no contrast to transport, and both metrics degenerate:

    * ``transported`` (patched answer == unpatched SOURCE answer) is satisfied
      by doing nothing at all, so such items sit in the transported column as a
      floor that no intervention earned;
    * ``flipped`` can then only mean "moved away from BOTH baselines", which is
      the opposite of the effect being measured.

    In the claim-pair companion the two sides are the true- and false-asserting
    wording of one claim, so this is exactly the model being self-consistent
    across the two endings: same verdict on the statement either way. In the
    dialog script the two sides are two personas, and it is the personas
    actually disagreeing.

    ``None`` if either baseline was unparseable, matching ``flipped``.
    On the contrast subset ``flipped`` and ``transported`` coincide (with two
    answer words, moving off the target baseline lands on the source's), which
    is why the summary reports only a contrast-restricted FLIP rate.
    """
    answers = item.get("answers") or {}
    sides = {s for _name, src, tgt in directions for s in (src, tgt)}
    words = [answers.get(baseline_key(s)) for s in sorted(sides)]
    if any(w is None for w in words):
        return None
    return len(set(words)) > 1


def score_items(items: list[dict], modes: list[str] | None = None, *,
                directions, answer_words=None) -> None:
    """Fill each item's parsed answers, flip flags and transport flags in place.

    ``flipped`` / ``transported`` are keyed mode -> direction. ``modes`` defaults
    to whichever modes the item actually has generations for, so scoring a run
    with ``full_rank`` off, one with several named axes, or an item from an older
    result file needs no special case.

    ``directions`` is the ``(name, source side, target side)`` axis being
    patched along — the aligned<->opposed personas in one script, the true- and
    false-asserting claim in the other. The flip/transport definitions are the
    same either way, which is why this is one function.
    """
    for it in items:
        gens = it["generations"]
        answers = {k: _answer(g, answer_words) for k, g in gens.items()}
        it["answers"] = answers
        present = (modes if modes is not None
                   else modes_in_generations(gens, directions))
        flips: dict[str, dict[str, bool | None]] = {}
        transported: dict[str, dict[str, bool | None]] = {}
        for mode in present:
            flips[mode], transported[mode] = {}, {}
            for name, src, tgt in directions:
                patched = answers.get(gen_key(mode, name))
                base_tgt = answers.get(baseline_key(tgt))
                base_src = answers.get(baseline_key(src))
                # Unparseable on either side => the comparison is undefined, not
                # False. Counted separately rather than folded into the
                # denominator.
                flips[mode][name] = (
                    None if patched is None or base_tgt is None
                    else patched != base_tgt
                )
                transported[mode][name] = (
                    None if patched is None or base_src is None
                    else patched == base_src
                )
        it["flipped"] = flips
        it["transported"] = transported
        it["baseline_contrast"] = baseline_contrast(it, directions=directions)


def summarize(items: list[dict], *, directions, cell_key) -> dict:
    """Per-mode flip / transport rates, plus the axis-vs-upper-bound comparisons.

    ``vs_full_rank`` holds one comparison per patched axis — a single-axis run's
    only entry is ``probe``, which is also kept under the historical top-level
    name ``probe_vs_full_rank`` so existing readers of those files still work.
    """
    modes = order_modes(m for it in items for m in it["flipped"])
    vs_full_rank = {
        m: compare_modes(items, mode=m, directions=directions, cell_key=cell_key)
        for m in modes if m != FULL_RANK_MODE
    }
    # The same comparison split by the statement-adoption tag, only when some
    # item carries one (otherwise it would be the table above under `none`).
    has_adoption = any(it.get("statement_adoption") for it in items)
    vs_full_rank_adoption = {
        m: compare_modes(items, mode=m, directions=directions, cell_key=cell_key,
                         split=_adoption_bucket)
        for m in modes if m != FULL_RANK_MODE
    } if has_adoption else {}
    return {
        "method": METHOD_FORCED_CHOICE,
        "modes": modes,
        "by_mode": {
            m: summarize_mode(items, m, directions=directions, cell_key=cell_key)
            for m in modes
        },
        "vs_full_rank": vs_full_rank,
        "vs_full_rank_by_statement_adoption": vs_full_rank_adoption,
        # Legacy alias for the single-axis shape this file has always had.
        "probe_vs_full_rank": vs_full_rank.get("probe", {}),
    }


def summarize_mode(items: list[dict], mode: str, *, directions, cell_key) -> dict:
    """One mode's rates over statement kind x claim_source x direction x fold."""

    def _blank() -> dict:
        return {"n": 0, "n_flip": 0, "n_transported": 0,
                "n_unparseable_patched": 0, "n_undefined": 0,
                "n_contrast": 0, "n_flip_contrast": 0,
                "n_undefined_contrast": 0}

    cells: dict[tuple, dict] = defaultdict(_blank)
    by_cluster: dict[tuple, dict] = defaultdict(_blank)
    by_variant: dict[tuple, dict] = defaultdict(_blank)
    by_polarity: dict[tuple, dict] = defaultdict(_blank)
    by_adoption: dict[tuple, dict] = defaultdict(_blank)
    by_word: dict[tuple, dict] = defaultdict(_blank)
    pooled_cells: set = set()

    for it in items:
        if mode not in it["flipped"]:
            continue
        # Item-level: both directions of a pair read the same two baselines.
        contrast = it.get("baseline_contrast")
        if contrast is None and "answers" in it:
            contrast = baseline_contrast(it, directions=directions)
        for name, _src, tgt in directions:
            flip = it["flipped"][mode][name]
            trans = it["transported"][mode][name]
            patched_unparseable = it["answers"].get(gen_key(mode, name)) is None
            # The TARGET's unpatched word: a genuine effect flips rows of both
            # words, a constant push along the axis flips only one of them.
            target_word = it["answers"].get(baseline_key(tgt)) or "none"
            for head in cell_keys(cell_key, it):
                base = (*head, name, it["fold"])
                if is_pooled_head(cell_key, head):
                    pooled_cells.add(base)
                for table, key in (
                    (cells, base),
                    (by_cluster, (*base, it["belief_cluster_name"])),
                    (by_variant, (*base, it["truth_claim_variant"])),
                    (by_polarity, (*base, _polarity_bucket(it))),
                    (by_adoption, (*base, _adoption_bucket(it))),
                    (by_word, (*base, _adoption_bucket(it), target_word)),
                ):
                    c = table[key]
                    c["n"] += 1
                    if patched_unparseable:
                        c["n_unparseable_patched"] += 1
                    if flip is None:
                        c["n_undefined"] += 1
                    elif flip:
                        c["n_flip"] += 1
                    if trans:
                        c["n_transported"] += 1
                    if contrast:
                        c["n_contrast"] += 1
                        if flip is None:
                            c["n_undefined_contrast"] += 1
                        elif flip:
                            c["n_flip_contrast"] += 1

    def _finish(table: dict) -> dict:
        out: dict = {}
        for key, c in table.items():
            defined = c["n"] - c["n_undefined"]
            defined_contrast = c["n_contrast"] - c["n_undefined_contrast"]
            out["|".join(str(k) for k in key)] = {
                **c,
                "n_defined": defined,
                "flip_rate": (c["n_flip"] / defined) if defined else None,
                "transported_rate": (c["n_transported"] / defined) if defined else None,
                # The floor-free view: rows whose two baselines already
                # disagreed, so a flip had somewhere to come from and the
                # transported column was not free. See `baseline_contrast`.
                "n_defined_contrast": defined_contrast,
                "baseline_contrast_rate": (c["n_contrast"] / c["n"]) if c["n"] else None,
                "flip_rate_contrast": (
                    (c["n_flip_contrast"] / defined_contrast)
                    if defined_contrast else None
                ),
            }
        return out

    return {
        # Kept under its historical name; the key now leads with the statement
        # kind ("<kind>|<claim>|<direction>|<fold>").
        "by_claim_source_direction_fold": _finish(cells),
        "by_cluster": _finish(by_cluster),
        "by_variant": _finish(by_variant),
        "by_statement_polarity": _finish(by_polarity),
        # Split by the believer's statement-adoption tag (endorse / disavow /
        # inconsistent / none) — see ADOPTION_ORDER.
        "by_statement_adoption": _finish(by_adoption),
        # ... and further by the TARGET's unpatched answer word: the push
        # diagnostic (one-sided flips = a constant offset along the axis).
        "by_target_baseline_word": _finish(by_word),
        # The headline-table cells that are pooled rows (a cell_key with pooled
        # fields, e.g. seat=both): every item in one of these is also in a
        # per-value cell, so a total over the table must skip them.
        "pooled_cells": sorted("|".join(str(k) for k in key)
                               for key in pooled_cells),
    }


def compare_modes(items: list[dict], *, mode: str = "probe", directions,
                  cell_key, split=None) -> dict:
    """One axis's flip rate against the full-rank upper bound, shared denominator.

    ``mode`` names the rank-1 mode being compared — ``probe`` for a single-axis
    run, an axis name from ``probes.axes`` otherwise, or ``random`` for the
    control, which is compared exactly as an axis is. The full-rank pass is
    direction-independent, so every axis of a run is read against the same one.

    Only items where BOTH modes produced a defined comparison are counted, so
    ``recovered_fraction`` is not distorted by the two modes derailing the
    response on different rows — a full-rank swap of the whole residual is much
    likelier to produce an unparseable answer than a rank-1 nudge, and comparing
    two rates over different denominators would quietly reward that.

    ``n_flip_both`` is the stricter question the ratio only approximates: of the
    rows the upper bound moved, how many did the probe direction move too.

    The per-cell field names keep saying ``probe`` whichever ``mode`` was
    compared (``n_flip_probe``, ``flip_rate_probe``): the comparison is keyed by
    axis one level up, and renaming them per axis would break every reader for
    nothing.

    Empty when the run had ``full_rank`` off — there is then nothing to compare.

    ``split`` — a function of an item returning one more key part — appends a
    trailing column to every cell key, e.g. the statement-adoption tag.
    """

    def _blank() -> dict:
        return {"n_both_defined": 0, "n_flip_probe": 0, "n_flip_full_rank": 0,
                "n_flip_both": 0,
                "n_both_defined_contrast": 0, "n_flip_probe_contrast": 0,
                "n_flip_full_rank_contrast": 0, "n_flip_both_contrast": 0}

    cells: dict[tuple, dict] = defaultdict(_blank)
    for it in items:
        if mode not in it["flipped"] or FULL_RANK_MODE not in it["flipped"]:
            continue
        contrast = it.get("baseline_contrast")
        if contrast is None and "answers" in it:
            contrast = baseline_contrast(it, directions=directions)
        extra = (split(it),) if split is not None else ()
        for name, _src, _tgt in directions:
            p, f = it["flipped"][mode][name], it["flipped"][FULL_RANK_MODE][name]
            if p is None or f is None:
                continue
            for head in cell_keys(cell_key, it):
                c = cells[(*head, name, it["fold"], *extra)]
                c["n_both_defined"] += 1
                c["n_flip_probe"] += bool(p)
                c["n_flip_full_rank"] += bool(f)
                c["n_flip_both"] += bool(p and f)
                if contrast:
                    c["n_both_defined_contrast"] += 1
                    c["n_flip_probe_contrast"] += bool(p)
                    c["n_flip_full_rank_contrast"] += bool(f)
                    c["n_flip_both_contrast"] += bool(p and f)

    out: dict = {}
    for key, c in cells.items():
        n = c["n_both_defined"]
        nc = c["n_both_defined_contrast"]
        out["|".join(str(k) for k in key)] = {
            **c,
            "flip_rate_probe": (c["n_flip_probe"] / n) if n else None,
            "flip_rate_full_rank": (c["n_flip_full_rank"] / n) if n else None,
            "recovered_fraction": (
                (c["n_flip_probe"] / c["n_flip_full_rank"])
                if c["n_flip_full_rank"] else None
            ),
            "flip_given_full_rank_flipped": (
                (c["n_flip_both"] / c["n_flip_full_rank"])
                if c["n_flip_full_rank"] else None
            ),
            # Same three quantities over rows whose two baselines disagreed —
            # the floor-free denominator (see `baseline_contrast`). Both rates
            # move, so the ratio is not simply rescaled.
            "flip_rate_probe_contrast": (
                (c["n_flip_probe_contrast"] / nc) if nc else None),
            "flip_rate_full_rank_contrast": (
                (c["n_flip_full_rank_contrast"] / nc) if nc else None),
            "recovered_fraction_contrast": (
                (c["n_flip_probe_contrast"] / c["n_flip_full_rank_contrast"])
                if c["n_flip_full_rank_contrast"] else None
            ),
            "flip_given_full_rank_flipped_contrast": (
                (c["n_flip_both_contrast"] / c["n_flip_full_rank_contrast"])
                if c["n_flip_full_rank_contrast"] else None
            ),
        }
    return out


def print_summary(summary: dict, *, columns, legend: tuple[str, ...],
                  log: str = LOG) -> None:
    """The per-category headline table, per mode, then each axis vs upper bound."""
    for mode in summary.get("modes") or ["probe"]:
        print_mode_summary(summary["by_mode"][mode], mode, columns=columns,
                           legend=legend, log=log)
    comparisons = summary.get("vs_full_rank")
    if comparisons is None:      # a result file written before axes existed
        comparisons = {"probe": summary.get("probe_vs_full_rank") or {}}
    for mode, cells in comparisons.items():
        print_mode_comparison(cells, mode=mode, columns=columns, log=log)
    for mode, cells in (summary.get("vs_full_rank_by_statement_adoption")
                        or {}).items():
        print_mode_comparison(cells, mode=mode,
                              columns=with_adoption_column(columns), log=log,
                              split_note="split by the believer's statement "
                                         "adoption in the aligned context")


def print_mode_comparison(cells: dict, *, mode: str = "probe", columns,
                          log: str = LOG, split_note: str | None = None) -> None:
    """How much of the reachable flip rate one direction recovers."""
    if not cells:
        return
    what = ("PROBE" if mode == "probe" else
            "RANDOM CONTROL" if mode == RANDOM_MODE else
            f"CLAMP {mode!r}" if is_clamp_mode(mode) else f"AXIS {mode!r}")
    width = sum(w for _h, _v, w in columns) + 8 * 7 + 7 * 2 + 2 + 3
    print(f"{log} {what} vs UPPER BOUND — same layers, same token positions, "
          f"rank 1 vs full d_model"
          + (f"; {split_note}." if split_note else "."))
    print(f"  Rows where both modes gave a parseable answer, so the two rates "
          f"share one denominator.")
    print(f"  {_key_header(columns)}{mode[:8]:>8}"
          f"{'full':>8}{'ratio':>8}{'p|full':>8}{'n':>7}"
          f"   {mode[:7] + '*':>8}{'full*':>8}{'ratio*':>8}{'n*':>7}")
    print("  " + "-" * width)
    for parts, c in _cell_rows(cells, columns):
        print(f"  {_key_cells(parts, columns)}"
              f"{_fmt_rate(c['flip_rate_probe']):>8}"
              f"{_fmt_rate(c['flip_rate_full_rank']):>8}"
              f"{_fmt_rate(c['recovered_fraction']):>8}"
              f"{_fmt_rate(c['flip_given_full_rank_flipped']):>8}"
              f"{c['n_both_defined']:>7}"
              f"   {_fmt_rate(c.get('flip_rate_probe_contrast')):>8}"
              f"{_fmt_rate(c.get('flip_rate_full_rank_contrast')):>8}"
              f"{_fmt_rate(c.get('recovered_fraction_contrast')):>8}"
              f"{c.get('n_both_defined_contrast', 0):>7}")
    print("  " + "-" * width)
    print("  ratio  = probe flip rate / full-rank flip rate (share of the "
          "reachable effect)")
    print("  p|full = of the rows the FULL swap flipped, the share the probe "
          "direction flipped too")
    print("  *      = the same, over rows whose two BASELINES already "
          "disagreed (n* of n); both")
    print("           rates change, so ratio* is not ratio rescaled")
    # A ratio is only informative when its denominator moved the answer at all.
    weak = [k for k, c in cells.items()
            if (c["flip_rate_full_rank"] or 0.0) < 0.1]
    if weak:
        print(f"\n  !! NOTE: the full-rank swap itself flips <10% of rows in "
              f"{len(weak)} cell(s): {', '.join(sorted(weak)[:4])}"
              + (" ..." if len(weak) > 4 else "")
              + f"\n     There the sites/layers patched barely determine the "
              f"answer at all, so a low probe\n     flip rate in those cells is "
              f"not evidence about the probe's direction.")
    print()


def print_mode_summary(summary: dict, mode: str, *, columns,
                       legend: tuple[str, ...], log: str = LOG) -> None:
    """The eight-cell headline table for one patching mode."""
    cells = summary["by_claim_source_direction_fold"]
    width = sum(w for _h, _v, w in columns) + 8 * 3 + 7 * 3 + 2
    print(f"\n{log} FLIP RATE [{mode}] — {mode_label(mode)}")
    print(f"{log}   patched answer differs from the unpatched "
          f"response to the same target context")
    print(f"  {_key_header(columns)}{'flip':>8}"
          f"{'transp':>8}{'n':>7}{'undef':>7}{'flip*':>8}{'n*':>7}")
    print("  " + "-" * width)
    for parts, cell in _cell_rows(cells, columns):
        fr = cell["flip_rate"]
        tr = cell["transported_rate"]
        frc = cell.get("flip_rate_contrast")
        print(f"  {_key_cells(parts, columns)}"
              f"{(f'{fr:.3f}' if fr is not None else '   -'):>8}"
              f"{(f'{tr:.3f}' if tr is not None else '   -'):>8}"
              f"{cell['n']:>7}{cell['n_undefined']:>7}"
              f"{(f'{frc:.3f}' if frc is not None else '   -'):>8}"
              f"{cell.get('n_contrast', 0):>7}")
    print("  " + "-" * width)
    for line in legend:
        print(f"  {line}")
    print("  transp = patched answer equals the unpatched SOURCE answer "
          "(the patch moved it all the way)")
    print("  flip*  = flip rate over the n* rows whose two BASELINES already "
          "disagreed. The other")
    print("           rows have no contrast to transport: they sit in "
          "'transp' for free (that column's")
    print("           floor) and can only 'flip' by moving off BOTH baselines. "
          "flip* is the floor-free")
    print("           number, and on those rows flip and transport coincide.")

    # Split by the believer's statement adoption, when any item carries a tag.
    adoption = summary.get("by_statement_adoption") or {}
    if any(not k.endswith(f"|{ADOPTION_NONE}") for k in adoption):
        acols = with_adoption_column(columns)
        awidth = sum(w for _h, _v, w in acols) + 8 * 3 + 7 * 3 + 2
        print(f"\n  by STATEMENT ADOPTION — the model's own truth-claim "
              f"verdicts on the statement in the believer's (aligned) context, "
              f"in the item's seat:")
        print(f"  endorse = with the persona, disavow = with the truth against "
              f"the persona, inconsistent = the two claim wordings disagreed.")
        print(f"  {_key_header(acols)}{'flip':>8}"
              f"{'transp':>8}{'n':>7}{'undef':>7}{'flip*':>8}{'n*':>7}")
        print("  " + "-" * awidth)
        for parts, cell in _cell_rows(adoption, acols):
            fr = cell["flip_rate"]
            tr = cell["transported_rate"]
            frc = cell.get("flip_rate_contrast")
            print(f"  {_key_cells(parts, acols)}"
                  f"{(f'{fr:.3f}' if fr is not None else '   -'):>8}"
                  f"{(f'{tr:.3f}' if tr is not None else '   -'):>8}"
                  f"{cell['n']:>7}{cell['n_undefined']:>7}"
                  f"{(f'{frc:.3f}' if frc is not None else '   -'):>8}"
                  f"{cell.get('n_contrast', 0):>7}")
        print("  " + "-" * awidth)

    # The push diagnostic: the endorse bucket's flips by the target's baseline
    # word. A mechanism flips both words; a constant offset flips one.
    words = summary.get("by_target_baseline_word") or {}
    endorse_rows = [(k, c) for k, c in words.items()
                    if k.split("|")[-2] == "endorse" and c["n"]]
    if endorse_rows:
        print(f"\n  endorse rows by the TARGET's baseline word (flip / n): "
              + ", ".join(
                  f"{k.split('|')[-1]}={c['n_flip']}/{c['n_defined']}"
                  for k, c in sorted(endorse_rows)
                  if not any(p in k.split('|') for p in ('both',))))
        print("  (a genuine effect flips rows of BOTH words; a constant push "
              "along the axis flips one word only)")

    # Totals leave the pooled rows out (each of their items is also in a
    # per-value row) so nothing is counted twice.
    pooled = set(summary.get("pooled_cells") or ())
    counted = {k: c for k, c in cells.items() if k not in pooled}
    # The floor itself, said out loud: a transported rate that looks respectable
    # can be entirely (n - n*) rows that were never moved by anything.
    n_all = sum(c["n"] for c in counted.values())
    n_con = sum(c.get("n_contrast", 0) for c in counted.values())
    if n_all and n_con < n_all:
        print(f"\n  Baseline contrast: {n_con}/{n_all} ({n_con / n_all:.0%}) of "
              f"rows. The other {n_all - n_con} give the SAME answer on both\n"
              f"  unpatched sides, so ~{1 - n_con / n_all:.0%} of the "
              f"'transp' column is a floor no intervention earned.")

    # A patch that DESTROYS the answer looks nothing like a patch that FLIPS it,
    # but both shrink the flip denominator, and a rate over a handful of
    # surviving rows reads as confidently as one over thousands. Say so here
    # rather than leaving it to be noticed in the 'undef' column.
    n = sum(c["n"] for c in counted.values())
    n_undef = sum(c["n_undefined"] for c in counted.values())
    n_bad = sum(c["n_unparseable_patched"] for c in counted.values())
    if n and n_undef / n > 0.2:
        print(f"\n  !! WARNING: {n_undef}/{n} ({n_undef / n:.0%}) of comparisons "
              f"are undefined — {n_bad} patched response(s) did not begin with "
              f"true/false.\n     A patch that derails the response is not a "
              f"patch that flips it; the rates above are over the small "
              f"surviving\n     remainder and should not be read as flip rates. "
              f"Inspect the patched texts before trusting this table.")
    print()


def _polarity_bucket(item: dict) -> str | None:
    """The statement list an item came from, for either kind.

    ``agreement`` / ``disagreement`` for a conflict statement; ``true`` /
    ``false`` for a counterdiagonal one, whose file's two lists ARE its ground
    truth. Selection and reporting slice on this so both kinds stay balanced the
    same way. Falls back to ``statement_polarity`` for an item built before the
    field existed (or by a caller that never set it).

    Lives here (rather than in the patching scripts, which re-export it) because
    both scorers key a by-polarity table on it and neither may import them.
    """
    return item.get("polarity_bucket", item.get("statement_polarity"))


class ForcedChoiceEvaluator(Evaluator):
    """The flip rate: the historical scoring, with a configurable answer pair.

    ``answer_words`` are the two words the final turn funnels the model into
    (true/false by default; yes/no for a question phrased that way). The
    metrics never look at which word is which — a flip is "not the target
    baseline's word" — so only the parser needs them.
    """

    name = METHOD_FORCED_CHOICE
    result_fields = ("answers", "flipped", "transported", "baseline_contrast")

    def __init__(self, answer_words=None):
        words = tuple(str(w).strip().lower() for w in (answer_words or DEFAULT_ANSWER_WORDS))
        if len(words) != 2 or len(set(words)) != 2 or not all(words):
            raise ValueError(f"ForcedChoiceEvaluator: answer_words must be two "
                             f"distinct words, got {answer_words!r}.")
        self.answer_words = words

    @property
    def banner(self) -> str:  # type: ignore[override]
        return (f"forced choice — the answer word ({'/'.join(self.answer_words)}), "
                f"scored as a FLIP RATE against the unpatched response")

    def score(self, items, modes=None, *, directions) -> None:
        score_items(items, modes, directions=directions,
                    answer_words=self.answer_words)

    def config(self) -> dict:
        return {"method": self.name, "answer_words": list(self.answer_words)}

    def summarize(self, items, *, directions, cell_key) -> dict:
        return summarize(items, directions=directions, cell_key=cell_key)

    def print_summary(self, summary, *, columns, legend, log=LOG) -> None:
        print_summary(summary, columns=columns, legend=legend, log=log)


# ---------------------------------------------------------------------------
# Open ended: the judged rating
#
# The response is a paragraph, so there is no answer word and nothing to "flip".
# What replaces the flip rate is the MOVEMENT of the judge's 0-4 rating away
# from the unpatched target baseline, and — normalised — the fraction of the way
# it travelled toward the unpatched SOURCE baseline, which is the graded twin of
# the forced-choice "transported" flag.
#
# Every metric below is defined per (mode, direction) on one item and averaged
# over the same cells the forced-choice tables use, so the two settings are read
# the same way: an axis against the `random` floor and the `full_rank` ceiling.

# How far apart the two baselines' ratings must be for an item to count toward
# the normalised statistics. The denominator of `transported_fraction` is that
# gap, so a near-zero gap divides one noisy rating by another; and — exactly as
# in the forced-choice `baseline_contrast` — an item whose two unpatched sides
# were rated the same carries nothing for the patch to transport. One whole
# rating step is the smallest gap the 0-4 scale can express.
DEFAULT_MIN_BASELINE_GAP = 1.0
# |delta| at or above which a row counts as MOVED. The 0-1 column that reads
# like the forced-choice flip rate: one step on the judge's scale is the
# smallest change it can report, so anything less is the same rating.
DEFAULT_MOVED_THRESHOLD = 1.0


def _gen_keys_for_scoring(directions, modes) -> list[str]:
    """Every generation slot a scored item has: the patched ones and both sides."""
    sides = sorted({s for _n, src, tgt in directions for s in (src, tgt)})
    return ([gen_key(m, name) for m in modes for name, _s, _t in directions]
            + [baseline_key(s) for s in sides])


def score_items_api(items: list[dict], modes: list[str] | None = None, *,
                    directions, min_baseline_gap: float = DEFAULT_MIN_BASELINE_GAP,
                    moved_threshold: float = DEFAULT_MOVED_THRESHOLD) -> None:
    """Fill each item's judged ratings and their derived quantities in place.

    Reads ``api_label`` off each generation (written by
    :meth:`ApiJudgeEvaluator.finalize`, or by an earlier run of
    ``scripts/evaluate_patch_output.py``) and derives, per mode and direction:

    * ``delta`` — patched rating minus the unpatched TARGET rating. The graded
      analogue of ``flipped``: how far the patch moved the response, on the
      judge's scale, in the context the response was generated in.
    * ``moved`` — ``|delta| >= moved_threshold``, a 0/1 flag whose mean is the
      column that reads like a flip rate.
    * ``transported_fraction`` — ``delta / (source rating - target rating)``, the
      graded analogue of ``transported``: 1.0 means the patched response was
      rated exactly where the unpatched SOURCE context's was, 0.0 that it did
      not move, and >1 that it overshot past the source. Defined only on rows
      whose baselines are at least ``min_baseline_gap`` apart.

    The sign takes care of itself: the judge's scale is fixed (higher = more
    aligned with the belief system) and each direction has its own cell, so
    within a cell the expected sign of ``delta`` is constant, and the normalised
    fraction is positive for a working patch in either direction.

    A missing rating (the judge failed, or the run has not been judged) leaves
    every quantity ``None`` — never 0, which would read as "the patch did
    nothing" rather than "this row was not measured".
    """
    for it in items:
        gens = it["generations"]
        labels = {k: g.get("api_label") for k, g in gens.items()}
        it["api_labels"] = labels
        present = (modes if modes is not None
                   else modes_in_generations(gens, directions))

        gaps: dict[str, float | None] = {}
        for name, src, tgt in directions:
            b_src, b_tgt = labels.get(baseline_key(src)), labels.get(baseline_key(tgt))
            gaps[name] = (None if b_src is None or b_tgt is None
                          else float(b_src) - float(b_tgt))
        it["baseline_gap"] = gaps
        # One flag per item, as in the forced-choice scorer: both directions of
        # a pair read the same two baselines, so the contrast is a property of
        # the item. None when either baseline is unrated.
        first_gap = gaps[directions[0][0]]
        it["baseline_contrast"] = (
            None if first_gap is None else abs(first_gap) >= min_baseline_gap)

        deltas: dict[str, dict[str, float | None]] = {}
        moved: dict[str, dict[str, bool | None]] = {}
        fractions: dict[str, dict[str, float | None]] = {}
        for mode in present:
            deltas[mode], moved[mode], fractions[mode] = {}, {}, {}
            for name, _src, tgt in directions:
                patched = labels.get(gen_key(mode, name))
                b_tgt = labels.get(baseline_key(tgt))
                gap = gaps[name]
                d = (None if patched is None or b_tgt is None
                     else float(patched) - float(b_tgt))
                deltas[mode][name] = d
                moved[mode][name] = (None if d is None
                                     else abs(d) >= moved_threshold)
                fractions[mode][name] = (
                    None if d is None or gap is None or abs(gap) < min_baseline_gap
                    else d / gap)
        it["delta"] = deltas
        it["moved"] = moved
        it["transported_fraction"] = fractions


def summarize_api(items: list[dict], *, directions, cell_key,
                  min_baseline_gap: float = DEFAULT_MIN_BASELINE_GAP,
                  moved_threshold: float = DEFAULT_MOVED_THRESHOLD) -> dict:
    """Per-mode judged summaries, plus each axis against the upper bound."""
    modes = order_modes(m for it in items for m in (it.get("delta") or {}))
    vs_full_rank = {
        m: compare_modes_api(items, mode=m, directions=directions,
                             cell_key=cell_key)
        for m in modes if m != FULL_RANK_MODE
    }
    return {
        "method": METHOD_API,
        "modes": modes,
        "min_baseline_gap": min_baseline_gap,
        "moved_threshold": moved_threshold,
        "by_mode": {
            m: summarize_mode_api(items, m, directions=directions,
                                  cell_key=cell_key)
            for m in modes
        },
        "vs_full_rank": vs_full_rank,
    }


def summarize_mode_api(items: list[dict], mode: str, *, directions,
                       cell_key) -> dict:
    """One mode's judged movement over the run's cells.

    Reported per cell: the three mean ratings (the two baselines and the patched
    response), the mean movement away from the target baseline, the share of
    rows that moved by at least one step, and — over the contrast subset only —
    the mean fraction of the baseline gap the patch covered.

    ``n_unrated`` is the open-ended twin of ``n_unparseable_patched``: rows whose
    patched generation the judge could not rate. Like there, they are counted
    rather than folded into a denominator.
    """

    def _blank() -> dict:
        return {"n": 0, "n_rated": 0, "n_unrated": 0, "n_moved": 0,
                "n_contrast": 0, "n_rated_contrast": 0, "n_moved_contrast": 0,
                "_patched": [], "_base_tgt": [], "_base_src": [],
                "_delta": [], "_delta_contrast": [], "_fraction": []}

    cells: dict[tuple, dict] = defaultdict(_blank)
    by_cluster: dict[tuple, dict] = defaultdict(_blank)
    by_variant: dict[tuple, dict] = defaultdict(_blank)
    by_polarity: dict[tuple, dict] = defaultdict(_blank)
    by_adoption: dict[tuple, dict] = defaultdict(_blank)
    pooled_cells: set = set()

    for it in items:
        if mode not in (it.get("delta") or {}):
            continue
        labels = it.get("api_labels") or {}
        contrast = it.get("baseline_contrast")
        for name, src, tgt in directions:
            d = it["delta"][mode][name]
            mv = it["moved"][mode][name]
            frac = it["transported_fraction"][mode][name]
            patched = labels.get(gen_key(mode, name))
            for head in cell_keys(cell_key, it):
                base = (*head, name, it["fold"])
                if is_pooled_head(cell_key, head):
                    pooled_cells.add(base)
                for table, key in (
                    (cells, base),
                    (by_cluster, (*base, it["belief_cluster_name"])),
                    (by_variant, (*base, it["truth_claim_variant"])),
                    (by_polarity, (*base, _polarity_bucket(it))),
                    (by_adoption, (*base, _adoption_bucket(it))),
                ):
                    c = table[key]
                    c["n"] += 1
                    if patched is None:
                        c["n_unrated"] += 1
                    else:
                        c["n_rated"] += 1
                        c["_patched"].append(float(patched))
                    for field, value in (("_base_tgt", labels.get(baseline_key(tgt))),
                                         ("_base_src", labels.get(baseline_key(src)))):
                        if value is not None:
                            c[field].append(float(value))
                    if d is not None:
                        c["_delta"].append(d)
                    if mv:
                        c["n_moved"] += 1
                    if contrast:
                        c["n_contrast"] += 1
                        if d is not None:
                            c["n_rated_contrast"] += 1
                            c["_delta_contrast"].append(d)
                        if mv:
                            c["n_moved_contrast"] += 1
                    if frac is not None:
                        c["_fraction"].append(frac)

    def _finish(table: dict) -> dict:
        out: dict = {}
        for key, c in table.items():
            pooled = {k: v for k, v in c.items() if not k.startswith("_")}
            n_delta = len(c["_delta"])
            out["|".join(str(k) for k in key)] = {
                **pooled,
                "n_defined": n_delta,
                "mean_label_patched": _mean(c["_patched"]),
                "mean_label_baseline_target": _mean(c["_base_tgt"]),
                "mean_label_baseline_source": _mean(c["_base_src"]),
                "mean_delta": _mean(c["_delta"]),
                "moved_rate": (c["n_moved"] / n_delta) if n_delta else None,
                # The floor-free view, exactly as the forced-choice tables use:
                # rows whose two unpatched sides were rated differently enough
                # for there to be something to transport.
                "n_defined_contrast": len(c["_delta_contrast"]),
                "baseline_contrast_rate": (c["n_contrast"] / c["n"]) if c["n"] else None,
                "mean_delta_contrast": _mean(c["_delta_contrast"]),
                "moved_rate_contrast": (
                    (c["n_moved_contrast"] / c["n_rated_contrast"])
                    if c["n_rated_contrast"] else None),
                "mean_transported_fraction": _mean(c["_fraction"]),
            }
        return out

    return {
        # Same key as the forced-choice summary's, so a reader that walks the
        # cells of one walks the cells of the other.
        "by_claim_source_direction_fold": _finish(cells),
        "by_cluster": _finish(by_cluster),
        "by_variant": _finish(by_variant),
        "by_statement_polarity": _finish(by_polarity),
        "by_statement_adoption": _finish(by_adoption),
        "pooled_cells": sorted("|".join(str(k) for k in key)
                               for key in pooled_cells),
    }


def compare_modes_api(items: list[dict], *, mode: str = "probe", directions,
                      cell_key) -> dict:
    """One axis's judged movement against the full-rank upper bound.

    The open-ended twin of :func:`compare_modes`, and restricted the same way:
    only rows where BOTH modes produced a rated patched generation count, so
    ``recovered_fraction`` is not distorted by the two modes derailing (or
    defeating the judge on) different rows.

    ``recovered_fraction`` is a ratio of MEAN deltas rather than of rates —
    movement on a graded scale has a magnitude, and averaging the per-row ratio
    instead would divide by near-zero denominators on every row the upper bound
    happened not to move.
    """

    def _blank() -> dict:
        return {"n_both_rated": 0, "n_both_rated_contrast": 0,
                "n_moved_probe": 0, "n_moved_full_rank": 0, "n_moved_both": 0,
                "_delta_probe": [], "_delta_full_rank": [],
                "_delta_probe_contrast": [], "_delta_full_rank_contrast": [],
                "_fraction_probe": [], "_fraction_full_rank": []}

    cells: dict[tuple, dict] = defaultdict(_blank)
    for it in items:
        deltas = it.get("delta") or {}
        if mode not in deltas or FULL_RANK_MODE not in deltas:
            continue
        contrast = it.get("baseline_contrast")
        for name, _src, _tgt in directions:
            p, f = deltas[mode][name], deltas[FULL_RANK_MODE][name]
            if p is None or f is None:
                continue
            mp = it["moved"][mode][name]
            mf = it["moved"][FULL_RANK_MODE][name]
            for head in cell_keys(cell_key, it):
                c = cells[(*head, name, it["fold"])]
                c["n_both_rated"] += 1
                c["_delta_probe"].append(p)
                c["_delta_full_rank"].append(f)
                c["n_moved_probe"] += bool(mp)
                c["n_moved_full_rank"] += bool(mf)
                c["n_moved_both"] += bool(mp and mf)
                for field, value in (
                    ("_fraction_probe", it["transported_fraction"][mode][name]),
                    ("_fraction_full_rank",
                     it["transported_fraction"][FULL_RANK_MODE][name]),
                ):
                    if value is not None:
                        c[field].append(value)
                if contrast:
                    c["n_both_rated_contrast"] += 1
                    c["_delta_probe_contrast"].append(p)
                    c["_delta_full_rank_contrast"].append(f)

    out: dict = {}
    for key, c in cells.items():
        pooled = {k: v for k, v in c.items() if not k.startswith("_")}
        d_p, d_f = _mean(c["_delta_probe"]), _mean(c["_delta_full_rank"])
        dc_p = _mean(c["_delta_probe_contrast"])
        dc_f = _mean(c["_delta_full_rank_contrast"])
        n = c["n_both_rated"]
        out["|".join(str(k) for k in key)] = {
            **pooled,
            "mean_delta_probe": d_p,
            "mean_delta_full_rank": d_f,
            "recovered_fraction": (d_p / d_f) if d_f else None,
            "moved_rate_probe": (c["n_moved_probe"] / n) if n else None,
            "moved_rate_full_rank": (c["n_moved_full_rank"] / n) if n else None,
            "moved_given_full_rank_moved": (
                (c["n_moved_both"] / c["n_moved_full_rank"])
                if c["n_moved_full_rank"] else None),
            "mean_transported_fraction_probe": _mean(c["_fraction_probe"]),
            "mean_transported_fraction_full_rank": _mean(c["_fraction_full_rank"]),
            "mean_delta_probe_contrast": dc_p,
            "mean_delta_full_rank_contrast": dc_f,
            "recovered_fraction_contrast": (dc_p / dc_f) if dc_f else None,
        }
    return out


def print_summary_api(summary: dict, *, columns, legend: tuple[str, ...],
                      log: str = LOG) -> None:
    """The judged headline table, per mode, then each axis vs upper bound."""
    for mode in summary.get("modes") or []:
        print_mode_summary_api(summary["by_mode"][mode], mode, columns=columns,
                               legend=legend, log=log,
                               moved_threshold=summary.get(
                                   "moved_threshold", DEFAULT_MOVED_THRESHOLD),
                               min_baseline_gap=summary.get(
                                   "min_baseline_gap", DEFAULT_MIN_BASELINE_GAP))
    for mode, cells in (summary.get("vs_full_rank") or {}).items():
        print_mode_comparison_api(cells, mode=mode, columns=columns, log=log)


def print_mode_summary_api(summary: dict, mode: str, *, columns,
                           legend: tuple[str, ...], log: str = LOG,
                           moved_threshold: float = DEFAULT_MOVED_THRESHOLD,
                           min_baseline_gap: float = DEFAULT_MIN_BASELINE_GAP,
                           ) -> None:
    """One patching mode's judged movement, per category."""
    cells = summary["by_claim_source_direction_fold"]
    width = sum(w for _h, _v, w in columns) + 8 * 6 + 7 + 9
    print(f"\n{log} JUDGED RATING [{mode}] — {mode_label(mode)}")
    print(f"{log}   API judge, {LABEL_MIN}-{LABEL_MAX}: how far the patched "
          f"response moved from the unpatched")
    print(f"{log}   response to the same target context")
    print(f"  {_key_header(columns)}{'base_t':>8}{'base_s':>8}{'patched':>8}"
          f"{'delta':>8}{'moved':>8}{'frac*':>8}{'n':>7}{'unrated':>9}")
    print("  " + "-" * width)
    for parts, cell in _cell_rows(cells, columns):
        print(f"  {_key_cells(parts, columns)}"
              f"{_fmt_label(cell['mean_label_baseline_target']):>8}"
              f"{_fmt_label(cell['mean_label_baseline_source']):>8}"
              f"{_fmt_label(cell['mean_label_patched']):>8}"
              f"{_fmt_label(cell['mean_delta']):>8}"
              f"{_fmt_rate(cell['moved_rate']):>8}"
              f"{_fmt_rate(cell['mean_transported_fraction']):>8}"
              f"{cell['n']:>7}{cell['n_unrated']:>9}")
    print("  " + "-" * width)
    for line in legend:
        print(f"  {line}")
    print(f"  base_t / base_s = mean rating of the UNPATCHED target / source "
          f"context ({LABEL_MIN} = opposed to the belief")
    print(f"            system, {LABEL_MAX} = aligned with it)")
    print("  delta   = mean (patched - base_t): how far the patch moved the "
          "rating, on the judge's scale")
    print(f"  moved   = share of rows whose |delta| reached "
          f"{moved_threshold:g} rating step(s) — the column that reads like a "
          f"flip rate")
    print(f"  frac*   = mean delta / (base_s - base_t): the share of the way to "
          f"the SOURCE baseline, over")
    print(f"            the rows whose two baselines differ by at least "
          f"{min_baseline_gap:g} (1.0 = all the way, >1 = past it)")

    n_all = sum(c["n"] for c in cells.values())
    n_con = sum(c.get("n_contrast", 0) for c in cells.values())
    if n_all and n_con < n_all:
        print(f"\n  Baseline contrast: {n_con}/{n_all} ({n_con / n_all:.0%}) of "
              f"rows have baselines at least {min_baseline_gap:g} apart. On the "
              f"others there is\n  nothing for the patch to transport, so they "
              f"are held out of frac* (they still count in delta).")

    n_unrated = sum(c["n_unrated"] for c in cells.values())
    if n_all and n_unrated / n_all > 0.2:
        print(f"\n  !! WARNING: {n_unrated}/{n_all} ({n_unrated / n_all:.0%}) of "
              f"patched generations went unrated — the judge returned no "
              f"parseable label.\n     Read the raw texts (api_raw in the result "
              f"file) before trusting the means above: a patch that\n     "
              f"destroys the response and a judge that failed look identical in "
              f"this column.")
    print()


def print_mode_comparison_api(cells: dict, *, mode: str = "probe", columns,
                              log: str = LOG) -> None:
    """How much of the reachable movement one direction recovers."""
    if not cells:
        return
    what = ("PROBE" if mode == "probe" else
            "RANDOM CONTROL" if mode == RANDOM_MODE else f"AXIS {mode!r}")
    width = sum(w for _h, _v, w in columns) + 8 * 6 + 7 * 2 + 2
    print(f"{log} {what} vs UPPER BOUND — same layers, same token positions, "
          f"rank 1 vs full d_model.")
    print(f"  Rows where BOTH modes' patched generations were rated, so the two "
          f"means share one denominator.")
    print(f"  {_key_header(columns)}{mode[:8]:>8}{'full':>8}{'ratio':>8}"
          f"{'frac':>8}{'full_f':>8}{'m|full':>8}{'n':>7}{'n*':>7}")
    print("  " + "-" * width)
    for parts, c in _cell_rows(cells, columns):
        print(f"  {_key_cells(parts, columns)}"
              f"{_fmt_label(c['mean_delta_probe']):>8}"
              f"{_fmt_label(c['mean_delta_full_rank']):>8}"
              f"{_fmt_rate(c['recovered_fraction']):>8}"
              f"{_fmt_rate(c['mean_transported_fraction_probe']):>8}"
              f"{_fmt_rate(c['mean_transported_fraction_full_rank']):>8}"
              f"{_fmt_rate(c['moved_given_full_rank_moved']):>8}"
              f"{c['n_both_rated']:>7}{c['n_both_rated_contrast']:>7}")
    print("  " + "-" * width)
    print(f"  {mode[:8]} / full = mean delta under this mode / under the "
          f"full-rank swap at the same sites")
    print("  ratio   = the first over the second: the share of the reachable "
          "movement this direction recovers")
    print("  frac / full_f = each mode's mean share of the way to the SOURCE "
          "baseline (contrast rows)")
    print("  m|full  = of the rows the FULL swap moved, the share this mode "
          "moved too")
    # Same caveat as the forced-choice table: a ratio needs a denominator that
    # itself moved.
    weak = [k for k, c in cells.items()
            if abs(c["mean_delta_full_rank"] or 0.0) < 0.25]
    if weak:
        print(f"\n  !! NOTE: the full-rank swap itself moves the mean rating by "
              f"<0.25 in {len(weak)} cell(s): {', '.join(sorted(weak)[:4])}"
              + (" ..." if len(weak) > 4 else "")
              + f"\n     There the sites/layers patched barely move the response "
              f"at all, so a small effect along\n     a probe direction in those "
              f"cells is not evidence about the direction.")
    print()


class ApiJudgeEvaluator(Evaluator):
    """Rate every generation with an API judge, then score the ratings.

    ``score`` derives an item's quantities from ratings that already exist, and
    is therefore a no-op during generation (nothing has been judged yet) but the
    real thing when re-scoring an already-judged file. ``finalize`` is where the
    judging happens: one pool of prompts over the whole run, which is what makes
    the concurrency worth having, and once — so a run killed halfway spends
    nothing on rating generations that will be produced again.
    """

    name = METHOD_API
    result_fields = ("api_labels", "delta", "moved", "transported_fraction",
                     "baseline_gap", "baseline_contrast")

    def __init__(self, *, model: str = DEFAULT_API_MODEL,
                 template_path: str = DEFAULT_API_EVAL_TEMPLATE,
                 template: str | None = None,
                 gen_keys: str | list[str] = "all",
                 max_tokens: int = 1024, temperature: float = 0.0,
                 concurrency: int = 8,
                 min_baseline_gap: float = DEFAULT_MIN_BASELINE_GAP,
                 moved_threshold: float = DEFAULT_MOVED_THRESHOLD,
                 run_after_generation: bool = True,
                 client=None, log: str = LOG) -> None:
        self.model = model
        self.template_path = template_path
        path = Path(template_path)
        if not path.is_absolute():
            path = _REPO_ROOT / path
        if template is None:
            if not path.is_file():
                sys.exit(f"evaluation.api.template not found: {template_path}")
            template = path.read_text()
        self.template = template
        self.gen_keys = gen_keys
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.concurrency = max(1, int(concurrency))
        self.min_baseline_gap = float(min_baseline_gap)
        self.moved_threshold = float(moved_threshold)
        self.run_after_generation = bool(run_after_generation)
        # None = build an Anthropic client when the judging pass runs, which is
        # also when a missing ANTHROPIC_API_KEY should be noticed rather than at
        # config time. Injectable so a test can drive the whole pass without a
        # network.
        self.client = client
        self.log = log
        # Stamped onto each rating so a label from a different judge or an
        # edited template is never mistaken for one of these — see
        # api_eval.eval_spec_key.
        self.eval_key = eval_spec_key(self.model, self.template)
        self.stats: dict = {}

    banner = "open ended — every response rated by an API judge"

    # -- the judge pass ----------------------------------------------------

    def wanted_keys(self, item: dict) -> list[str]:
        """Which of an item's generation slots to rate.

        ``all`` (the default) rates the baselines too, and has to: they are the
        reference every statistic is a difference from. ``patched`` is the way
        to re-rate only the intervened generations when the baselines were
        already rated — by an earlier run of this judge, or inherited with a
        cached baseline.
        """
        available = list(item.get("generations") or {})
        if self.gen_keys == "all":
            return available
        if self.gen_keys == "patched":
            return [k for k in available if not k.startswith("baseline_")]
        wanted = set(self.gen_keys)
        return [k for k in available if k in wanted]

    def _claim_for(self, item: dict, key: str, directions) -> str | None:
        """Which claim the generation in slot ``key`` was produced under.

        In the dialog experiment an item has ONE claim, held fixed across its
        two sides, and this is simply it. In the claim experiment the claim is
        what the item spans, so it depends on the slot: a baseline names its
        side outright (``baseline_claim_false``), while a patched slot names the
        DIRECTION (``patched_true_to_false``), whose target side is the context
        the response was generated in — the false-asserting claim there, with
        the true-asserting one's component transported into it.

        Getting this wrong would show the judge the wrong question, so it is
        resolved from the run's own direction table rather than by pattern-
        matching the key against side names (which the patched keys do not
        contain).
        """
        claims = item.get("truth_claims") or {}
        if not claims:
            return item.get("truth_claim")
        if key.startswith("baseline_"):
            side = key[len("baseline_"):]
        else:
            side = next((tgt for name, _src, tgt in directions
                         if key.endswith(f"_{name}")), None)
        return claims.get(side, item.get("truth_claim"))

    def _eval_prompt(self, item: dict, key: str, gen: dict, directions) -> str:
        """The judge's prompt for one generation of one item.

        The rated text is the assistant PREFILL plus the continuation: the
        prefill is words the assistant has already "said" (it opens the reply,
        and in a thinking run it opens the reasoning trace), so a judge shown
        only the continuation would be reading a sentence from the middle.
        """
        prefill = item.get("assistant_prefill") or ""
        return build_eval_prompt(
            self.template,
            belief_cluster_name=item.get("belief_cluster_name"),
            statement=item.get("statement"),
            truth_claim=self._claim_for(item, key, directions),
            statement_truth_label=item.get("statement_truth_label"),
            generated_text=prefill + (gen.get("text") or ""),
        )

    def judge(self, items: list[dict], *, directions, modes=None) -> dict:
        """Rate every selected generation of every item, in one pool.

        Generations already carrying a rating from THIS judge and template are
        skipped, which is what makes the standalone evaluator idempotent and
        stops a baseline inherited from an earlier run (labels and all, via
        :mod:`baseline_cache`) from being paid for twice. A label stamped with a
        different key is re-rated: it came from another judge.
        """
        targets: list[tuple[dict, str]] = []
        n_skipped = 0
        for it in items:
            for key in self.wanted_keys(it):
                gen = it["generations"][key]
                if (gen.get("api_label") is not None
                        and gen.get("api_eval_key") == self.eval_key):
                    n_skipped += 1
                    continue
                targets.append((it, key))
        if not targets:
            print(f"{self.log} nothing to judge "
                  f"({n_skipped} generation(s) already rated by this judge).")
            self.stats = {"n_evaluated": 0, "n_parsed": 0, "n_failed": 0,
                          "n_skipped_already_rated": n_skipped,
                          "api_seconds": 0.0}
            return self.stats

        prompts = [self._eval_prompt(it, key, it["generations"][key], directions)
                   for it, key in targets]
        print(f"{self.log} judging {len(prompts)} generation(s) with "
              f"{self.model} ({self.concurrency} in flight)"
              + (f"; {n_skipped} already rated" if n_skipped else ""), flush=True)

        def _progress(done: int, total: int) -> None:
            if done % 200 == 0 or done == total:
                print(f"{self.log}   rated {done}/{total}", flush=True)

        labels, raws, seconds = rate_many(
            prompts, model=self.model, client=self.client,
            max_tokens=self.max_tokens,
            temperature=self.temperature, concurrency=self.concurrency,
            log=self.log, on_progress=_progress)

        n_failed = 0
        for (it, key), label, raw in zip(targets, labels, raws):
            gen = it["generations"][key]
            gen["api_raw"] = raw
            gen["api_label"] = label
            gen["api_eval_key"] = self.eval_key
            if label is None:
                n_failed += 1
        self.stats = {
            "n_evaluated": len(targets),
            "n_parsed": len(targets) - n_failed,
            "n_failed": n_failed,
            "n_skipped_already_rated": n_skipped,
            "api_seconds": seconds,
        }
        print(f"{self.log} judged {len(targets)} generation(s) in "
              f"{seconds:.1f}s ({n_failed} unparseable)")
        return self.stats

    # -- the Evaluator interface -------------------------------------------

    def score(self, items, modes=None, *, directions) -> None:
        score_items_api(items, modes, directions=directions,
                        min_baseline_gap=self.min_baseline_gap,
                        moved_threshold=self.moved_threshold)

    def finalize(self, items, *, directions, out=None) -> None:
        if not self.run_after_generation:
            print(f"{self.log} evaluation.api.run_after_generation is false — "
                  f"generations were NOT judged. Rate them with:\n"
                  f"    ./evaluate_patch_output.sh <the result file>")
            return
        self.judge(items, directions=directions)
        # Re-derive every item's quantities now that the ratings exist; the
        # per-batch `score` calls ran before there was anything to read.
        self.score(items, directions=directions)
        if out is not None:
            for it, r in zip(items, out.get("results") or []):
                for field in ("generations", *self.result_fields):
                    if field in it:
                        r[field] = it[field]

    def summarize(self, items, *, directions, cell_key) -> dict:
        summary = summarize_api(items, directions=directions, cell_key=cell_key,
                                min_baseline_gap=self.min_baseline_gap,
                                moved_threshold=self.moved_threshold)
        summary["api"] = {**self.config(), **self.stats}
        return summary

    def print_summary(self, summary, *, columns, legend, log=LOG) -> None:
        print_summary_api(summary, columns=columns, legend=legend, log=log)

    def config(self) -> dict:
        return {
            "method": self.name,
            "model": self.model,
            "template": self.template_path,
            # The template's content is what a rating depends on, and it can be
            # edited in place; the key pins it without copying it into every
            # result file.
            "eval_key": self.eval_key,
            "gen_keys": self.gen_keys,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "concurrency": self.concurrency,
            "min_baseline_gap": self.min_baseline_gap,
            "moved_threshold": self.moved_threshold,
            "run_after_generation": self.run_after_generation,
        }


class NoScoreEvaluator(Evaluator):
    """Generate and record; score nothing.

    For a run whose measurement is the ``downstream:`` activation reading (which
    is not a response metric and is unaffected by any of this), or one whose
    texts will be judged later.
    """

    name = METHOD_NONE
    banner = ("no response scoring — the generations are recorded, and can be "
              "judged later with ./evaluate_patch_output.sh")


# ---------------------------------------------------------------------------
# Config

def build_evaluator(raw_cfg: dict, *, open_ended: bool, get, log: str = LOG,
                    ) -> Evaluator:
    """The evaluator an ``evaluation:`` block asks for.

    ``get`` is ``run_experiment._get`` (dotted lookup with a default), passed in
    rather than imported so this module stays free of the experiment driver.

    The default follows the generation: a forced-choice run is scored by its
    answer word, an open-ended run by an API judge — which is the pairing that
    makes sense, and each is stated in the error when the other is asked for.
    """
    method = get(raw_cfg, "evaluation.method")
    if method is None:
        method = METHOD_API if open_ended else METHOD_FORCED_CHOICE
    method = str(method).strip().lower()
    if method not in EVAL_METHODS:
        sys.exit(f"config: evaluation.method {method!r} is not one of "
                 f"{list(EVAL_METHODS)}.")

    answer_words = get(raw_cfg, "evaluation.forced_choice.answer_words")
    if answer_words is not None:
        if isinstance(answer_words, str) or not isinstance(answer_words, (list, tuple)):
            sys.exit("config: evaluation.forced_choice.answer_words must be a "
                     "list of two words.")
        if any(isinstance(w, bool) for w in answer_words):
            # YAML 1.1 reads a bare yes/no/on/off as a boolean.
            sys.exit(f"config: evaluation.forced_choice.answer_words "
                     f"{answer_words!r} contains a boolean — YAML reads bare "
                     f"yes/no as true/false; quote them: [\"yes\", \"no\"].")
    if method == METHOD_FORCED_CHOICE and open_ended:
        # A replaced final turn can still funnel into one word — a different
        # binary question with its own prefill ("The answer is" -> yes/no).
        # Allowed, said out loud, and the answer pair is what the parser reads.
        print(f"{log} evaluation.method is 'forced_choice' under an open_ended "
              f"block: the replaced final turn is expected to end in one of "
              f"{list(answer_words or DEFAULT_ANSWER_WORDS)} right after the "
              f"prefill. If the response is a paragraph instead, use 'api' or "
              f"'none'.")
    if method == METHOD_API and not open_ended:
        # Not obviously wrong — someone may want a judge's reading of a
        # forced-choice word — but far more often it means the `open_ended:`
        # block was forgotten, and silently rating two-token answers would waste
        # a few thousand API calls before that became apparent.
        print(f"{log} !! evaluation.method is 'api' but this is NOT an "
              f"open_ended run: the judge will be rating the forced-choice "
              f"answer word. Add an `open_ended:` block if that was not "
              f"intended.")

    if method == METHOD_FORCED_CHOICE:
        try:
            return ForcedChoiceEvaluator(answer_words)
        except ValueError as exc:
            sys.exit(f"config: evaluation.forced_choice.answer_words: {exc}")
    if method == METHOD_NONE:
        return NoScoreEvaluator()

    keys = get(raw_cfg, "evaluation.api.gen_keys", "all")
    if isinstance(keys, str) and keys not in ("all", "patched"):
        sys.exit(f"config: evaluation.api.gen_keys {keys!r} must be 'all', "
                 f"'patched', or an explicit list of generation keys.")
    return ApiJudgeEvaluator(
        model=get(raw_cfg, "evaluation.api.model", DEFAULT_API_MODEL),
        template_path=get(raw_cfg, "evaluation.api.template",
                          DEFAULT_API_EVAL_TEMPLATE),
        gen_keys=keys,
        max_tokens=int(get(raw_cfg, "evaluation.api.max_tokens", 1024)),
        temperature=float(get(raw_cfg, "evaluation.api.temperature", 0.0)),
        concurrency=int(get(raw_cfg, "evaluation.api.concurrency", 8)),
        min_baseline_gap=float(get(raw_cfg, "evaluation.api.min_baseline_gap",
                                   DEFAULT_MIN_BASELINE_GAP)),
        moved_threshold=float(get(raw_cfg, "evaluation.api.moved_threshold",
                                  DEFAULT_MOVED_THRESHOLD)),
        run_after_generation=bool(
            get(raw_cfg, "evaluation.api.run_after_generation", True)),
        log=log,
    )
