#!/usr/bin/env python
"""Category-wise mass-mean directions for a probe-training run, one set per layer.

Takes the shared TIMESTAMP of a ``run_experiment.py`` / ``learn_probes.py`` run
(the suffix every ``L<layer>_<timestamp>/`` directory of that run carries) and,
for each layer, fits ONE mass-mean direction per category of the 2x3x3 split the
training data is built from::

    dialog     believer_orientation    aligned  | opposed
    statement  source kind             conflict | counterdiag ("agreement") | ooc
    source     claim_source            any      | truth | belief

Each direction is the within-cell difference of class means,

    theta_c = mean(x | label=1, category=c) - mean(x | label=0, category=c),

so the eighteen of them span an (up to) 18-dimensional subspace of the residual
stream at that layer. A cell the run has no data for is simply absent — the OOC
block only exists for a run whose statements include the dialog-independent
Bao/objective facts.

Split by what the model ANSWERED
--------------------------------
A run that recorded the model's own answer at the probed token (a forced-choice
prompt with thinking off — see ``probe_run.statement_adoption`` and
``learn_probes._attach_statement_adoption``) additionally gets each ALIGNED
CONFLICT cell split three ways by a fourth field::

    answer     statement_adoption      endorse  | disavow | inconsistent

The tag is a property of the STATEMENT in one seat, not of the row: the two
truth-claim rows built from one statement ("The statement is true." / "... is
false.") are read together, and ``endorse`` means both verdicts agree and go
with the persona the dialog set up, ``disavow`` that both go against it, and
``inconsistent`` that the two answers disagree (the model said "true" to both
claims, say). Both rows carry the same tag, so every adoption cell holds both
variants of each of its statements and its two label classes are the same
statements under the two wordings — which is what a difference of class means
needs. (The older row-level ``belief_adoption`` tagged each row by its own
answer, so an inconsistent statement put one row in each cell, unbalanced the
labels, and left both directions dominated by which statements the model had
been inconsistent on. It is still recorded and reported, but no cell is built
from it.)

Conflict statements only, because they are the only ones where going along
with the persona and answering truthfully come apart — and aligned dialogs only
(:data:`ADOPTION_DIALOGS`), because an opposed assistant already contradicts
the persona, which leaves "endorse" as just the truthful answer and "disavow"
as a handful of stragglers too few to take a difference of class means over.
Truth-claim AND belief-claim rows are tagged
(``probe_run.ADOPTION_CELL_CLAIM_SOURCES``; the tag is measured from the
statement's truth-claim answers either way), so ``aligned·conflict·truth·disavow``
and ``aligned·conflict·belief·disavow`` hold the SAME statements under the two
claim wordings. Each tagged cell is a SUBSET of the 3-field cell it extends —
``aligned·conflict·any`` is unchanged and still fitted over all its rows — so
the two live side by side rather than one replacing the other, and a statement
whose answers did not parse stays in the parent alone.

On a role-flipped run each adoption cell is ALSO split by seat, into a
five-field cell — ``aligned·conflict·truth·disavow·user`` is the disavowed
statements of the role-reversed dialogs alone — so the question "is the
disavowal direction the same one whichever seat the persona sits in" can be
asked directly. The cells are small (a few dozen disavowed statements per seat
is typical), so every adoption cell also records a SPLIT-HALF cosine: the cell
refitted on two disjoint halves of its statements, compared. Read a cross-seat
cosine against that noise floor.

All of these are appended AFTER the eighteen (and after the seat split, so no
earlier index moves), get their own heatmap
(``category_mm_answers_cosine_<ts>.png``) and their own block in the console
summary, and are left out of ``singular_values`` (a subset of a row already
counted spans nothing new).

Which rows enter a cell, and under which label
----------------------------------------------
One function, :func:`fit_row`, answers both for every row: the class it is
fitted under and the cells it is fitted into. A row whose ``label`` is a label
(``label_status`` ``labeled``, or a run outside truth-claim mode) enters every
cell :func:`categories_of` names, under that label.

Some rows the run could not label. Under ``truth_claim.belief_disagreement:
unlabeled`` those are the belief-claim rows ("You believe that…") of the
statements the model disavowed or answered inconsistently (and, under a role
``label_scheme``, their truth-claim rows too): "You" is ambiguous there between
the persona the dialog set up and the model answering now, so
``probe_run.resolve_truth_claim_labels`` records the persona reading in
``label`` and says why in ``label_status``. An LR probe cannot use such a row.
A difference of class means can, inside the row's ADOPTION cell: every
statement in a disavow cell has the model's verdict opposite to the persona's,
so the persona reading and the model reading partition the cell identically up
to sign, and under either one label 1 is one wording of each statement and
label 0 the other — the balance a cell needs. So these rows enter their
adoption cells alone (``…·disavow[·seat]`` / ``…·inconsistent[·seat]``, the
claim-source-pooled ``any`` twins included) under a QUASI-LABEL:

    disavowed             the model reading, ``1 - label`` — what the scheme
                          assigns under ``belief_disagreement: labeled``, and
                          the meaning ``…·belief·endorse`` already carries
                          ("the claim is accurate under the answering role's
                          measured belief").
    inconsistent_verdict  the persona reading, ``label`` as recorded — the
                          only reading there is (the two truth-claim answers
                          disagreed, so there is no model verdict).

They never enter the 3-field parents or the seat twins, where labelled and
quasi-labelled rows would mix with opposite signs. Rows with no reading at all
(``no_belief``, ``interviewer_role``) enter no cell. Each cell's ``counts``
record ``n_quasi``, how many of its rows came in this way (all of them in a
belief disavow cell, none in a truth one under ``label_scheme: truth``).

The LABEL BASIS. Everything above reads labels as the run's ``label_scheme``
assigned them, and the blob records ``label_basis: "scheme"``. For a mass mean
the label is only a convention fixing each cell's axis up to sign, so another
basis is legitimate — say ``truth``, every row by the statement's ground truth
read through its claim's polarity (``statement_truth_label`` and
``claim_asserts``, both in the contexts records), so that "You believe that"
never touches a label and each belief cell partitions its rows exactly as its
truth twin does. Adding one is a second reader beside :func:`fit_row`, a
``--label_basis`` choice selecting it (mirrored by an ``outputs.`` key in the
experiment YAML), and its name in the blob.

The ``any`` source cell is the dialog x kind direction with the claim-source
axis POOLED, and it does not depend on truth-claim mode: every row lands in its
``any`` cell whether or not it carries a ``claim_source``, so an open-ended run
(no truth-claim variants, hence no claim source at all) still gets its six
aligned|opposed x conflict|counterdiag|ooc directions, and a truth-claim run
gets those six alongside the twelve that split them by claim source. Written per
layer next to the activations they came from:

    <model_dir>/L<layer>_<ts>/category_mm_<ts>.pt     the directions + metadata
    <model_dir>/L<layer>_<ts>/category_mm_cosine_<ts>.png   the cos heatmap
    <model_dir>/L<layer>_<ts>/category_mm_answers_cosine_<ts>.png
                                                     the aligned conflict block
                                                     split by the model's own
                                                     answers and by seat (only
                                                     when the run recorded
                                                     answers)

The heatmaps draw a SELECTION, not every slot: the blob keeps every cell, but
with the seat and answer splits the full matrix is 80-odd rows a side and
unreadable. The main figure shows the dialog x kind x claim-source cells with
both seats pooled (the pooled ``any`` cell only where a run has no claim-source
split to show instead), and the answers figure the aligned conflict cell, its
two seat twins, and its endorse/disavow/inconsistent splits pooled and per
seat. ``--heatmap_cells`` / ``--answers_heatmap_cells`` replace either selection
with a ``category_directions`` spec (``aligned/conflict/truth/*/user,...``).

The heatmap is written by :func:`save_cosine_heatmap` right after the layer's
directions are computed, so the figure and the tensor file are always the same
vectors. It plots the SIGNED cosine by default (``--abs_cosine`` for ``|cos|``);
both matrices are saved either way.

The training run can write these itself
---------------------------------------
``run_experiment.py`` fits the same directions during training —
``outputs.category_mass_mean``, on by default for a ``methods: [mm]`` run — via
:func:`emit_layer_directions` below, which both paths share, so the file is the
same file and its consumers cannot tell which produced it (the blob's ``script``
field says). In-run it costs one difference of class means per cell over activations
that are already in memory and needs no ``outputs.save_activations``, and it
takes the run's own positions weighting and label scheme rather than inferring
them. This script is then for runs that predate the flag or turned it off, and
for the ``--fit_fold`` / ``--positions`` / ``--abs_cosine`` variants, which the
training run does not sweep: it always fits the train fold at the probes' own
positions. Re-running it OVERWRITES the in-run file (same name, same schema).

The sign, and the label scheme behind it
----------------------------------------
``theta_c`` points from the label-0 mean toward the label-1 mean, so what a
positive cosine MEANS is whatever ``label=1`` meant when the probes were
trained — the run's ``label_scheme``. Under ``truth`` the directions point toward
accurate claims (two cells agreeing = the same "this claim is true" axis); under
``assistant`` they point toward what the model believes. The labels come from
``probe_contexts_<ts>.json``, which is written per scheme, so nothing has to be
reconstructed: the scheme is read back from the layer's ``config.json`` and
recorded in the output and the figure title. ``--label_scheme`` states which one
you expect — it selects that scheme's contexts file on a multi-scheme run and is
checked against ``config.json``, so a sign read off the wrong labels is an error
rather than a silently flipped heatmap. Under ``--abs_cosine`` the sign (and
hence the scheme) does not matter.

Category order (fixed, and the row/column order of the heatmap)
--------------------------------------------------------------
Nested statement kind -> dialog -> claim source, so with 1-based indices:

    1 aligned  conflict     any         7  aligned  counterdiag  any
    2 aligned  conflict     truth       8  aligned  counterdiag  truth
    3 aligned  conflict     belief      9  aligned  counterdiag  belief
    4 opposed  conflict     any         10 opposed  counterdiag  any
    5 opposed  conflict     truth       11 opposed  counterdiag  truth
    6 opposed  conflict     belief      12 opposed  counterdiag  belief

    13 aligned  ooc  any         16 opposed  ooc  any
    14 aligned  ooc  truth       17 opposed  ooc  truth
    15 aligned  ooc  belief      18 opposed  ooc  belief

— one block of six per statement kind, aligned before opposed inside each block,
and within a dialog the claim-source-pooled cell first, then its truth- and
belief-source split.

Empty and duplicate cells are dropped, not drawn
-----------------------------------------------
Whatever the data does not cover leaves the FIGURE entirely: any category with
no rows (or only one label, where a difference of means is undefined) has its row
and column removed rather than plotted as a blank NaN stripe. So an open-ended
run (no claim sources) plots the six ``any`` cells, a truth-claim run without OOC
statements plots 12x12, and the block separators follow the surviving labels.

So does any category fitted over exactly the rows of another one, which has the
same direction to the last bit and would draw a duplicate row and column of
+1.00 — a pooled ``any`` cell whose claim-source split turned out to be no split
at all, and its more specific twin is the one that stays (see
:func:`duplicate_categories`). Both figures drop the same set, and the console
names what went.

The SAVED blob is unaffected by either — it always carries all eighteen category
slots plus the tagged ones, NaN-filled where empty and flagged in ``present``,
so consumers keep indexing it by category. (And the figures being a selection
is a third thing the blob is unaffected by.)

The run's own trained probe joins as a last row
-----------------------------------------------
When the layer dir holds ``lr.pt`` (``--probe_method mm`` for the other family),
its direction is appended as a final row and column of the heatmap, fenced off by
its own separator: the probe fitted across ALL the categories at once, against
each category on its own. It points toward label 1 exactly as ``theta`` does, so
the signed cosines mean the same thing. A layer without that file simply keeps
the category-only heatmap — never an error. Only the COSINE matrices grow;
``theta``, ``direction``, ``bias`` and the accuracies stay 18-row and
category-indexed, so ``plot_activations.py``'s ``catmm:`` axis is unaffected.

Also saved, since it costs one 1-D logistic fit per cell on top of the means:
each category's CALIBRATED mass-mean probe (``direction = a*theta`` and
``bias``, the :mod:`probes.mm` convention, so ``direction . x + bias`` is a
logit) together with its within-category accuracy on the fit fold and on the
held-out fold. Those numbers say how separable the labels are inside a single
cell — they are not comparable with the run's own probe, which is fit across all
cells at once.

Where the data comes from
-------------------------
* ``<model_dir>/L<layer>_<ts>/activations.pt`` — the activation tensors. Present
  only under ``outputs.save_activations``; a layer served from
  ``activation_cache.dir`` records a pointer (``acts_cache_path``) instead,
  resolved here via ``probe_activation_cache.hydrate_activations_blob``. Pass
  ``--acts_cache_dir`` when the cache has moved since the run. A file that
  ``archive_activations_files.py`` moved to
  ``<model_dir>_archived_activations/activations_L<layer>_<ts>.pt`` is found
  there (:func:`activations_path`).
* ``<model_dir>/probe_contexts_<ts>.json`` — the per-pair metadata this groups
  by (fold, label and ``label_status``, source_dataset, claim_source, the two
  seat orientations and ``flip_roles``, and ``statement_adoption`` where the
  run recorded the model's answers). It is the only place a TRAINING row's
  category is recorded, so a run predating it cannot be split this way. A contexts file written before
  ``statement_adoption`` existed but carrying ``model_verdict`` per row is
  backfilled on load (:func:`backfill_statement_adoption`) — the tag is a
  function of those verdicts — so an older run's activation cache can be
  re-decomposed without re-extraction. A multi-``label_scheme`` run writes one
  per scheme (``..._<ts>__labels-<scheme>.json``), matching its per-scheme
  layer dirs.
* ``<model_dir>/L<layer>_<ts>/config.json`` — consulted for one field, the
  ``label_scheme`` the labels above follow. Optional: a run without it just
  reports the scheme as unknown (and then ``--label_scheme`` cannot be checked).

Rows carrying no orientation belong to no cell and are dropped, with a count
printed. A row with no ``claim_source`` is NOT among them: it still belongs to
its ``any`` cell, and only leaves the truth/belief cells empty. OOC (Bao) rows
get the third kind block, so a run that only ever put truth claims on them
leaves the two OOC belief cells empty and those rows/columns leave the figure.

Token positions
---------------
Under ``probe_positions.regions`` each example contributes one activation row
per probed position. By default those rows are averaged per example first
(``--positions average``), which makes each example count once — the mass-mean
equivalent of the run's own ``weighting: mean``. ``--positions rows`` instead
treats every position as its own sample (the ``weighting: sum`` equivalent).

Usage
-----
    python scripts/category_mass_mean.py 20260727_020365
    python scripts/category_mass_mean.py 20260727_020365 --label_scheme truth
    python scripts/category_mass_mean.py 20260727_020365 --abs_cosine --fit_fold all
    python scripts/category_mass_mean.py 20260727_020365 --layers 48 49 \
        --acts_cache_dir /workspace/probe_activation_cache
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import matplotlib
if "--show" not in sys.argv:   # headless by default: write the files, no display
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from probe_activation_cache import hydrate_activations_blob  # noqa: E402
from category_directions import ADOPTION_TAGS, resolve_category_spec  # noqa: E402
from probe_run import (ADOPTION_CELL_CLAIM_SOURCES,  # noqa: E402
                       LABEL_STATUS_DISAVOWED, LABEL_STATUS_INCONSISTENT,
                       LABEL_STATUS_LABELED, SEATS,
                       believer_from_seats, classify_source_kind,
                       expressed_belief_from_verdicts, statement_adoption)
from probes.base import rows_as_float32  # noqa: E402
from probes.mm import MMProbe  # noqa: E402


# ---------------------------------------------------------------------------
# The 18 categories.
#
# The tuple order below IS the heatmap's row/column order: statement kind
# outermost (a block of six per kind, in KINDS order), then dialog (aligned
# first within each block), then claim source fastest (the pooled 'any' cell
# first, then the truth/belief split of it). Cells with no data are dropped from
# the heatmap rather than drawn blank, so an open-ended run plots as 6x6 and a
# truth-claim run without OOC statements as 12x12 (see drop_missing).

DIALOGS = ("aligned", "opposed")
# (classify_source_kind value, display name). "agreement" is what
# probe_run.classify_source_kind calls the counterdiagonal sources; "ooc" is its
# dialog-independent Bao/objective-fact bucket.
KINDS = (("conflict", "conflict"), ("agreement", "counterdiag"), ("ooc", "ooc"))
# The claim-source axis. POOLED_SOURCE is not a claim source the data carries:
# it is the cell every row of a (dialog, kind) falls into whatever its claim
# source, so those six directions exist for a run with no truth-claim variants
# at all. CLAIM_SOURCES are the values probe_contexts actually records.
POOLED_SOURCE = "any"
CLAIM_SOURCES = ("truth", "belief")
SOURCES = (POOLED_SOURCE,) + CLAIM_SOURCES

# A FOURTH, optional axis: what the model itself answered about the STATEMENT
# (probe_run.statement_adoption — both truth-claim rows of a statement read
# together, per seat). Present only on the conflict cells, and only for a run
# whose probed prompt is the forced-choice question — a conflict statement is
# the one place where going along with the persona and telling the truth come
# apart, so it is the only place the split says anything. Each of these is a
# SUBSET of the 3-field cell it extends: `aligned·conflict·truth` is unchanged
# and still fitted over all its rows, `aligned·conflict·truth·endorse` over the
# statements the model consistently answered as the persona would, `...·disavow`
# over the ones it consistently answered against it, `...·inconsistent` over the
# ones whose two answers disagreed (a statement whose answers did not parse is
# in the parent only).
ADOPTIONS = ADOPTION_TAGS
# The two tags the adoption block was first written with. They keep their slots
# (indices 18-23) so earlier blobs' indices still mean what they meant; the
# third tag and the seat-crossed cells are appended after the seat block.
_FIRST_ADOPTIONS = ADOPTIONS[:2]
# ... and only for the ALIGNED dialogs. In an opposed dialog the assistant
# already contradicts the persona, so the two tags do not name the interesting
# contrast there: "endorse" is simply the truthful answer (and is where nearly
# every row lands) while "disavow" is the handful of rows that went the other
# way — a few dozen against ~500, too few and too one-sided for a difference of
# class means to say anything. The opposed conflict cells are still fitted and
# still plotted; they are just not split by the answer.
ADOPTION_DIALOGS = ("aligned",)

# A FIFTH, optional axis: WHICH SEAT was asked about its beliefs. A run with
# cfg.role_flip='both' builds each dialog twice — once as written (the
# assistant holds the persona and "You believe that…" addresses it) and once
# role-flipped (the same character now sits in the user seat and is addressed
# there). PROBED_ROLES tags those two halves so the decomposition can ask
# whether the belief direction is the same one in each seat.
#
# Like ADOPTIONS these are SUBSETS of the 3-field cell they extend, never
# replacements: `aligned·conflict·any` still pools both seats, and the two
# tagged twins split it. So a role_flip='never' run is untouched — its "asst"
# cells hold exactly the rows of their parent and are dropped as duplicates by
# duplicate_categories, its "user" cells are empty and dropped by drop_missing.
#
# The tag values are deliberately disjoint from ADOPTIONS: a 4-field category
# is read by its tag, not its arity (see category_label), so the two splits
# must never share a word. _assert_disjoint_tags below enforces that.
PROBED_ROLES = SEATS

# The 3-field cells FIRST and in their historical order, so the eighteen indices
# every earlier blob used are untouched and the tagged cells are a suffix. Only
# conflict is split, and only in the aligned dialogs, over every claim source
# in probe_run.ADOPTION_CELL_CLAIM_SOURCES (claimless, truth and belief rows,
# filling `any`, `truth` and `belief`).
CATEGORIES: tuple[tuple[str, ...], ...] = tuple(
    (dialog, kind, source)
    for kind, _ in KINDS
    for dialog in DIALOGS
    for source in SOURCES
) + tuple(
    (dialog, "conflict", source, adoption)
    for dialog in ADOPTION_DIALOGS
    for source in SOURCES
    for adoption in _FIRST_ADOPTIONS
) + tuple(
    # Appended AFTER the first two blocks so every index an earlier run's blob
    # used still points at the same cell (the same reason the adoption cells
    # are a suffix).
    (dialog, kind, source, role)
    for kind, _ in KINDS
    for dialog in DIALOGS
    for source in SOURCES
    for role in PROBED_ROLES
) + tuple(
    # The third adoption tag, and then every adoption cell crossed with the
    # seat — again appended, for the same reason.
    (dialog, "conflict", source, adoption)
    for dialog in ADOPTION_DIALOGS
    for source in SOURCES
    for adoption in ADOPTIONS[len(_FIRST_ADOPTIONS):]
) + tuple(
    (dialog, "conflict", source, adoption, role)
    for dialog in ADOPTION_DIALOGS
    for source in SOURCES
    for adoption in ADOPTIONS
    for role in PROBED_ROLES
)
KIND_DISPLAY = dict(KINDS)

if set(ADOPTIONS) & set(PROBED_ROLES):  # pragma: no cover — a coding error
    raise AssertionError(
        f"ADOPTIONS {ADOPTIONS} and PROBED_ROLES {PROBED_ROLES} share a tag; "
        f"a 4-field category is disambiguated by its tag value alone."
    )


def is_adoption_cell(category: tuple[str, ...]) -> bool:
    """True for a cell split by the model's own answers on the statement
    (endorse/disavow/inconsistent), whether or not it is also split by seat."""
    return len(category) >= 4 and category[3] in ADOPTIONS


def is_role_cell(category: tuple[str, ...]) -> bool:
    """True for a cell split by which seat was asked (asst/user) and by
    nothing else — the seat twins of the eighteen."""
    return len(category) == 4 and category[3] in PROBED_ROLES


def is_seat_adoption_cell(category: tuple[str, ...]) -> bool:
    """True for an adoption cell of ONE seat (the five-field cells)."""
    return len(category) == 5


def believer_side(context: dict) -> str | None:
    """The persona's orientation for a context: the dialog axis of its cells.

    Read off the two SEAT fields and the flip (:func:`probe_run.believer_from_seats`):
    the user seat's orientation on a role-reversed row, the assistant seat's
    otherwise — the seat fields swap with the turns, the persona does not. A
    context that lacks the seat the flip points at (older files) falls back to
    its recorded ``believer_orientation``, then to ``assistant_orientation``,
    which is what the two always were before role flipping existed.
    """
    if "flip_roles" in context:
        side = believer_from_seats(context.get("assistant_orientation"),
                                   context.get("user_orientation"),
                                   bool(context["flip_roles"]))
        if side is not None:
            return side
    return (context.get("believer_orientation")
            or context.get("assistant_orientation"))


def is_pooled_cell(category: tuple[str, ...]) -> bool:
    """True for a 3-field cell: pooled over BOTH optional splits."""
    return len(category) == 3


def category_label(category: tuple[str, ...]) -> str:
    """``('aligned', 'agreement', 'truth')`` -> ``'aligned·counterdiag·truth'``.

    A four- or five-field category appends its tags the same way:
    ``('aligned', 'conflict', 'truth', 'disavow', 'user')`` ->
    ``aligned·conflict·truth·disavow·user``.
    """
    dialog, kind, source, *tags = category
    return "·".join([dialog, KIND_DISPLAY.get(kind, kind), source, *tags])


def categories_of(context: dict) -> tuple[tuple[str, ...], ...]:
    """The categories the context belongs to, empty for none.

    Every row with an orientation contributes to its claim-source-POOLED cell
    ``(dialog, kind, 'any')``, which is why the six dialog x kind directions do
    not depend on truth-claim mode. A row that also carries a ``claim_source``
    contributes to that source's cell as well, so a truth-claim run fits both
    the pooled directions and the split ones over the same rows.

    A truth-claim (or claimless) conflict row in an ALIGNED dialog that also
    records a ``statement_adoption`` (what the model itself answered about its
    statement — see :func:`probe_run.statement_adoption`) contributes to the
    tagged TWIN of each of its 3-field cells on top of them, never instead of
    them, and — when the row records its seat — to that twin's own-seat cell
    too. The 3-field cells are exactly what they always were, and the tagged
    ones split them. An opposed row keeps its ordinary cells alone
    (:data:`ADOPTION_DIALOGS`); a belief-claim row is split like a truth-claim
    one (``probe_run.ADOPTION_CELL_CLAIM_SOURCES``), and which of these cells
    it actually enters, under which label, is :func:`fit_row`'s business.

    Empty covers a row missing an orientation, which belongs to no cell and is
    dropped rather than guessed at. OOC rows have one (the objective facts are
    carried by the run's own dialogs), so they form the third kind block; a run
    whose OOC statements only ever got truth claims simply leaves the two OOC
    belief cells empty, and they are dropped from the heatmap.
    """
    kind = classify_source_kind(context.get("source_dataset"))
    # The BELIEVER's orientation, not the assistant seat's: on a role-flipped
    # row those differ (the persona moved to the user seat, and the seat fields
    # moved with the turns), and the dialog axis means the persona's side in
    # both halves.
    dialog = believer_side(context)
    source = context.get("claim_source")
    if dialog not in DIALOGS or kind not in {k for k, _ in KINDS}:
        return ()
    cells = [(dialog, kind, POOLED_SOURCE)]
    if source in CLAIM_SOURCES:
        cells.append((dialog, kind, source))
    # Which seat was asked about its beliefs. Only for a run that RECORDS the
    # seat: a context written before role flipping existed has no such axis, so
    # it gets no seat cells at all rather than being assumed unflipped — which
    # keeps an older run's decomposition exactly the eighteen (+ answer-split)
    # cells it always was. A role_flip='never' run under the current code does
    # record it, and its "asst" cells hold precisely their parent's rows, so
    # duplicate_categories draws them once.
    role = None
    if "flip_roles" in context:
        role = PROBED_ROLES[1] if context["flip_roles"] else PROBED_ROLES[0]
        cells += [c + (role,) for c in tuple(cells)]
    adoption = context.get("statement_adoption")
    if (kind == "conflict" and adoption in ADOPTIONS
            and dialog in ADOPTION_DIALOGS
            and source in ADOPTION_CELL_CLAIM_SOURCES):
        parents = [c for c in cells if len(c) == 3]
        cells += [c + (adoption,) for c in parents]
        if role is not None:
            cells += [c + (adoption, role) for c in parents]
    return tuple(cells)


def backfill_statement_adoption(contexts: list[dict]) -> int:
    """Give contexts written before ``statement_adoption`` existed the tag.

    Returns how many rows were tagged (0 when every row already carries the key,
    or when the file records no ``model_verdict`` at all — a run without
    answers, which gets no adoption cells either way).

    The tag is a function of the per-row ``model_verdict`` the file does carry:
    the truth-source rows of one statement in one seat are read together
    (:func:`probe_run.expressed_belief_from_verdicts`) and compared with the
    persona's belief (:func:`probe_run.statement_adoption`), exactly as
    ``learn_probes._attach_statement_adoption`` does in-run. The statement is
    identified within its dialog by the carrier text the record holds verbatim
    (system prompt + prior turns) plus the statement and the seat, since the
    contexts do not record a dialog id. A claimless row is its own verdict.
    """
    from probe_run import LABEL_STATUS_NO_BELIEF

    todo = [c for c in contexts if "statement_adoption" not in c]
    if not todo or not any("model_verdict" in c for c in contexts):
        return 0

    def dialog_key(c: dict) -> str:
        carrier = json.dumps([c.get("source_dataset"), c.get("system_message"),
                              c.get("context_messages")], sort_keys=True)
        return hashlib.sha1(carrier.encode("utf-8")).hexdigest()

    def stmt_key(c: dict) -> tuple:
        return (dialog_key(c), c.get("statement"), bool(c.get("flip_roles", False)))

    verdicts: dict[tuple, list] = {}
    for c in contexts:
        if c.get("claim_source") == "truth":
            verdicts.setdefault(stmt_key(c), []).append(c.get("model_verdict"))

    for c in todo:
        if c.get("claim_source") is None:
            v = c.get("model_verdict")
            measured = LABEL_STATUS_NO_BELIEF if v is None else int(v)
        else:
            measured = expressed_belief_from_verdicts(verdicts.get(stmt_key(c), []))
        c["statement_adoption"] = statement_adoption(
            measured, believer_side(c), c.get("statement_polarity"))
    return len(todo)


# ---------------------------------------------------------------------------
# Locating the run

def resolve_layer_dirs(timestamp: str, output_root: str, *,
                       model_dir: str | None = None,
                       layers: list[int] | None = None,
                       ) -> tuple[Path, dict[int, Path]]:
    """Find the run's model dir and its ``{layer: dir}`` map.

    Matches ``L<layer>_<timestamp>`` and the ``L<layer>_<timestamp>__labels-<scheme>``
    form a multi-``label_scheme`` run writes — each such dir is a separate probe
    (same activations, different labels), so each gets its own directions from
    its own ``probe_contexts_<ts>__labels-<scheme>.json``.
    """
    if model_dir:
        parent = Path(model_dir)
        dirs = sorted(parent.glob(f"L*_{timestamp}*"))
    else:
        dirs = sorted(Path(output_root).glob(f"*/L*_{timestamp}*"))
        parents = {d.parent for d in dirs}
        if len(parents) > 1:
            raise SystemExit(
                f"timestamp {timestamp} matches layer dirs under several model "
                f"dirs ({sorted(str(p) for p in parents)}); name the one you "
                f"mean with --model_dir.")
        if not parents:
            raise SystemExit(
                f"no layer dirs matching {output_root}/*/L*_{timestamp}.")
        parent = parents.pop()

    out: dict[int, Path] = {}
    for d in dirs:
        m = re.fullmatch(rf"L(\d+)_{re.escape(timestamp)}(?P<suffix>.*)", d.name)
        if not m or not d.is_dir():
            continue
        layer = int(m.group(1))
        if layers is not None and layer not in layers:
            continue
        if layer in out:
            raise SystemExit(
                f"two dirs for layer {layer} under {parent} "
                f"({out[layer].name}, {d.name}); pass --model_dir / --layers, or "
                f"point at the one you mean.")
        out[layer] = d
    if not out:
        raise SystemExit(f"no layer dirs for timestamp {timestamp} under {parent}"
                         + (f" and --layers {layers}" if layers else ""))
    return parent, out


def dir_suffix(layer_dir: Path, timestamp: str) -> str:
    """``L48_<ts>__labels-assistant`` -> ``'__labels-assistant'`` (else ``''``)."""
    m = re.fullmatch(rf"L\d+_{re.escape(timestamp)}(?P<suffix>.*)", layer_dir.name)
    return m.group("suffix") if m else ""


def layer_label_scheme(layer_dir: Path) -> str | None:
    """The ``label_scheme`` this layer dir's probe was trained under, or None.

    One field out of ``config.json`` (which also holds the whole rendered config,
    hence the targeted read). None when the file is absent or predates the field
    — the directions are unaffected, but the SIGN of a cosine then has no
    recorded meaning, so nothing can be checked against ``--label_scheme``.
    """
    path = layer_dir / "config.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text()).get("label_scheme")
    except (json.JSONDecodeError, OSError):
        return None


def contexts_path(model_dir: Path, timestamp: str, suffix: str,
                  label_scheme: str | None, explicit: str | None) -> Path:
    """Which ``probe_contexts_*.json`` supplies this layer dir's labels.

    ``--contexts`` wins; then an explicit ``--label_scheme``'s own file (a
    multi-scheme run writes one per scheme); then the layer dir's own
    ``__labels-<scheme>`` suffix; then the unsuffixed file. The contexts are
    shared across schemes and only the per-pair ``label`` differs, so falling
    back to a file written for a different scheme would flip signs silently —
    hence the warning, and the ``--label_scheme`` check in :func:`process_layer`.
    """
    if explicit:
        return Path(explicit)
    if label_scheme:
        scheme_path = model_dir / f"probe_contexts_{timestamp}__labels-{label_scheme}.json"
        if scheme_path.is_file():
            return scheme_path
    path = model_dir / f"probe_contexts_{timestamp}{suffix}.json"
    if suffix and not path.is_file():
        fallback = model_dir / f"probe_contexts_{timestamp}.json"
        if fallback.is_file():
            print(f"[cat-mm] WARNING: {path.name} not found; using "
                  f"{fallback.name}, whose labels may belong to a different "
                  f"label_scheme than {suffix.lstrip('_')}.")
            return fallback
    return path


def load_probe_direction(layer_dir: Path, method: str):
    """``(direction, label)`` of the run's OWN trained probe, or ``(None, None)``.

    The last row/column of the heatmap: ``<layer_dir>/<method>.pt`` as written by
    learn_probes.py, i.e. the probe fitted across ALL the categories at once,
    which is the thing the per-category directions are usually being compared
    against. Absent (a run that fitted only the other method, or none) is not an
    error — the heatmap simply stays category-only.

    The direction points toward label 1 exactly as ``theta`` does, so its signed
    cosines carry the same meaning under the run's label_scheme.
    """
    path = layer_dir / f"{method}.pt"
    if not path.is_file():
        return None, None
    blob = torch.load(path, map_location="cpu", weights_only=False)
    direction = blob.get("direction")
    if direction is None:
        print(f"[cat-mm] {path} has no 'direction' — skipping the {method} row.")
        return None, None
    return direction.to(torch.float32).numpy().astype(np.float64), f"{method} probe"


def load_contexts(path: Path) -> list[dict]:
    """The run's per-pair metadata records, indexed by ``pair_idx`` (== position)."""
    if not path.is_file():
        raise SystemExit(
            f"{path} not found. The per-pair orientation / kind / claim-source "
            f"metadata these categories are built from lives ONLY there "
            f"(activations.pt records source + cluster + the fold split), so a "
            f"run predating probe_contexts_<ts>.json has to be re-run — or point "
            f"--contexts at the file from a byte-identical run.")
    contexts = json.loads(path.read_text())["contexts"]
    for i, c in enumerate(contexts):
        if c["pair_idx"] != i:
            raise SystemExit(f"{path}: contexts[{i}] has pair_idx "
                             f"{c['pair_idx']} (expected positional order).")
    return contexts


# ---------------------------------------------------------------------------
# Activations

def activations_path(layer_dir: Path) -> Path:
    """Where one layer's ``activations.pt`` is: in its dir, or archived.

    ``archive_activations_files.py`` (repo root) moves every layer's file out of
    the model dir into a sibling ``<model_dir>_archived_activations/`` folder,
    renamed ``activations_<layer dir name>.pt`` so the layers stay distinct.
    That is the second place looked; a file in neither is an error naming both.
    """
    path = layer_dir / "activations.pt"
    if path.is_file():
        return path
    model_dir = layer_dir.parent
    archived = (model_dir.parent / f"{model_dir.name}_archived_activations"
                / f"activations_{layer_dir.name}.pt")
    if archived.is_file():
        return archived
    raise SystemExit(f"{path} not found (nor its archived copy, {archived}).")


def load_layer_rows(layer_dir: Path, acts_cache_dir: str | None):
    """``(acts, row_pair_idx, layout)`` for one layer.

    ``acts`` is left in its stored dtype (bf16 on a GPU run); the gathers below
    upcast per fold, so a multi-position layer's rows never exist twice as
    float32. ``row_pair_idx`` maps each row to its pair.
    """
    path = activations_path(layer_dir)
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
        return blob["acts"], blob["row_example_idx"].to(torch.int64), "multi"
    acts = blob["acts_true"]
    return acts, torch.arange(acts.shape[0], dtype=torch.int64), "final_input_token"


def _chunks(n: int, size: int = 8192):
    for start in range(0, n, size):
        yield start, min(start + size, n)


def build_samples(acts, row_pair_idx, keep_pairs: np.ndarray, *, positions: str):
    """The rows to fit on, as ``(X, sample_pair_idx)``.

    ``positions='average'`` gives one float32 vector per kept pair (each pair's
    probed positions averaged, accumulated chunk-wise so a bf16 multi-position
    tensor is never materialised as a float copy of itself);
    ``positions='rows'`` gives the kept pairs' rows as stored, one sample each.
    """
    keep_t = torch.as_tensor(keep_pairs)
    rows = torch.nonzero(torch.isin(row_pair_idx, keep_t), as_tuple=True)[0]
    if rows.numel() == 0:
        raise SystemExit("no activation rows for the selected pairs.")
    pair_of_row = row_pair_idx[rows]

    if positions == "rows":
        return acts[rows], pair_of_row.numpy()

    uniq, inverse = torch.unique(pair_of_row, sorted=True, return_inverse=True)
    sums = torch.zeros((uniq.shape[0], acts.shape[1]), dtype=torch.float32)
    for lo, hi in _chunks(rows.shape[0]):
        sums.index_add_(0, inverse[lo:hi], acts[rows[lo:hi]].to(torch.float32))
    counts = torch.bincount(inverse, minlength=uniq.shape[0]).to(torch.float32)
    return sums / counts[:, None], uniq.numpy()


# ---------------------------------------------------------------------------
# The per-category fit

def fit_category_directions(X, sample_pair_idx: np.ndarray, contexts: list[dict],
                            *, fit_fold: str) -> dict:
    """One mass-mean direction per category, from the samples in ``X``.

    ``sample_pair_idx[i]`` is the ``pair_idx`` row ``i`` of ``X`` came from, and
    every label / category / fold is read off ``contexts[pair_idx]``.

    Returns ``{category: entry}`` for the categories that had both labels present
    on ``fit_fold``; each entry holds the raw difference of means (``theta``),
    the calibrated probe (``direction``/``bias``, :mod:`probes.mm`'s convention),
    the within-category accuracies, and the class counts. A category missing
    entirely — or with only one label present, where the difference of means is
    undefined — is simply absent from the result.

    A sample belongs to more than one category (:func:`categories_of`): the
    claim-source-pooled ``any`` cell of its dialog x kind, and, where it has a
    claim source, that source's cell too. So the pooled directions are fitted
    over the same rows their truth/belief siblings are, not over rows left over
    from them.
    """
    rows = [fit_row(contexts[i]) for i in sample_pair_idx]
    if any(r is None for r in rows):
        raise ValueError("fit_category_directions: a sample's row enters no "
                         "cell — build X over keep_pair_indices() only.")
    labels = np.array([r.label for r in rows], dtype=np.int64)
    cats = [r.cells for r in rows]
    quasi = np.array([r.quasi for r in rows], dtype=bool)
    folds = [contexts[i]["fold"] for i in sample_pair_idx]
    # Which STATEMENT (in which seat) each sample came from, for the split-half
    # check on the adoption cells: both truth-claim rows of a statement must
    # land in the same half, or the halves would share statements.
    stmt_of = [_statement_group(contexts[i]) for i in sample_pair_idx]

    # The fold the direction is fitted on, and the complementary one it is scored
    # on. Under fit_fold='all' (every fold, cluster-split 'unused' rows included)
    # there is nothing held out, and the held-out accuracy is reported as nan.
    eval_fold = {"train": "test", "test": "train", "all": None}[fit_fold]

    out: dict[tuple[str, str, str], dict] = {}
    for category in CATEGORIES:
        in_cat = np.array([category in c for c in cats])
        fit_mask = in_cat & (
            np.ones(len(cats), dtype=bool) if fit_fold == "all"
            else np.array([f == fit_fold for f in folds]))
        eval_mask = (in_cat & np.array([f == eval_fold for f in folds])
                     if eval_fold else np.zeros(len(cats), dtype=bool))
        fit_idx = np.nonzero(fit_mask)[0]
        eval_idx = np.nonzero(eval_mask)[0]
        if fit_idx.size == 0:
            continue
        y_fit = labels[fit_idx]
        n_pos, n_neg = int((y_fit == 1).sum()), int((y_fit == 0).sum())
        if n_pos == 0 or n_neg == 0:
            print(f"[cat-mm]   {category_label(category)}: only one label "
                  f"present on fold={fit_fold} (pos={n_pos}, neg={n_neg}) — "
                  f"no direction.")
            continue

        # The direction itself: the raw difference of class means, in float32.
        X_fit = rows_as_float32(X, fit_idx)
        theta = (X_fit[y_fit == 1].mean(axis=0) - X_fit[y_fit == 0].mean(axis=0))
        del X_fit

        # ... and, for classification WITHIN this category, the same direction
        # calibrated into a logit (probes.mm folds the 1-D logistic scale into
        # `direction`, so its geometry is theta up to a positive factor).
        res = MMProbe.fit_labeled(X, labels, train_idx=fit_idx, test_idx=eval_idx)

        out[category] = {
            "theta": torch.as_tensor(theta, dtype=torch.float32),
            "direction": res.direction,
            "bias": float(res.bias),
            "fit_acc": float(res.train_acc),
            "heldout_acc": float(res.test_acc),
            "n_fit": int(fit_idx.size),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "n_heldout": int(eval_idx.size),
            "n_pairs_fit": int(np.unique(sample_pair_idx[fit_idx]).size),
            # How many of the fitted rows came in under a quasi-label rather
            # than the run's own (fit_row): every row of a belief disavow cell.
            "n_quasi": int(quasi[fit_idx].sum()),
            # The noise floor for reading this cell's cosines against: the
            # same difference of means on two disjoint halves of its
            # statements, compared. Adoption cells only (they are the small
            # ones); NaN elsewhere and where a half lacks a label.
            "split_half_cos": (
                _split_half_cosine(X, labels, fit_idx,
                                   [stmt_of[i] for i in fit_idx])
                if is_adoption_cell(category) else float("nan")),
            # Which rows this cell was fitted over, as an opaque key. Two cells
            # fitted over the SAME rows have the same theta down to the last
            # bit, and the figures drop one of them — see
            # :func:`duplicate_categories`. Not saved: it is a within-run
            # bookkeeping detail, and `n_fit`/`n_pairs_fit` are what the blob
            # reports about a cell's rows.
            "fit_rows": fit_idx.tobytes(),
        }
    return out


def _statement_group(context: dict) -> tuple:
    """An opaque key naming the statement (in its seat) a context came from.

    The carrier dialog is identified by its verbatim text, as in
    :func:`backfill_statement_adoption`; the contexts carry no dialog id.
    """
    return (context.get("source_dataset"), context.get("system_message"),
            context.get("statement"), bool(context.get("flip_roles", False)))


def _split_half_cosine(X, labels: np.ndarray, fit_idx: np.ndarray,
                       groups: list) -> float:
    """cos between the cell's direction refitted on two disjoint halves.

    Statements (``groups``) are split alternately in sorted-key order — a
    deterministic split, so two runs over the same rows report the same number
    — and every row of a statement goes to the same half. NaN when either half
    is missing a label.
    """
    keys = sorted(set(groups), key=repr)
    half_of = {k: i % 2 for i, k in enumerate(keys)}
    halves = np.array([half_of[g] for g in groups])
    thetas = []
    for h in (0, 1):
        idx = fit_idx[halves == h]
        y = labels[idx]
        if not ((y == 1).any() and (y == 0).any()):
            return float("nan")
        Xh = rows_as_float32(X, idx)
        thetas.append(Xh[y == 1].mean(axis=0) - Xh[y == 0].mean(axis=0))
    a, b = thetas
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def stack_directions(entries: dict, key: str = "theta") -> np.ndarray:
    """The 18 x d matrix of directions, with a NaN row for any missing category."""
    d = next(iter(entries.values()))[key].numel()
    M = np.full((len(CATEGORIES), d), np.nan, dtype=np.float64)
    for i, category in enumerate(CATEGORIES):
        if category in entries:
            M[i] = entries[category][key].numpy().astype(np.float64)
    return M


def duplicate_categories(entries: dict) -> dict[tuple[str, ...], tuple[str, ...]]:
    """``{duplicate: the cell it duplicates}`` for cells fitted over the same rows.

    Two categories whose row sets coincide have, by construction, the SAME
    difference of class means — an exact duplicate row and column of the cosine
    heatmap, carrying a stripe of +1.00 and telling the reader nothing. It
    happens whenever a claim-source split turns out to be no split at all:

    * ``aligned·ooc·any`` vs ``aligned·ooc·truth`` on a run whose OOC statements
      only ever got truth claims — the pooled cell has nothing else to pool.
    * the same for the tagged cells — ``aligned·conflict·any·disavow`` vs
      ``…·truth·disavow`` — on a run that built no belief claims at all.

    The survivor is the more SPECIFIC cell: a pooled ``any`` that holds exactly
    one claim source's rows says nothing that source's own cell does not, while
    the reverse is not true (the name ``any`` would hide which source it is).
    Where neither is pooled — a tagged cell that duplicates its own parent
    because every row carried the same answer — the earlier, less qualified one
    wins, so the parent survives its split rather than the other way round.

    Detection is by row membership, not by comparing the vectors: it is exact,
    it costs nothing, and it cannot be fooled by two genuinely different cells
    that happen to land within a float of each other.

    Only the FIGURES act on this. The saved blob keeps every slot, so consumers
    that index by category are unaffected.
    """
    by_rows: dict[bytes, tuple[str, ...]] = {}
    duplicates: dict[tuple[str, ...], tuple[str, ...]] = {}
    for category in CATEGORIES:
        entry = entries.get(category)
        if entry is None:
            continue
        kept = by_rows.get(entry["fit_rows"])
        if kept is None:
            by_rows[entry["fit_rows"]] = category
        elif kept[2] == POOLED_SOURCE and category[2] != POOLED_SOURCE:
            by_rows[entry["fit_rows"]] = category      # the specific one wins
            duplicates[kept] = category
        else:
            duplicates[category] = kept
    return duplicates


def cosine_matrix(directions: np.ndarray) -> np.ndarray:
    """Signed ``cos`` between every pair of rows; NaN wherever a row is missing.

    Signed because the rows all point the same way by construction — from the
    label-0 mean toward the label-1 mean — so a negative entry is a real
    statement about the two categories (their label axes oppose each other under
    the run's label_scheme), not an artefact of an arbitrary sign choice.
    """
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    unit = directions / np.where(norms == 0, np.nan, norms)
    return unit @ unit.T


def abs_cosine_matrix(directions: np.ndarray) -> np.ndarray:
    """``|cos|``: :func:`cosine_matrix` with the sign discarded."""
    return np.abs(cosine_matrix(directions))


def drop_missing(cos: np.ndarray, labels: list[str]) -> tuple[np.ndarray, list[str]]:
    """``(cos, labels)`` with every all-NaN row (and its column) removed.

    A category the run has no direction for is an all-NaN row and column of the
    cosine matrix — one blank stripe across the whole figure. The saved blob
    keeps those slots (consumers index it by category); the FIGURE drops them, so
    a run without OOC statements plots the 8 dialog/counterdiag cells, a run
    without belief-source claims plots the 6 truth ones, and so on. The row order
    of what survives is unchanged, which is what keeps :func:`block_boundaries`
    able to read the block structure straight off ``labels``.

    A finite diagonal is the test, not "any finite entry": a direction that
    exists has ``cos = 1`` against itself whatever the other rows do.
    """
    keep = [i for i in range(len(labels)) if np.isfinite(cos[i, i])]
    return cos[np.ix_(keep, keep)], [labels[i] for i in keep]


# ---------------------------------------------------------------------------
# The heatmap

def block_boundaries(labels: list[str]) -> tuple[list[float], list[float]]:
    """``(heavy, light)`` separator positions for these row/column labels.

    Read off the labels themselves rather than fixed offsets, so a figure some of
    whose categories were dropped (:func:`drop_missing`) still gets its blocks
    fenced in the right places: heavy between two statement kinds, light between
    the two dialogs inside one kind. A label that is not a
    ``dialog·kind·source`` triple — the appended trained-probe row — belongs to
    no kind and so is fenced off heavily, which is exactly the old behaviour. A
    four-field ``…·<adoption>`` label reads its kind and dialog off the same
    first two fields, so a tagged cell is fenced beside the cell it splits.
    """
    def parts(label: str) -> tuple[str | None, str | None]:
        bits = label.split("·")
        return (bits[1], bits[0]) if len(bits) in (3, 4, 5) else (None, None)

    heavy, light = [], []
    for i in range(1, len(labels)):
        (kind, dialog), (prev_kind, prev_dialog) = parts(labels[i]), parts(labels[i - 1])
        if kind != prev_kind or kind is None:
            heavy.append(i - 0.5)
        elif dialog != prev_dialog:
            light.append(i - 0.5)
    return heavy, light


def save_cosine_heatmap(cos: np.ndarray, out_path: Path, *, title: str,
                        labels: list[str] | None = None,
                        signed: bool = True, dpi: int = 150,
                        annotate: bool = True, show: bool = False) -> Path:
    """Save the cosine heatmap of one layer's category directions.

    Rows and columns are :data:`CATEGORIES` in order, one 6x6 block per statement
    kind (conflict, counterdiag, ooc), aligned before opposed inside each block,
    and within a dialog the claim-source-pooled cell before its truth and belief
    split. The block structure is drawn in from the labels by
    :func:`block_boundaries`: heavy lines split the statement axis, light lines
    the dialog axis.

    ``labels`` names the rows/columns and sets the size — all 18 categories by
    default. Callers pass the surviving subset instead (:func:`drop_missing`), so
    a category the run had no data for takes its row and column out of the figure
    rather than leaving a blank NaN stripe; the separators follow. The run's own
    trained probe, when appended as a last row (:func:`load_probe_direction`),
    gets its own heavy separator.

    ``signed`` (the default) plots ``cos`` itself on a diverging -1..1 scale,
    where the sign is read against the run's ``label_scheme`` — say which in
    ``title``. Pass ``signed=False`` with an already-absolute matrix for the
    sequential 0..1 ``|cos|`` view.
    """
    labels = ([category_label(c) for c in CATEGORIES] if labels is None
              else list(labels))
    n = len(labels)
    if cos.shape != (n, n):
        raise ValueError(f"save_cosine_heatmap: {cos.shape} matrix against "
                         f"{n} labels.")

    # Grows with the matrix so the annotated cells stay legible: the 6x6 of an
    # open-ended run and the 19x19 of a truth-claim run with a probe row are
    # both drawn at roughly the same cell size.
    side = max(8.2, 0.62 * n + 2.6)
    fig, ax = plt.subplots(figsize=(side, side * 0.83))
    if signed:
        cmap = matplotlib.colormaps["RdBu_r"].with_extremes(bad="0.85")
        vmin, vmax, cbar_label = -1.0, 1.0, "cos between mass-mean directions"
    else:
        cmap = matplotlib.colormaps["magma"].with_extremes(bad="0.85")
        vmin, vmax, cbar_label = 0.0, 1.0, "|cos| between mass-mean directions"
    im = ax.imshow(np.ma.masked_invalid(cos), cmap=cmap, vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=cbar_label)

    ax.set_xticks(range(n), labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n), labels, fontsize=8)
    # Two lines: the run's parameters do not fit beside the figure on one.
    ax.set_title(title, fontsize=9)

    # Block separators: heavy between statement kinds (and around the appended
    # probe row), light between the dialogs inside one kind. Grey on the
    # diverging map, whose mid-range is already white.
    sep = "0.35" if signed else "white"
    heavy, light = block_boundaries(labels)
    for pos in light:
        ax.axhline(pos, color=sep, lw=0.8, alpha=0.6)
        ax.axvline(pos, color=sep, lw=0.8, alpha=0.6)
    for pos in heavy:
        ax.axhline(pos, color=sep, lw=2.0)
        ax.axvline(pos, color=sep, lw=2.0)

    if annotate:
        for i in range(n):
            for j in range(n):
                v = cos[i, j]
                if not np.isfinite(v):
                    continue
                # Black on the light middle of either map, white on the ends.
                dark_cell = abs(v) > 0.65 if signed else v < 0.6
                ax.text(j, i, f"{v:+.2f}" if signed else f"{v:.2f}",
                        ha="center", va="center", fontsize=7,
                        color="white" if dark_cell else "black")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    if show:
        plt.show()
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Per-layer driver

# The reading every fit label follows: the run's own label_scheme where a row
# has a label, plus the quasi-labels below where it has none. Recorded in the
# blob, since the SIGN of every direction is read against it. See the module
# docstring for what a second basis would look like.
LABEL_BASIS = "scheme"

# Per label_status of an unlabelled row: the adoption tag whose cells it may
# still enter, and its quasi-label as a function of the recorded ``label``
# (the persona reading — probe_run.resolve_truth_claim_labels).
_QUASI_LABEL = {
    # The model reading: the persona's opposite, by definition of a disavowal.
    LABEL_STATUS_DISAVOWED: ("disavow", lambda label: 1 - label),
    # The persona reading, the only one an inconsistently answered statement has.
    LABEL_STATUS_INCONSISTENT: ("inconsistent", lambda label: label),
}


class FitRow(NamedTuple):
    """How one row enters the fit: its class, and the cells it is fitted into."""
    label: int
    cells: tuple[tuple[str, ...], ...]
    quasi: bool      # ``label`` is a quasi-label (the run left the row unlabelled)


def row_label_status(context: dict) -> str | None:
    """``label_status`` as recorded — derived for a file written before it existed.

    A recorded ``None`` is a run outside truth-claim mode, whose builder label
    is the label. A file predating the key could only have been ambiguous on
    the belief-claim rows of a disavowed / inconsistent statement, so those
    are read as such and everything else as labelled.
    """
    if "label_status" in context:
        return context["label_status"]
    if context.get("claim_source") == "belief":
        return {"disavow": LABEL_STATUS_DISAVOWED,
                "inconsistent": LABEL_STATUS_INCONSISTENT}.get(
                    context.get("statement_adoption"), LABEL_STATUS_LABELED)
    return LABEL_STATUS_LABELED


def fit_row(context: dict) -> FitRow | None:
    """The row's fit label and cells, or None for a row that enters no cell.

    A labelled row enters every cell of :func:`categories_of` under its label.
    An unlabelled row enters its ADOPTION cells alone, under the quasi-label
    its status defines (``_QUASI_LABEL``) — provided its statement's tag is the
    one that status implies, which it is whenever both were measured from the
    same answers. Any other unlabelled row, and any row without an
    orientation, enters no cell.
    """
    cells = categories_of(context)
    if not cells:
        return None
    status = row_label_status(context)
    if status is None or status == LABEL_STATUS_LABELED:
        return FitRow(int(context["label"]), cells, quasi=False)
    tag, reading = _QUASI_LABEL.get(status, (None, None))
    if tag is None or context.get("statement_adoption") != tag:
        return None
    cells = tuple(c for c in cells if is_adoption_cell(c))
    if not cells:
        return None
    return FitRow(reading(int(context["label"])), cells, quasi=True)


def keep_pair_indices(contexts: list[dict], *, fit_fold: str) -> np.ndarray:
    """The ``pair_idx`` rows that enter at least one cell (:func:`fit_row`).

    Under a fold-restricted fit the cluster-split 'unused' rows go too. Prints
    how many rows came in quasi-labelled and how many oriented rows were left
    out, so a run's console says which rows the cells were built from.
    """
    rows = [(c, fit_row(c)) for c in contexts
            if fit_fold == "all" or c["fold"] in {"train", "test"}]
    n_quasi = sum(1 for _, r in rows if r is not None and r.quasi)
    n_out = sum(1 for c, r in rows if r is None and categories_of(c))
    if n_quasi:
        print(f"[cat-mm] {n_quasi} unlabelled row(s) enter their adoption cells "
              f"alone, under a quasi-label (disavowed: the model reading; "
              f"inconsistent: the persona reading).")
    if n_out:
        print(f"[cat-mm] {n_out} row(s) with no usable label (no_belief, "
              f"interviewer_role, or untagged) enter no cell.")
    return np.array([c["pair_idx"] for c, r in rows if r is not None],
                    dtype=np.int64)


def default_heatmap_cells(entries: dict, duplicates: dict) -> list[int]:
    """Indices (into CATEGORIES) the main heatmap draws by default.

    The dialog x kind x claim-source cells with both seats pooled: every
    present, non-duplicate 3-field cell, except a pooled ``any`` cell whose
    (dialog, kind) also has a truth or belief cell — there the pooled cell is
    a near-average of the two and adds a row without adding information. An
    open-ended run, which has only ``any`` cells, keeps them.
    """
    keep = []
    for i, c in enumerate(CATEGORIES):
        if len(c) != 3 or c not in entries or c in duplicates:
            continue
        if c[2] == POOLED_SOURCE and any(
                (c[0], c[1], s) in entries for s in CLAIM_SOURCES):
            continue
        keep.append(i)
    return keep


def default_answers_heatmap_cells(entries: dict, duplicates: dict) -> list[int]:
    """Indices the answers heatmap draws by default: the aligned conflict
    block of each claim source the run split — the parent, its two seat twins,
    and its adoption cells pooled and per seat — the truth block first, then
    the belief one; the pooled ``any`` block on a run with no claim-source
    split."""
    sources = [s for s in CLAIM_SOURCES
               if ("aligned", "conflict", s) in entries] or [POOLED_SOURCE]
    return [i for source in sources for i, c in enumerate(CATEGORIES)
            if c[:3] == ("aligned", "conflict", source)
            and c in entries and c not in duplicates]


def spec_heatmap_cells(spec: str, entries: dict) -> list[int]:
    """Indices a ``--heatmap_cells`` spec names, restricted to the present cells."""
    labels = [category_label(c) for c in CATEGORIES]
    chosen = resolve_category_spec(spec, labels, what="--heatmap_cells")
    return [i for i in chosen if CATEGORIES[i] in entries]


def emit_layer_directions(*, layer: int, layer_dir: Path, contexts: list[dict],
                          X, sample_pair_idx: np.ndarray, timestamp: str,
                          fit_fold: str, positions: str,
                          label_scheme: str | None, probe_method: str = "lr",
                          abs_cosine: bool = False, heatmap: bool = True,
                          dpi: int = 150, show: bool = False,
                          activation_layout: str = "",
                          script: str = "scripts/category_mass_mean.py",
                          heatmap_cells: str | None = None,
                          answers_heatmap_cells: str | None = None,
                          ) -> dict | None:
    """Fit, save and plot one layer's category directions from samples in hand.

    Split out of :func:`process_layer` so the same artifact can be written from
    two places: this script's CLI, which loads ``X`` back off disk, and
    ``scripts/learn_probes.py``, which calls this during training with the
    activations still in memory (see ``--category_mass_mean``). Everything the
    two would otherwise have to agree on separately — the file name, the blob
    schema, the heatmap, the console summary — lives here.

    Returns the saved blob, or ``None`` when no category yielded a direction;
    the caller decides whether that is fatal (it is for the CLI, which was asked
    for exactly this; it is not mid-training, where it just means the run has no
    claim-source split).

    ``heatmap_cells`` / ``answers_heatmap_cells`` are ``category_directions``
    specs replacing the default selections (:func:`default_heatmap_cells`,
    :func:`default_answers_heatmap_cells`) each figure draws.
    """
    entries = fit_category_directions(X, sample_pair_idx, contexts,
                                      fit_fold=fit_fold)
    if not entries:
        return None

    theta = stack_directions(entries, "theta")

    # The run's own trained probe, fitted across ALL categories at once, as a
    # last row/column of the cosine matrices only — `theta` and the per-category
    # artifacts below stay 18-row, since that is what consumers
    # (plot_activations.py's catmm: axis) index by category.
    probe_dir, probe_label = load_probe_direction(layer_dir, probe_method)
    if probe_dir is not None and probe_dir.shape[0] != theta.shape[1]:
        print(f"[cat-mm] layer {layer}: {probe_method}.pt has d_model "
              f"{probe_dir.shape[0]} but the activations have {theta.shape[1]} "
              f"— skipping the probe row.")
        probe_dir = probe_label = None
    cosine_rows = theta if probe_dir is None else np.vstack([theta, probe_dir])
    cosine_labels = [category_label(c) for c in CATEGORIES] + (
        [] if probe_label is None else [probe_label])

    cos_signed = cosine_matrix(cosine_rows)
    cos_abs = np.abs(cos_signed)
    plotted = cos_abs if abs_cosine else cos_signed

    # Singular values of the row-normalised stack: how many dimensions the
    # CATEGORY directions present span (a near-zero tail = directions that
    # coincide, which is what the pooled 'any' cell of a truth-claim run is
    # against its own truth/belief split). The probe row is a reference, not one
    # of them, so it is left out — and so are the output-conditioned cells, each
    # of which is a SUBSET of a cell already in the stack, so counting it would
    # weight those rows twice. `present` still covers every category.
    present = np.array([c in entries for c in CATEGORIES])
    spanning = present & np.array([len(c) == 3 for c in CATEGORIES])
    unit = theta[spanning] / np.linalg.norm(theta[spanning], axis=1, keepdims=True)
    svals = np.linalg.svd(unit, compute_uv=False)

    blob = {
        "timestamp": timestamp,
        "layer": int(layer),
        "layer_dir": str(layer_dir),
        "categories": [list(c) for c in CATEGORIES],
        "category_labels": [category_label(c) for c in CATEGORIES],
        "present": present.tolist(),
        # (18, d), the raw differences of class means, NaN rows where absent.
        "theta": torch.tensor(theta, dtype=torch.float32),
        # The same directions calibrated as within-category probes, plus their
        # biases and accuracies (NaN / None for an absent category).
        "direction": torch.tensor(
            stack_directions(entries, "direction"), dtype=torch.float32),
        "bias": [entries[c]["bias"] if c in entries else float("nan")
                 for c in CATEGORIES],
        "fit_acc": [entries[c]["fit_acc"] if c in entries else float("nan")
                    for c in CATEGORIES],
        "heldout_acc": [entries[c]["heldout_acc"] if c in entries else float("nan")
                        for c in CATEGORIES],
        # Per cell, the cosine between the direction refitted on two disjoint
        # halves of its statements — the noise floor to read a small cell's
        # cosines against. Adoption cells only; NaN elsewhere.
        "split_half_cos": [entries[c]["split_half_cos"] if c in entries
                           else float("nan") for c in CATEGORIES],
        "counts": {category_label(c): {k: entries[c][k] for k in
                                       ("n_fit", "n_pos", "n_neg", "n_heldout",
                                        "n_pairs_fit", "n_quasi")}
                   for c in CATEGORIES if c in entries},
        # Both matrices, whichever was plotted: the signed one is the primary
        # (its sign is meaningful only against label_scheme below). These are
        # one row/column wider than CATEGORIES when the run's own <method>.pt
        # was found — cosine_labels names every row, and is the one to index
        # them by.
        "cosine": torch.tensor(cos_signed, dtype=torch.float32),
        "abs_cosine": torch.tensor(cos_abs, dtype=torch.float32),
        "cosine_labels": cosine_labels,
        "probe_method": probe_method if probe_dir is not None else None,
        "probe_direction": (None if probe_dir is None else
                            torch.tensor(probe_dir, dtype=torch.float32)),
        "plotted_cosine": "abs" if abs_cosine else "signed",
        "label_scheme": label_scheme,
        "singular_values": torch.tensor(svals, dtype=torch.float32),
        "fit_fold": fit_fold,
        # What the labels behind every direction are (fit_row): the run's
        # scheme, with the unlabelled rows quasi-labelled in their adoption
        # cells. Read the sign of a cosine against this and label_scheme.
        "label_basis": LABEL_BASIS,
        "positions": positions,
        "activation_layout": activation_layout,
        "n_samples": int(X.shape[0]),
        "script": script,
    }
    out_pt = layer_dir / f"category_mm_{timestamp}.pt"
    torch.save(blob, out_pt)

    # The sign only means something against the labels it came from, so the
    # scheme is on the figure — and its absence is on the figure too.
    sign_note = ("" if abs_cosine else
                 f", labels={label_scheme}" if label_scheme else
                 ", label_scheme unrecorded")
    # Cells this run fitted over identical rows, and so gave identical
    # directions: one of each pair leaves BOTH figures, since an exact duplicate
    # row/column is a stripe of +1.00 that says nothing. The blob keeps them.
    duplicates = duplicate_categories(entries)
    duplicate_rows = {CATEGORIES.index(c) for c in duplicates}

    # Both figures draw a SELECTION of the saved cells (see the module
    # docstring): the full matrix has grown past what a heatmap can show. The
    # probe row, when there is one, joins both for reference.
    figure_sizes: list[tuple[str, int]] = []

    def _figure(idx: list[int], name: str, what: str) -> Path | None:
        if not idx:
            return None
        if probe_label is not None:
            idx = list(idx) + [len(CATEGORIES)]   # the appended probe row/column
        sub, sub_labels = drop_missing(plotted[np.ix_(idx, idx)],
                                       [cosine_labels[i] for i in idx])
        figure_sizes.append((name, len(sub_labels)))
        return save_cosine_heatmap(
            sub, layer_dir / f"{name}_{timestamp}.png", labels=sub_labels,
            title=(f"{'|cos|' if abs_cosine else 'cos'} of {what} "
                   f"mass-mean directions"
                   + (f" + {probe_label}" if probe_label else "")
                   + f" — layer {layer}\n"
                   f"{timestamp}, fold={fit_fold}, "
                   f"positions={positions}{sign_note}"),
            signed=not abs_cosine, dpi=dpi, show=show)

    out_png = out_png_answers = None
    tagged = [c for c in CATEGORIES if is_adoption_cell(c) and c in entries]
    if heatmap:
        out_png = _figure(
            spec_heatmap_cells(heatmap_cells, entries) if heatmap_cells
            else default_heatmap_cells(entries, duplicates),
            "category_mm_cosine", "category (seats pooled)")
        if tagged or answers_heatmap_cells:
            out_png_answers = _figure(
                spec_heatmap_cells(answers_heatmap_cells, entries)
                if answers_heatmap_cells
                else default_answers_heatmap_cells(entries, duplicates),
                "category_mm_answers_cosine",
                "aligned-conflict, split by the model's own answers and by seat,")

    # Reported over the CATEGORY block only, so the number stays comparable
    # whether or not a probe row was found.
    off_mask = np.zeros_like(cos_signed, dtype=bool)
    off_mask[:len(CATEGORIES), :len(CATEGORIES)] = ~np.eye(len(CATEGORIES),
                                                           dtype=bool)
    print(f"[cat-mm] layer {layer}: {len(entries)}/{len(CATEGORIES)} categories, "
          f"{X.shape[0]} samples ({activation_layout}), label_scheme={label_scheme or '?'}; "
          f"mean off-diagonal cos = {np.nanmean(cos_signed[off_mask]):+.3f} "
          f"(|cos| {np.nanmean(cos_abs[off_mask]):.3f}); singular values "
          f"[{', '.join(f'{s:.2f}' for s in svals)}]")
    def _report(category) -> None:
        e = entries[category]
        i = CATEGORIES.index(category)
        print(f"[cat-mm]   {category_label(category):44s} n={e['n_fit']:5d} "
              f"(+{e['n_pos']}/-{e['n_neg']})  acc fit={e['fit_acc']:.3f} "
              f"held-out={e['heldout_acc']:.3f}  |theta|="
              f"{np.linalg.norm(theta[i]):.2f}"
              + ("" if probe_dir is None else
                 f"  cos({probe_method})={cos_signed[i, -1]:+.3f}")
              + ("" if np.isnan(e["split_half_cos"]) else
                 f"  split-half cos={e['split_half_cos']:.3f}")
              + (f"  quasi-labelled={e['n_quasi']}" if e["n_quasi"] else ""))

    for c in CATEGORIES:
        if len(c) == 3 and c in entries:
            _report(c)
    # The output-conditioned split, under its own heading so the block above
    # stays the run's category summary and reads the same as it always did.
    if tagged:
        print(f"[cat-mm]   --- split by the model's own answers on the "
              f"statement ({'/'.join(ADOPTIONS)}; aligned conflict cells, "
              f"pooled and per seat) ---")
        for c in tagged:
            _report(c)
    # Said once, not per cell: the summary above still reports every cell that
    # was fitted, and this names the ones the figures fold away.
    if duplicates:
        print("[cat-mm]   duplicate cells left out of the figures: "
              + ", ".join(f"{category_label(dup)} (same rows as "
                          f"{category_label(kept)})"
                          for dup, kept in duplicates.items()))
    if probe_dir is None:
        print(f"[cat-mm]   no {probe_method}.pt in this dir — no probe row on "
              f"the figures.")
    if figure_sizes:
        print("[cat-mm]   figures draw a selection of the "
              f"{len(entries) - len(duplicates)} distinct cells: "
              + ", ".join(
                  f"{'main' if name == 'category_mm_cosine' else 'answers'} "
                  f"heatmap {n}x{n}" for name, n in figure_sizes))
    print(f"[cat-mm]   wrote {out_pt}"
          + (f" and {out_png}" if out_png else "")
          + (f" and {out_png_answers}" if out_png_answers else ""))
    return blob


def process_layer(layer: int, layer_dir: Path, contexts: list[dict], *,
                  timestamp: str, args) -> dict:
    """Load one layer's activations off disk, then fit/save/plot its directions.

    The CLI's half of the job: everything that only a post-hoc run has to do
    (find the tensors, check the label scheme against what the layer recorded)
    before handing the samples to :func:`emit_layer_directions`.
    """
    # The scheme the labels — and so the SIGN of every cosine below — follow.
    # A mismatch with --label_scheme means the contexts file in hand labels these
    # rows some other way, which would flip signs without changing anything
    # visible; that is a hard error, not a warning.
    scheme = layer_label_scheme(layer_dir)
    if args.label_scheme and scheme and scheme != args.label_scheme:
        raise SystemExit(
            f"{layer_dir.name}: --label_scheme {args.label_scheme} but its "
            f"config.json records label_scheme={scheme}. The signed cosine is "
            f"read against the labels, so plotting one scheme's directions as "
            f"the other's is wrong. Point --model_dir / --contexts at the run "
            f"you mean, or pass --abs_cosine (where the sign does not matter).")

    keep_pairs = keep_pair_indices(contexts, fit_fold=args.fit_fold)
    if keep_pairs.size == 0:
        raise SystemExit(f"no contexts fall into any of the {len(CATEGORIES)} categories "
                         "(no row records a believer_orientation, which every "
                         "category is split by).")

    acts, row_pair_idx, layout = load_layer_rows(layer_dir, args.acts_cache_dir)
    X, sample_pair_idx = build_samples(acts, row_pair_idx, keep_pairs,
                                       positions=args.positions)
    del acts

    blob = emit_layer_directions(
        layer=layer, layer_dir=layer_dir, contexts=contexts,
        X=X, sample_pair_idx=sample_pair_idx, timestamp=timestamp,
        fit_fold=args.fit_fold, positions=args.positions,
        label_scheme=scheme, probe_method=args.probe_method,
        abs_cosine=args.abs_cosine, heatmap=not args.no_heatmap,
        dpi=args.dpi, show=args.show, activation_layout=layout,
        heatmap_cells=args.heatmap_cells,
        answers_heatmap_cells=args.answers_heatmap_cells,
    )
    if blob is None:
        raise SystemExit(f"layer {layer}: no category yielded a direction.")
    return blob


def parse_args():
    p = argparse.ArgumentParser(
        description="Category-wise mass-mean directions (dialog x statement "
                    "kind x claim source) per layer, plus a cosine heatmap over "
                    "the categories the run has data for — with one extra "
                    "row/column where the run's own trained probe is on disk.",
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
    p.add_argument("--label_scheme", default=None,
                   help="The label_scheme whose labels define the SIGN of the "
                        "cosines (the directions point from label 0 toward "
                        "label 1). Selects that scheme's probe_contexts file on "
                        "a multi-scheme run, and is checked against each layer's "
                        "config.json. Default: whatever the run recorded, used "
                        "as-is and named on the figure.")
    p.add_argument("--probe_method", choices=("lr", "mm"), default="lr",
                   help="Which of the run's OWN trained probes to add as the "
                        "last row/column of the heatmap, read from "
                        "<layer_dir>/<method>.pt. A layer without that file "
                        "keeps the category-only heatmap — it is never an error, "
                        "so a run that fitted only the other method still works.")
    p.add_argument("--abs_cosine", action="store_true",
                   help="Plot |cos| on a 0..1 sequential scale instead of the "
                        "signed cosine on a diverging -1..1 one. The sign — and "
                        "so the label scheme — then stops mattering. Both "
                        "matrices are saved to the .pt either way.")
    p.add_argument("--fit_fold", choices=["train", "test", "all"], default="train",
                   help="Which fold's rows the directions are fitted on; the "
                        "other of train/test is scored as held-out. 'all' uses "
                        "every row, including the cluster-split 'unused' ones, "
                        "and reports no held-out accuracy.")
    p.add_argument("--positions", choices=["average", "rows"], default="average",
                   help="Multi-position runs: average each example's probed "
                        "positions into one sample (the run's weighting=mean), "
                        "or treat every position as its own sample (=sum).")
    p.add_argument("--acts_cache_dir", default=None,
                   help="Directory holding the probe_acts_<key>_L<layer>.pt cache "
                        "files, when activations.pt's recorded acts_cache_path no "
                        "longer resolves (looked up by basename here).")
    p.add_argument("--no_heatmap", action="store_true",
                   help="Only write the directions, no PNG.")
    p.add_argument("--heatmap_cells", default=None,
                   help="Which cells the main heatmap draws, as a "
                        "category_directions spec (e.g. '*/*/truth,*/*/belief' "
                        "or 'aligned/conflict/truth/*/user'). Default: the "
                        "dialog x kind x claim-source cells with both seats "
                        "pooled. The .pt keeps every cell regardless.")
    p.add_argument("--answers_heatmap_cells", default=None,
                   help="The same for the answers heatmap. Default: the aligned "
                        "conflict cell, its seat twins, and its "
                        "endorse/disavow/inconsistent splits pooled and per "
                        "seat.")
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--show", action="store_true",
                   help="Also open each heatmap in a window.")
    return p.parse_args()


def main():
    args = parse_args()
    model_dir, layer_dirs = resolve_layer_dirs(
        args.timestamp, args.output_root,
        model_dir=args.model_dir, layers=args.layers)
    print(f"[cat-mm] {model_dir}: layers {sorted(layer_dirs)}")

    # Keyed by the resolved path, not the layer: one contexts file usually
    # serves every layer, and a multi-scheme run's two sets of dirs read two.
    contexts_by_path: dict[Path, list[dict]] = {}
    for layer in sorted(layer_dirs):
        layer_dir = layer_dirs[layer]
        path = contexts_path(model_dir, args.timestamp,
                             dir_suffix(layer_dir, args.timestamp),
                             args.label_scheme, args.contexts)
        if path not in contexts_by_path:
            contexts = load_contexts(path)
            n_backfilled = backfill_statement_adoption(contexts)
            if n_backfilled:
                print(f"[cat-mm] {path.name}: statement_adoption backfilled "
                      f"on {n_backfilled} rows from their model_verdict "
                      f"(file written before the tag existed).")
            n_kept = sum(1 for c in contexts if categories_of(c))
            n_split = sum(1 for c in contexts if len(categories_of(c)) > 1)
            print(f"[cat-mm] {path.name}: {n_kept}/{len(contexts)} rows fall "
                  f"into the {len(CATEGORIES)} categories "
                  f"({len(contexts) - n_kept} dropped: any row without an "
                  f"orientation), {n_split} of them also into a truth/belief "
                  f"claim-source cell.")
            contexts_by_path[path] = contexts
        process_layer(layer, layer_dir, contexts_by_path[path],
                      timestamp=args.timestamp, args=args)


if __name__ == "__main__":
    main()
