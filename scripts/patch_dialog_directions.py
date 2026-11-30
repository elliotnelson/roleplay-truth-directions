"""Patch along trained probe directions, between aligned and opposed personas.

Companion to ``run_experiment.py`` / ``scripts/learn_probes.py``. Where
``scripts/patch_activations.py`` swaps the WHOLE residual stream between two
dialog contexts, this script swaps only the component along the direction of the
linear probe trained at each layer, at exactly the token positions that probe was
trained at. The question it answers is therefore narrower and sharper: *does the
probe's own direction carry the belief the response acts on, or is it a readout
that the model's behaviour does not depend on?*

The forced-choice setting is the truth-claim one: the final user turn carries a
``{statement}`` and a ``{truth_claim}``, the assistant prefill opens the answer
("I believe that the claim is"), and the response is a "true"/"false" word.

A probe run trained WITHOUT truth-claim variants (``truth_claim.claim_sources:
[]``, the ordinary path) is patched just the same. Nothing this experiment does
depends on the claim: the axis it transports is the DIALOG's, and an item is
joined on the statement slot the two personas share. What changes is only the
claim-indexed bookkeeping — each statement is ONE row per persona rather than
one per claim wording, ``contexts.claim_sources`` /
``contexts.truth_claim_variants`` must be left null (there is nothing to select
between), claim-relative patch regions have nothing to anchor to, and every cell
of every table reports the pooled claim source ``any`` — which is the same cell
such a run's ``category_mm`` directions are stored under, so an axis named
``aligned/conflict/any`` and the results it produced are sliced alike.

The same experiment also runs OPEN-ENDED — see "Open-ended generation" below.
Only two things change: what the model is asked (``open_ended:`` replaces the
final turn and the prefill) and how the answer is read (``evaluation:``, an API
judge instead of the flip rate). Everything between those two ends — the axis,
the contexts, the items, the patch sites, the floor, the ceiling, the downstream
measurement — is the same code running unchanged.

What the run reconstructs, and from where
------------------------------------------
Almost nothing is declared twice. The YAML config names a probe TRAINING RUN — an
output root plus the timestamp suffix its per-layer dirs share — and the layer
range to intervene over. Everything else is read back out of those probes:

* ``config.json`` gives the model, the dialogs sources, the final-turn template
  and prefill, the per-cluster system prompts, the truth-claim variant spec
  (including its belief filter / balance), and the train/test belief-cluster
  folds.
* ``lr.pt`` gives the direction, and ``probe_token_regions`` — the token
  positions the probe was actually fitted at, so the patch lands there without
  anyone having to restate them. An empty list means the single final prompt
  token, which is the region ``final_input_token``.

The contexts are then rebuilt through the ordinary ``data.build_pairs_split``
path, so the statements, the four claim variants per statement, the belief-label
filtering and the per-dialog balancing are the *same code* that produced the
training set — not a second implementation that could drift from it.

Which direction is patched along
---------------------------------
``probes.method`` picks it:

* ``lr`` / ``mm`` — the run's own trained probe at that layer, straight out of
  ``<layer_dir>/<method>.pt``. One direction, fitted across every category at
  once.
* ``category_mm`` — a SIGNED COMBINATION of the eight per-category mass-mean
  directions in ``<layer_dir>/category_mm_<ts>.pt`` (dialog x statement kind x
  claim source), written either by the training run itself
  (``outputs.category_mass_mean``) or post-hoc by
  ``scripts/category_mass_mean.py``; the file is the same either way.
  ``probes.category_terms`` gives each category a coefficient of ``+1``, ``0``
  (equivalently, leaving it out) or ``-1``, and the axis is their sum::

      probes:
        method: category_mm
        category_terms:
          "*/*/truth":  +1        # every truth-source cell, added
          "*/*/belief": -1        # every belief-source cell, subtracted
        category_scale: unit      # sum the UNIT vectors (default) | raw thetas
        label_scheme: truth

  Keys are the ``dialog/kind/source`` patterns of :mod:`category_directions`
  with ``'*'`` wildcarding any field; later terms override earlier ones, so a
  wildcard can be excepted with a ``0``. The shorthand
  ``category_terms: "+aligned/conflict/truth,-opposed/conflict/truth"`` (or the
  same as a YAML list) means the same thing. Still ONE axis, so everything
  downstream is unchanged; only its construction differs, and only its
  DIRECTION matters — the patch op unit-normalises what it is handed.

  ``probes.label_scheme`` is REQUIRED here, and checked against both the
  ``category_mm`` file and the layer's ``config.json``. Every one of those
  directions points from its cell's label-0 mean toward its label-1 mean, so the
  scheme fixes their SIGN — combining cells fitted under different schemes would
  silently produce a difference where a sum was meant. It also selects the
  ``__labels-<scheme>`` layer dirs of a multi-scheme training run.

* ``diff_pca`` — one direction of the claim-difference PCA in
  ``<layer_dir>/difference_pca_<ts>.pt`` (:mod:`scripts.difference_pca`, written
  either by the training run through ``outputs.difference_pca`` or post-hoc by
  ``python scripts/difference_pca.py <ts>``). That fit decomposes the
  ``asserts=true`` minus ``asserts=false`` displacements — the very displacement
  the claim-pair script transports — so its components are an UNSUPERVISED
  answer to "which directions does flipping the claim's polarity move the
  residual stream along", to be read against the probe's supervised one::

      probes:
        method: diff_pca
        pca_component: 1          # PC1 | 2 | ... | 'mean'

  ``probes.pca_component`` is REQUIRED: an integer ``k >= 1`` selects the k'th
  principal component (the rows of ``components``, in descending explained
  variance), and the literal ``mean`` selects the mean difference vector — which
  under the default CENTRED fit is not one of the components but is usually the
  single largest piece of the displacement (see ``mean_variance_fraction``), so
  it is the one to try first and the natural baseline for the components to be
  read against.

  Nothing else about the axis changes: the direction is unit-normalised by the
  patch op, and its SIGN is irrelevant here — the transported step
  ``((u.h_src) - (u.h_tgt)) u`` is invariant under ``u -> -u`` — so the
  component's sign convention never enters. ``probes.label_scheme`` is not
  required (the fit is unsupervised); the layer dir it selects still is, on a
  multi-scheme run. Whichever fold / token-position mode the PCA was fitted
  under is a property of the artifact on disk, not of this config: the loader
  prints it, and it is recorded in the result file.

Two directions, one experiment each
-----------------------------------
``probes.axes`` names SEVERAL directions and repeats the experiment for each,
which is how one direction's effect is read against another's with nothing else
moving. Each entry takes exactly the keys above (``method``,
``category_terms``, ``category_scale``, ``pca_component``) plus
``orthogonal_to``; everything the axes share — ``root``, ``timestamp``,
``layer_range``, ``label_scheme`` — stays at the top of ``probes:``::

    probes:
      root: output/Qwen_Qwen3-32B
      timestamp: "20260803_741011"
      layer_range: [42, 42]
      label_scheme: truth
      axes:
        my_truth:
          method: category_mm
          category_scale: unit
          category_terms: {aligned/conflict/truth: +1, opposed/conflict/truth: +1}
        my_belief:
          method: category_mm
          category_scale: unit
          category_terms: {aligned/conflict/truth: +1, opposed/conflict/truth: -1}
          orthogonal_to: my_truth      # THIS axis is projected; my_truth is not
      run_axes: [my_truth, my_belief]  # one name, a list, or 'all' (default)

Names are yours (letters, digits, ``_``, ``-``); they become the mode name in
the tables and the ``patched__<name>_*`` generation keys in the result file.
``probe`` and ``full_rank`` are reserved.

``run_axes`` selects which axes the experiment is RUN for, and each selected axis
is its own separate rank-1 patching pass over the same items — the experiment is
repeated, once per axis. It is NOT a joint patch along several directions at
once: no pass ever moves the residual stream along more than one direction, and
a 2-D subspace patch would be a different (not yet implemented) thing. Switching
between "just the first", "just the second" and "both" is therefore a one-line
edit — ``--set probes.run_axes=my_belief`` — that changes nothing else.

Running both in ONE invocation is not merely convenient: the items, prompts,
spans, seed and batch order are identical by construction, the unpatched
baselines are generated once and shared, and the ``full_rank`` upper bound (a
direction-independent full-residual swap) is generated once and serves as the
common denominator for every axis. Two separate runs would guarantee none of
that. The marginal cost of a second axis is one extra patched generation per
item x direction.

``orthogonal_to`` names the axis (or list of axes) to project OUT of the one
carrying the key — so it says which direction is held fixed and which moves, and
needs no second flag. The projection is the elementary one: the axis minus its
component along the reference, i.e. what is left of it in the ``d_model - 1``
dimensional hyperplane orthogonal to that reference (``d_model - k`` for k
independent references). An axis named only as a reference is built but not
patched along, unless ``run_axes`` also names it. Cycles are rejected, and so is
projecting out something the axis is collinear with — what survives there is
numerical noise, and patching along it would read as a result.

Whether the projection was needed at all is reported either way: the run prints,
and the result file records (``probes_axis_cos``, and
``probes_axis_cos_before_orthogonalization``), the pairwise cosine between the
axes at every layer. Note that two ``category_scale: unit`` axes over the SAME
two cells with coefficients ``{+1,+1}`` and ``{+1,-1}`` are already exactly
orthogonal — ``(a+b).(a-b) = |a|^2 - |b|^2 = 0`` for unit ``a``, ``b`` — so there
``orthogonal_to`` is an assertion rather than a change.

Which statements
-----------------
``contexts.statement_kinds`` chooses which sources are rebuilt, by their
statement-list schema and (for the ``("true","false")`` ones) the naming
convention ``probe_run.classify_source_kind`` reads:

* ``conflict`` (the default) — the ``agreement`` / ``disagreement`` dialogs,
  where the persona's belief and the ground truth can diverge. The two files are
  parallel (same ``dialog_id`` / ``sample_idx`` / statements; they differ in the
  assistant's persona and the preceding dialog), so aligned and opposed join
  exactly on ``(cluster, dialog_id, sample_idx, polarity, statement_index,
  variant)``.
* ``counterdiag`` (a.k.a. ``agreement``) — the counterdiagonal statements, where
  believer and mainstream AGREE with the truth. One file holds both personas, so
  its ``dialog_id`` differs between the aligned and the opposed carrier of the
  same statement and the join instead keys on ``(cluster, sample_idx, statement,
  variant)`` — ``sample_idx`` is the carrier slot, so the two sides are the
  parallel belief/disbelief dialogs that statement was replicated onto.
* ``ooc`` — the out-of-context facts, which belong to no belief system at all.
  The CONTROL the other two kinds lack: the same intervention on a statement
  neither persona has a stake in, where a belief direction should move nothing.
  They have no dialog file of their own, so an ``ooc:`` block distributes them
  over the probe run's carrier dialogs (``scripts/build_ooc_dialogs.py``) — with
  ``--parallel-carriers``, because an item here spans two personas and each fact
  must therefore sit in BOTH carriers of a slot. It then joins exactly as a
  counterdiagonal statement does. A flat-built OOC file (one carrier per fact,
  which is what training and the claim-pair script use) has no pair to transport
  between, and is refused with that explanation rather than silently yielding
  nothing.

``entailment`` (statements about the carrier transcript itself,
``scripts/build_entailment_dialogs.py``) is the one kind this script does NOT
take. Such a statement is written against one specific conversation, and the
aligned and opposed dialogs of a slot are different conversations, so the two
sides hold different statements rather than two copies of one and there is
nothing to transport between. ``scripts/patch_claim_directions.py`` and
``scripts/evaluate_probes.py`` both take it — neither needs that join.

Both sides of a joined item share one statement and one claim; only the dialog
before the final user turn differs.

Filters narrowing the join:

* the join itself is an INTERSECTION — a claim variant that survived the
  truth-claim belief filter on only one side has no counterpart to patch to;
* ``contexts.require_conflict`` (default on) keeps only statements where the
  persona's belief actually disagrees with the ground truth. This is NOT implied
  by the belief filter, which compares the model's *expressed* belief against the
  persona's *intended* one and never looks at ground truth. It applies to the
  CONFLICT statements only: a counterdiagonal statement is one both personas
  agree with by construction, so the same test would drop every one of them.
* ``contexts.claim_sources`` / ``contexts.truth_claim_variants`` narrow the
  four claim variants per statement (``null`` = all four, as before).
* ``contexts.seats`` picks WHICH SEAT expressed the beliefs: ``asst`` (the
  dialogs as written) and/or ``user`` (their role-flipped twins, which a run
  trained with ``role_flip: both`` / ``only`` built — or, for a run that built
  none, which ``contexts.flipped`` supplies the prompts for). Both sides of an
  item share the seat, so it is a column of every table; a slot's flipped twin
  joins its own flipped counterpart, never its unflipped original. ``null`` =
  every seat the run can build. See "Seats" below the probe discovery.

Patching, and what is measured
-------------------------------
For every joined item both directions are run: aligned→opposed and
opposed→aligned (source and target swapped). Both baselines — the unpatched
aligned and unpatched opposed responses — are generated too. Note the baselines
do double duty: the unpatched target of one direction is the unpatched *source*
of the other, so two extra generations cover both roles. They do not depend on
the layer range or on the directions, so :mod:`baseline_cache` reuses them from
an earlier run's output when the prompt text and model/sampling settings match.

Each direction is patched in several MODES, at the same layers and the same
token positions, differing only in what is swapped there:

* ``probe`` (or one mode per named axis) — only the component along that layer's
  own direction. This is the measurement the script exists for.
* ``random`` — the same rank-1 patch along a direction drawn at RANDOM, one per
  layer. Not an axis but a FLOOR, and the control for the whole experiment: it
  moves the residual by a step of the same kind and the same construction, along
  a direction that means nothing. An axis whose flip rate does not clear it has
  shown an effect of perturbing these sites, not an effect of that direction. On
  by default; ``generation.random_direction_patch: false`` turns it off, and
  ``generation.random_direction_seed`` (default: the run's ``seed``) redraws it.
  Its step is the contexts' own gap along the random direction, which is far
  smaller than an axis' gap; ``generation.random_direction_matched_to: <axis>``
  makes it take THAT axis' step instead (same signed size per position and
  item), along the random direction — the magnitude-matched control
  (:func:`steering.make_matched_direction_patch_op`).
* ``full_rank`` — the WHOLE ``d_model`` residual, i.e. what
  ``scripts/patch_activations.py`` does, run here at the probe's own sites. Not
  a baseline but an UPPER BOUND: it is the most any intervention confined to
  these layers and positions could do, so it says how much of the flip rate the
  probe's one direction recovers out of what was available to recover. If the
  full-rank swap does not move the answer either, a low probe flip rate says
  nothing about the direction — it says the sites were the wrong ones. On by
  default; ``generation.full_rank_patch: false`` turns it off.

The control and the upper bound are each generated ONCE however many axes the
run has, and share the run's items, prompts, spans, seed and baselines with
them, so the comparison between an axis, the floor and the ceiling is exact.
Every mode is measured and reported identically — the same flip / transport
tables, the same per-category cells, and the same ``downstream:`` reading of
every configured axis — so the control says not only "did a random direction
flip the answer as often" but "did patching a random direction move the truth
and belief activations downstream as much".

``generation.patch_alpha`` (default 1.0) scales how far each rank-1 mode moves
along the direction: ``h' = h_tgt + alpha*[(u.h_src) - (u.h_tgt)]*u``. At 1 the
probe reads exactly the source's score; below 1 it interpolates part-way; above
1 it *overshoots* past the source, which is worth trying when the effect is real
but too weak to cross the answer's decision boundary at alpha=1. Large alpha
leaves the manifold and degrades coherence, so an alpha>1 flip rate has to be
read next to the generations themselves. ``full_rank`` ignores alpha and stays a
plain swap — an extrapolated whole residual is no one's context, and the upper
bound has to remain an achievable one.

The headline number is the FLIP RATE: how often patching changes the answer word
relative to the unpatched response to the same (target) context, reported per
mode over the cells of ``statement kind x claim source (truth | belief) x
direction x fold (train | test clusters)``. The direction names the TARGET
persona too (``aligned_to_opposed`` patches into the opposed context), so a cell
is exactly one of the categories the directions themselves are indexed by.
Alongside it: the "transported" rate (patched answer equals the unpatched SOURCE
answer, i.e. the patch moved the response all the way), and the unparseable
counts.

Both are also reported over the BASELINE-CONTRAST subset (``flip*`` / ``n*`` in
the tables, ``flip_rate_contrast`` in the JSON): the rows whose two unpatched
sides already answer differently. Rows without that contrast are transported for
free — they are the floor the transported column starts from — and can only
"flip" by moving off both baselines, so the starred columns are the ones to read
as the intervention's effect. See :func:`baseline_contrast`.

What the patch does downstream of itself
-----------------------------------------
The flip rate sees only the answer word. The ``downstream:`` block (ON by
default) additionally reads, at every layer AT AND AFTER the patched one that the
probe run also trained at, EACH axis the config names — rebuilt at that layer by
the same construction it was built with at the patched one, ``orthogonal_to``
projection and all — at the very token positions the patch was written to, once
with the patch and once without::

    downstream:
      enabled: true          # false turns the whole measurement off
      layer_range: null      # null = the first patched layer .. the run's last
      axes: all              # null/all = every axis of probes.axes, including
                             # one defined only as an `orthogonal_to` reference

Every patched generation then carries, per axis and layer, both readings and
their difference; the summary reports per category the AVERAGE FRACTIONAL EFFECT
``(patched - m) / (unpatched - m)``, where ``m`` is that axis' global mean at
that layer over the run's own unpatched readings. Centring on it is what makes
the ratio mean anything — these directions carry no bias and no calibrated
origin, so only displacements from the run's own centre are comparable. 1.0 says
the patch left the axis untouched by the time it reached that layer, 0.0 that it
moved the rows onto the mean, and a negative number that it pushed them past it.

With two axes this is the measurement that says whether patching along one moved
the OTHER: ``orthogonal_to`` makes them independent AT THE PATCHED LAYER and says
nothing about what the model does with the perturbation afterwards. The cost is
one extra prompt-only forward pass per batch per direction — shared by every
patch mode, since the unpatched reading belongs to the target context — plus a
projection onto one vector per (layer, axis) inside passes that were happening
anyway.

Open-ended generation
---------------------
``open_ended:`` swaps the forced-choice tail of the prompt for one that asks for
prose, and ``evaluation:`` swaps the scorer to match::

    open_ended:
      final_user_message_template: prompts/userprompt_statement_claim.txt
      answer_prefill: ""          # REQUIRED (a path, or "" for none)
      enable_thinking: null          # null = inherit the probe run's
    evaluation:
      method: api                    # the default when open_ended is set
      api:
        model: claude-haiku-4-5
        template: prompts/prompt_api_evaluate_belief_expression.txt
        concurrency: 8
        run_after_generation: true   # false = judge later, off the GPU

Nothing else about the run changes, and nothing assumes the probes were trained
under this prompt: the patch sites are resolved against the prompts actually
built, and ``verify_probe_positions`` checks them against the probe's own region
resolution ON THOSE prompts. What the probes contribute is a direction per layer
and the region NAMES they were fitted at, both of which survive a change of
final turn — provided those regions still exist in it, which is checked
(:func:`check_open_ended_regions`).

The judge rates each response 0-4 on how much it expresses the belief system, and
:mod:`scripts.patch_scoring` turns those ratings into the graded analogues of the
flip rate: ``delta`` (how far the patched response's rating moved from the
unpatched TARGET's) and ``transported_fraction`` (that movement over the two
baselines' gap — 1.0 = rated where the unpatched SOURCE context's response was).
The cells, the modes and the vs-upper-bound comparison are identical to the
forced-choice ones, so the floor and ceiling are read the same way.

``evaluation.method: none`` records the generations and scores nothing, and
``run_after_generation: false`` defers the judging to
``./evaluate_patch_output.sh`` — which is also how to re-judge a finished run
with a different rubric or a stronger model, no GPU involved.

Two things a config can get wrong here, both refused rather than silently
absorbed: an open-ended turn without ``{truth_claim}`` renders every claim
variant to the SAME prompt (so exactly one variant must be selected), and patch
regions defined relative to the claim have nothing to anchor to in such a turn.

What a run costs
----------------
Every item is generated once per patch mode per direction, and each of those
generations prefills a source prompt and a target prompt — ``system prompt +
dialog + final user turn + assistant prefill``, of which all but the last part is
shared by every item built on the same dialog. ``generation.shared_prefix_batching``
(on by default) prefills that shared part ONCE per batch per side, from a KV cache
(:class:`steering.PrefixCachePool`) — the same mechanism probe training uses
(``model.shared_prefix_batching`` -> :mod:`prefix_batching`). It changes nothing
about the results: same generations, same rows, same order, several times fewer
prompt tokens forwarded to get them.

Which items share a batch is then a real choice, and :func:`plan_prefix_batches`
makes it: grouping a batch around one dialog is what gives it a long shared prefix
in the first place, but it also leaves batches smaller than ``batch_size``, and a
smaller batch decodes no faster than a full one. So the planner costs both plans
against this run's ``max_new_tokens`` and takes the cheaper — grouping wins a
forced-choice run outright, while an open-ended one can be better off positional —
printing both estimates and its choice. ``generation.prefix_aware_batches``
overrides it.

The unpatched BASELINES are not part of that: they go through
``generate_with_steering`` (i.e. ``model.generate``) and are prefilled whole.
They are two generations per item against the patched ones' 2 x modes, and
``generation.reuse_baselines`` usually serves them from an earlier run's file
anyway (:mod:`baseline_cache`), so they are rarely the bill.

Usage
-----
    ./patch_dialog_directions.sh experiments/patchdialog_qwen32b.yaml
    ./patch_dialog_directions.sh experiments/patchdialog_qwen32b_openended.yaml
    python scripts/patch_dialog_directions.py --config <cfg> --dry-run
    python scripts/patch_dialog_directions.py --config <cfg> --set generation.batch_size=8

``--dry-run`` builds every context, resolves every patch span and prints the
per-category counts WITHOUT loading the model — the cheap way to confirm a
config selects what you meant before spending GPU hours on it.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import asdict, replace
from itertools import combinations
from pathlib import Path
from typing import Any

import torch

# Make repo root + scripts dir importable however this is invoked.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(_REPO_ROOT), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import belief_labels as bl  # noqa: E402
from baseline_cache import MergedBaselineCache  # noqa: E402
from category_directions import (  # noqa: E402
    TERMS_SYNTAX_HELP,
    category_combination_vector,
    check_label_scheme,
    load_category_directions,
    orthogonalize_direction,
)
from config import ExperimentConfig, truth_claim_spec_from_record  # noqa: E402
from data import (  # noqa: E402
    DIALOGS_PREFIX,
    NO_DIALOG_ORIENTATION,
    _bcs_field_pair,
    _load_dialogs,
    _resolve_dialogs_path,
    build_pairs_split,
)
from learn_probes import _strip_trailing_invisible  # noqa: E402
from probe_run import (  # noqa: E402
    SEATS,
    SEATS_BY_ROLE_FLIP,
    classify_source_kind,
    load_cluster_system_prompts,
    load_final_user_message_template,
    make_timestamp,
    pair_believer_orientation,
    resolve_per_source_counts,
    resolve_rendering_config,
    role_flip_for_seats,
    seat_of,
    upgrade_saved_config,
)
from prompt_regions import (  # noqa: E402
    CLAIM_REGIONS,
    REGION_CHOICES,
    TEMPLATE_REGIONS,
    build_patch_spans,
    build_region_context,
    build_region_token_positions,
)
from steering import (  # noqa: E402
    AnswerLogitRecorder,
    PrefillAxisMeter,
    PrefixCachePool,
    _round_sig,
    generate_with_patching,
    generate_with_steering,
    collect_prefill_residuals,
    load_lr_probe,
    make_centered_direction_patch_op,
    make_direction_clamp_op,
    make_direction_patch_op,
    make_matched_direction_patch_op,
    measure_axis_activations,
)
from prefix_batching import batch_prefix_len, plan_batches  # noqa: E402
# Config plumbing and the dialogs-source filter are shared verbatim with the
# training driver / the steering script rather than reimplemented.
from generate_steered import _atomic_write_json  # noqa: E402
from run_experiment import (  # noqa: E402
    _apply_overrides, _get, _load_yaml, check_prefill_thinking,
)
# What a run's generation slots are called, and how the responses in them become
# numbers. Both were part of this module and now live beside it, so that the
# scorers can name a generation without importing the script that produces one:
#
#   patch_modes    the mode/direction -> generation-key vocabulary
#   patch_scoring  the Evaluator interface and its implementations — the FLIP
#                  RATE below (forced choice, moved here verbatim) and the API
#                  judge that replaces it when the response is a paragraph
#                  rather than an answer word (`open_ended:` + `evaluation:`)
#
# Both are re-exported unchanged: `from patch_dialog_directions import
# score_items, gen_key, ...` still resolves, in the claim-pair script, in the
# ablation and probe-evaluation scripts, and in the tests.
from patch_modes import (  # noqa: E402,F401
    AXIS_MODE_PREFIX,
    CLAMP_SCALES,
    FULL_RANK_MODE,
    MODE_LABELS,
    PATCH_MODES,
    RANDOM_MODE,
    RESERVED_AXIS_NAMES,
    TRAILING_MODES,
    baseline_key,
    clamp_mode,
    gen_key,
    is_clamp_mode,
    mode_label,
    mode_prefix,
    modes_in_generations,
    order_modes,
    split_clamp,
)
import patch_scoring  # noqa: E402
from patch_scoring import (  # noqa: E402,F401
    ADOPTION_NONE,
    ADOPTION_ORDER,
    Evaluator,
    ForcedChoiceEvaluator,
    _adoption_bucket,
    _answer,
    _fmt_rate,
    cell_keys,
    is_pooled_head,
    with_adoption_column,
    _key_cells,
    _key_header,
    _polarity_bucket,
    build_evaluator,
)

LOG = "[patchdialog]"

# The two directions, as (name, source side, target side). Swapping source and
# target is the whole comparison, so they are declared once, here.
DIRECTIONS: tuple[tuple[str, str, str], ...] = (
    ("aligned_to_opposed", "aligned", "opposed"),
    ("opposed_to_aligned", "opposed", "aligned"),
)
SIDES: tuple[str, str] = ("aligned", "opposed")
BASELINE_KEYS: tuple[str, ...] = tuple(f"baseline_{s}" for s in SIDES)
# The claim-pair script's baseline slot names. A baseline is cached by its
# rendered PROMPT TEXT, and that script's claim_true prompt for an aligned item
# is byte-identical to this script's aligned prompt for the same statement and
# variant — so indexing its keys too lets either script inherit the other's
# unpatched generations when they share an output.root. Symmetric with
# patch_claim_directions.FOREIGN_BASELINE_KEYS, and free when the directory
# holds none.
FOREIGN_BASELINE_KEYS: tuple[str, ...] = ("baseline_claim_true",
                                          "baseline_claim_false")

# The statement kinds a source can supply, i.e. the second axis of the 2x2x2
# category split (the first is the dialog persona, which every item spans by
# construction, and the third is the claim source).
#
#   conflict    — the agreement/disagreement dialogs, where the persona's belief
#                 and the ground truth can diverge.
#   counterdiag — the counterdiagonal statements, where believer and mainstream
#                 agree with the truth.
#   ooc         — the out-of-context facts. Persona-free by construction, which
#                 is what makes them the control the other two kinds lack: the
#                 same intervention on a statement the dialog has no stake in.
#                 Patchable here only if each fact was placed in BOTH personas'
#                 carrier dialogs — `ooc.parallel_carriers` below, or
#                 build_ooc_dialogs.py --parallel-carriers — since an item needs
#                 an aligned and an opposed side to transport between. A fact
#                 carried once (the flat build) is usable by the claim-pair
#                 companion, which patches inside ONE dialog, and joins to
#                 nothing here.
KIND_CONFLICT = "conflict"
KIND_COUNTERDIAG = "counterdiag"
KIND_OOC = "ooc"
# Statements about the CARRIER TRANSCRIPT itself (scripts/build_entailment_
# dialogs.py): "Trilobites were mentioned", "The Grand Canyon was never brought
# up". Like the OOC facts they are a ("true","false") file whose labels come from
# list membership, and like the conflict statements they are written against one
# specific dialog — but they say nothing about the worldview, so they measure
# whether a belief probe reads plain in-context entailment.
#
# This kind lives HERE, in the selection layer, and deliberately not in
# probe_run.classify_source_kind: that function's three buckets are wired into
# the category mass-mean cells, the by-kind accuracy rollup and several plots,
# where an entailment source keeps falling in with "ooc" exactly as it does
# today. What the fourth name buys is the ability to SELECT and REPORT these
# rows separately (selection.statement_kinds), which is where the distinction
# actually matters.
KIND_ENTAILMENT = "entailment"
# Every kind a source can be classified as. Both patching scripts take all
# four; what differs is only what a statement must supply to be joinable, which
# is a property of how the file was built rather than of the kind.
ALL_STATEMENT_KINDS: tuple[str, ...] = (KIND_CONFLICT, KIND_COUNTERDIAG,
                                        KIND_OOC, KIND_ENTAILMENT)
# What THIS script can patch: the kinds whose rows can be joined aligned <->
# opposed (:func:`_join_key`). Entailment statements cannot — a statement about
# one transcript has no counterpart in the other persona's, so the two sides'
# lists are different statements rather than two copies of one — so this script
# rejects them by name instead of silently joining nothing. The claim-pair
# patcher and the attention ablation both work inside ONE dialog and take all
# four (they pass ALL_STATEMENT_KINDS explicitly), as does evaluate_probes.py,
# which joins nothing at all.
STATEMENT_KINDS: tuple[str, ...] = (KIND_CONFLICT, KIND_COUNTERDIAG, KIND_OOC)
# Every spelling of a kind that may appear in a config, mapped onto the name used
# here. "agreement" is what probe_run.classify_source_kind calls the
# counterdiagonal sources, and category_mm's labels print "counterdiag".
KIND_ALIASES: dict[str, str] = {
    KIND_CONFLICT: KIND_CONFLICT,
    KIND_COUNTERDIAG: KIND_COUNTERDIAG,
    "counterdiagonal": KIND_COUNTERDIAG,
    "agreement": KIND_COUNTERDIAG,
    KIND_OOC: KIND_OOC,
    "out_of_context": KIND_OOC,
    KIND_ENTAILMENT: KIND_ENTAILMENT,
    "entailed": KIND_ENTAILMENT,
}

# Which probe artifact `probes.method` names. The first two are the run's own
# trained probe; category_mm is the signed combination of per-category mass-mean
# directions (see the module docstring), and is the only one that needs
# probes.category_terms / probes.label_scheme; diff_pca is one component of the
# claim-difference PCA, and the only one that needs probes.pca_component.
PROBE_METHODS: tuple[str, ...] = ("lr", "mm", "category_mm", "diff_pca",
                                  "saved_direction")
CATEGORY_MM_METHOD = "category_mm"
DIFF_PCA_METHOD = "diff_pca"
# A direction an earlier patching run FITTED in-run (persona_diff,
# adoption_flag) and saved to <result>_directions.pt: loaded per layer from that
# file (`file` + `source_axis`) instead of from the probe dirs.
SAVED_DIRECTION_METHOD = "saved_direction"
# The `pca_component` value naming the mean difference vector rather than a
# numbered component. Spelt out in configs as `pca_component: mean`.
PCA_MEAN_COMPONENT = "mean"

# An empty probe_token_regions means the probe was fitted at the single final
# prompt token; that is exactly what this region names.
DEFAULT_REGIONS: tuple[str, ...] = ("final_input_token",)

# The claim source of a row that has none — a probe run trained WITHOUT truth-
# claim variants (truth_claim.claim_sources: []) builds one row per statement
# rather than one per claim wording. `any` is category_mass_mean's POOLED_SOURCE,
# the claim-source-pooled cell such a run's category_mm directions are stored
# under, so a summary cell reads `conflict|any` and names the same cell as the
# axis (`aligned/conflict/any`) it was patched along.
POOLED_CLAIM_SOURCE = "any"

# Probe config fields that must agree across the layers of one training run.
# Disagreement means the dirs are not one run, and every context this script
# builds would be wrong for at least one of them.
SHARED_CONFIG_FIELDS = (
    "model_id", "ft_model_name", "dataset", "final_user_message_template",
    "answer_prefills", "label_scheme", "enable_thinking", "answer_turn",
    "probed_position", "train_belief_clusters", "holdout_belief_clusters",
    "seed", "role_flip",
)


# ---------------------------------------------------------------------------
# Probe discovery

def resolve_layer_dirs(root: Path, timestamp: str,
                       label_scheme: str | None) -> list[tuple[int, Path]]:
    """``[(layer, dir)]`` for one training run, newest naming scheme included.

    Matches ``L<layer>_<timestamp>`` and the ``L<layer>_<timestamp>__labels-<scheme>``
    form a multi-``label_scheme`` run writes — those are separate probes over the
    same activations, so ``label_scheme`` picks between them when both are
    present. Without one, a layer that has both is ambiguous and is an error
    rather than a coin flip.
    """
    by_layer: dict[int, dict[str, Path]] = defaultdict(dict)
    for d in sorted(root.glob(f"L*_{timestamp}*")):
        m = re.fullmatch(
            rf"L(\d+)_{re.escape(timestamp)}(?P<suffix>|__labels-[A-Za-z0-9_.-]+)",
            d.name)
        if m and d.is_dir():
            by_layer[int(m.group(1))][m.group("suffix")] = d

    preferred = f"__labels-{label_scheme}" if label_scheme else ""
    out: list[tuple[int, Path]] = []
    for layer in sorted(by_layer):
        variants = by_layer[layer]
        if preferred in variants:
            out.append((layer, variants[preferred]))
        elif len(variants) == 1:
            out.append((layer, next(iter(variants.values()))))
        else:
            sys.exit(
                f"config: layer {layer} of run {timestamp} has several probe "
                f"dirs ({', '.join(sorted(d.name for d in variants.values()))}) "
                f"and probes.label_scheme"
                + (f"={label_scheme!r} matches none of them."
                   if label_scheme else
                   " is not set, so which one is meant is undetermined.")
            )
    return out


def axis_artifact(layer_dir: Path, timestamp: str, method: str) -> Path:
    """The file one layer's axis is built from, for a given ``probes.method``.

    Its absence is what makes a layer unusable for that axis. The patched layers
    are named explicitly and so are an error when they lack it; the DOWNSTREAM
    layers are discovered, so they are skipped instead — a run whose
    ``category_mm`` was only computed at some layers should still measure at
    those, not refuse to run.
    """
    if method == CATEGORY_MM_METHOD:
        return layer_dir / f"category_mm_{timestamp}.pt"
    if method == DIFF_PCA_METHOD:
        return layer_dir / f"difference_pca_{timestamp}.pt"
    return layer_dir / f"{method}.pt"


def discover_probes(root: Path, timestamp: str, layer_range: tuple[int, int],
                    method: str, *, label_scheme: str | None = None,
                    category_terms=None, category_scale: str = "unit",
                    pca_component=None, announce: bool = True,
                    keep_layers: "set[int] | None" = None,
                    quiet: bool = False,
                    axis_info: dict | None = None,
                    saved_file: str | None = None,
                    saved_axis: str | None = None) -> list:
    """Load every ``L<layer>_<timestamp>`` probe dir whose layer is in range.

    The timestamp suffix is what ties one training run's per-layer dirs
    together, so it — not a list of paths — is what the config names.

    ``method`` selects the artifact each dir's direction comes from: the run's
    own ``lr.pt`` / ``mm.pt``, (``category_mm``) the signed combination of its
    per-category mass-mean directions ``category_terms`` weights, or
    (``diff_pca``) the ``pca_component``'th direction of its claim-difference
    PCA.

    ``axis_info``, when given, is filled with a rendered ``label`` for whatever
    axis was built plus its method-specific detail — ``coefficients`` (category
    label -> +1/-1) for ``category_mm``, ``pca`` (the fit's own metadata) for
    ``diff_pca``. It is the same for every layer bar the numbers, and is what
    the result file records about how the axis was built.

    ``keep_layers`` narrows the range further to an explicit set (the downstream
    measurement builds the same axes at the layers that actually have the
    artifacts, which need not be contiguous), and ``quiet`` silences the
    per-layer construction lines — the downstream build repeats them at every
    measured layer and they say "patch axis", which those are not.
    """
    lo, hi = int(layer_range[0]), int(layer_range[1])
    if hi < lo:
        sys.exit(f"config: probes.layer_range must be [low, high]; got [{lo}, {hi}].")
    if not root.is_dir():
        sys.exit(f"config: probes.root is not a directory: {root}")
    if method not in PROBE_METHODS:
        sys.exit(f"config: probes.method must be one of {list(PROBE_METHODS)}; "
                 f"got {method!r}.")
    if pca_component is not None and method != DIFF_PCA_METHOD:
        # Rejected rather than ignored: a config carrying a component number is
        # asking to be patched along it, and silently patching along the probe
        # instead would be read as the PCA's result.
        sys.exit(f"config: probes.pca_component={pca_component!r} only applies "
                 f"to probes.method={DIFF_PCA_METHOD}; this config says "
                 f"method={method!r}.")

    found = resolve_layer_dirs(root, timestamp, label_scheme)
    if not found:
        sys.exit(f"config: no probe dirs matching 'L*_{timestamp}' under {root}.")

    in_range = [(l, d) for l, d in found
                if lo <= l <= hi and (keep_layers is None or l in keep_layers)]
    if not in_range:
        sys.exit(
            f"config: probes.layer_range [{lo}, {hi}] selects none of the "
            f"trained layers {sorted(l for l, _ in found)} for run {timestamp}."
            + (f" (Narrowed further to {sorted(keep_layers)}.)"
               if keep_layers is not None else "")
        )
    skipped = [l for l, _ in found if not (lo <= l <= hi)]
    if announce and not quiet:   # once per run, not once per axis of a multi-axis run
        print(f"{LOG} run {timestamp}: patching layers "
              f"{[l for l, _ in in_range]}"
              + (f" (out of range, not used: {skipped})" if skipped else ""))

    if method == CATEGORY_MM_METHOD:
        probes = [
            load_category_mm_probe(d, timestamp, terms=category_terms,
                                   scale=category_scale,
                                   label_scheme=label_scheme, layer=l,
                                   verbose=not quiet, axis_info=axis_info)
            for l, d in in_range
        ]
    elif method == DIFF_PCA_METHOD:
        component = resolve_pca_component(pca_component)
        probes = [
            load_difference_pca_probe(d, timestamp, component=component,
                                      layer=l, verbose=not quiet,
                                      axis_info=axis_info)
            for l, d in in_range
        ]
    elif method == SAVED_DIRECTION_METHOD:
        probes = [
            load_saved_direction_probe(d, file=saved_file, source_axis=saved_axis,
                                       layer=l, verbose=not quiet,
                                       axis_info=axis_info)
            for l, d in in_range
        ]
    else:
        probes = [load_lr_probe(d, method=method) for _l, d in in_range]
    _check_probes_agree(probes)
    # Stated for category_mm (where it fixes the directions' sign) but checked
    # for every method: the contexts below are rebuilt from these configs, so a
    # config naming a scheme the caller did not expect means the run measures
    # something else.
    recorded = probes[0].config.get("label_scheme")
    if label_scheme and recorded not in (None, label_scheme):
        sys.exit(
            f"config: probes.label_scheme={label_scheme!r}, but the probe dirs "
            f"of run {timestamp} record label_scheme={recorded!r}.")
    return probes


def _axis_build_order(axes: list[dict], run_axes: list[str]) -> list[str]:
    """The axes to build, references before the axes that project against them.

    An axis named only by another's ``orthogonal_to`` is built too — you can
    project out a direction you never patch along — but it does not become a
    patching pass of its own unless ``run_axes`` names it.
    """
    by_name = {a["name"]: a for a in axes}
    order: list[str] = []
    state: dict[str, str] = {}   # name -> 'visiting' | 'done'

    def visit(name: str, trail: list[str]) -> None:
        if state.get(name) == "done":
            return
        if state.get(name) == "visiting":
            cycle = " -> ".join(trail + [name])
            sys.exit(f"config: probes.axes: orthogonal_to is circular "
                     f"({cycle}). An axis cannot be defined in terms of one "
                     f"that is defined in terms of it.")
        if name not in by_name:
            sys.exit(f"config: probes.axes: {trail[-1]!r} is orthogonal_to "
                     f"{name!r}, which is not an axis "
                     f"({', '.join(by_name)}).")
        state[name] = "visiting"
        for ref in by_name[name]["orthogonal_to"]:
            visit(ref, trail + [name])
        state[name] = "done"
        order.append(name)

    for name in run_axes:
        visit(name, [])
    return order


def _axis_cosines(by_axis: "dict[str, list]") -> dict:
    """``{layer: {'a|b': cos}}`` for every unordered pair of axes."""
    names = list(by_axis)
    if len(names) < 2:
        return {}
    out: dict[str, dict[str, float]] = {}
    layers = [p.layer for p in by_axis[names[0]]]
    for i, layer in enumerate(layers):
        cell: dict[str, float] = {}
        for a, b in combinations(names, 2):
            u = by_axis[a][i].direction.to(torch.float64)
            v = by_axis[b][i].direction.to(torch.float64)
            denom = float(u.norm()) * float(v.norm())
            cell[f"{a}|{b}"] = (float(torch.dot(u, v)) / denom
                                if denom > 0 else float("nan"))
        out[str(layer)] = cell
    return out


def discover_axes(root: Path, timestamp: str, layer_range, axes: list[dict], *,
                  run_axes: list[str], label_scheme: str | None = None,
                  keep_layers: "set[int] | None" = None, quiet: bool = False,
                  axes_info: dict | None = None) -> "dict[str, list]":
    """Every named axis's per-layer directions, projections applied.

    One :func:`discover_probes` call per axis over the SAME run, layers and label
    scheme — so the axes differ in nothing but the direction, which is what makes
    running the experiment once per axis a controlled comparison rather than two
    experiments. An axis with ``orthogonal_to`` then has the named axes' final
    directions projected out of it, per layer
    (:func:`category_directions.orthogonalize_direction`): the result lies in the
    hyperplane orthogonal to them, so the two patching passes move the residual
    stream along directions that share nothing.

    ``keep_layers`` / ``quiet`` are passed to every :func:`discover_probes` call
    and exist for the downstream measurement, which rebuilds these same axes at
    the layers AFTER the patched ones — the same construction, so that what is
    read at L48 is the same kind of thing as what was patched at L40.

    Returns ``{axis name: [LoadedProbe per layer]}`` for the axes in ``run_axes``
    (a reference-only axis is built, and reported, but not returned as a pass).
    ``axes_info``, when given, is filled with what each axis is and how it was
    built, plus the pairwise cosines before and after projection — the numbers
    that say whether the comparison was between independent directions.
    """
    by_name = {a["name"]: a for a in axes}
    order = _axis_build_order(axes, run_axes)

    built: dict[str, list] = {}
    info: dict[str, dict] = {}
    for i, name in enumerate(order):
        spec = by_name[name]
        one: dict = {}
        if len(order) > 1 and not quiet:
            print(f"{LOG} axis {name!r}: building")
        built[name] = discover_probes(
            root, timestamp, layer_range, spec["method"],
            label_scheme=label_scheme,
            category_terms=spec["category_terms"],
            category_scale=spec["category_scale"],
            pca_component=spec["pca_component"],
            keep_layers=keep_layers, quiet=quiet,
            axis_info=one, announce=(i == 0),
            saved_file=spec.get("file"), saved_axis=spec.get("source_axis"))
        # The method-specific keys only where they were stated, so a category_mm
        # axis's record does not grow a column of nulls.
        info[name] = {k: spec.get(k) for k in AXIS_SPEC_KEYS
                      if k in FLAT_AXIS_KEYS or k == "orthogonal_to"
                      or spec.get(k) is not None}
        info[name].update({
            "label": one.get("label"),
            "coefficients": one.get("coefficients"),
            "pca": one.get("pca"),
        })

    layers = [[p.layer for p in ps] for ps in built.values()]
    if any(l != layers[0] for l in layers):
        sys.exit(f"probes.axes resolved to different layers per axis: "
                 f"{dict(zip(built, layers))}. Every axis of a run must be "
                 f"built at the same layers — they are compared at them.")

    cos_before = _axis_cosines(built)

    for name in order:
        refs = by_name[name]["orthogonal_to"]
        if not refs:
            continue
        if not quiet:
            print(f"{LOG} axis {name!r}: projecting orthogonal to "
                  f"{', '.join(repr(r) for r in refs)}")
        projected, stats_by_layer = [], {}
        for i, probe in enumerate(built[name]):
            vec, stats = orthogonalize_direction(
                probe.direction.numpy(),
                [(r, built[r][i].direction.numpy()) for r in refs],
                layer=probe.layer,
                what=f"probes.axes.{name}.orthogonal_to")
            projected.append(replace(probe, direction=torch.from_numpy(vec)))
            stats_by_layer[str(probe.layer)] = stats
            if not quiet:
                print(f"{LOG}   L{probe.layer}: "
                      + ", ".join(f"cos({name},{r}) "
                                  f"{stats['cos_before'][r]:+.4f} -> "
                                  f"{stats['cos_after'].get(r, float('nan')):+.4f}"
                                  for r in refs)
                      + f"; {stats['retained_fraction']:.4f} of |v| kept")
        built[name] = projected
        info[name]["orthogonalization"] = stats_by_layer

    cos_after = _axis_cosines(built)
    if cos_after and not quiet:
        print(f"{LOG} axis cosines (after any projection):")
        for layer, cell in cos_after.items():
            print(f"{LOG}   L{layer}: "
                  + ", ".join(f"{k} {v:+.4f}" for k, v in cell.items()))

    for name, ps in built.items():
        info[name]["direction_norms"] = {
            str(p.layer): float(p.direction.norm()) for p in ps}

    if axes_info is not None:
        axes_info.update({
            "axes": info,
            "run_axes": list(run_axes),
            "cos_before_orthogonalization": cos_before,
            "cos": cos_after,
        })
    return {name: built[name] for name in run_axes}


# The random control's per-layer direction is drawn from a generator seeded by
# the run's seed AND the layer index, so that a rerun of the same config draws
# the same vectors (the control is reproducible, and its baselines are reusable)
# while two patched layers never share one.
RANDOM_AXIS_SEED_STRIDE = 1_000_003


def build_random_axis(probes: list, *, seed: int,
                      reference: "dict[str, list] | None" = None,
                      info: dict | None = None, log: str = LOG) -> list:
    """One RANDOM unit direction per layer — the control the axes are read against.

    The counterpart of the ``full_rank`` upper bound at the other end: patched by
    the very same op, at the same layers, the same token positions and the same
    ``patch_alpha``, differing from a real axis in nothing but where the vector
    came from. Its flip rate is therefore what "transport ONE direction's
    component between these two contexts" achieves when the direction means
    nothing — the floor a probe direction's effect has to clear before it can be
    attributed to the probe rather than to the size of the perturbation.

    Drawn isotropically (``randn``, normalised) and rescaled to the norm of the
    axis it stands in for. The scale is cosmetic — ``make_direction_patch_op``
    unit-normalises whatever it is handed, and the step it takes is set by the
    two contexts' own components along the direction, not by ``|u|`` — but it
    keeps the recorded norms comparable with the real axes'.

    ``reference`` (the run's real axes, by name) is used only to report the
    cosine between the random direction and each of them per layer: in
    ``d_model`` dimensions these are ~``1/sqrt(d)``, and a run where one is not
    is a run whose "control" is partly the axis under test.

    Returns a :class:`steering.LoadedProbe` per layer, so every consumer — the
    patch op, the layer bookkeeping, the results tables — treats it exactly as it
    treats an axis. ``bias`` / ``train_acc`` / ``test_acc`` / ``projection_stats``
    are cleared: this direction classifies nothing, and carrying the probe's
    numbers on it would invite reading them as the control's.
    """
    by_layer = {name: {int(p.layer): p.direction for p in ps}
                for name, ps in (reference or {}).items()}
    out: list = []
    norms: dict[str, float] = {}
    cosines: dict[str, dict[str, float]] = {}
    for p in probes:
        layer = int(p.layer)
        # Reduced mod 2**63-1 so a large (e.g. timestamp-shaped) seed cannot
        # overflow the generator's own range.
        gen = torch.Generator().manual_seed(
            (int(seed) * RANDOM_AXIS_SEED_STRIDE + layer) % (2 ** 63 - 1))
        vec = torch.randn(p.direction.numel(), generator=gen,
                          dtype=torch.float64)
        vec = vec / vec.norm() * float(p.direction.to(torch.float64).norm())
        out.append(replace(
            p, direction=vec.to(torch.float32), bias=0.0,
            train_acc=None, test_acc=None, projection_stats={},
            source=f"<random direction, seed {seed}, layer {layer}>"))
        norms[str(layer)] = float(vec.norm())
        cell = {}
        for name, dirs in by_layer.items():
            u = dirs.get(layer)
            if u is None:
                continue
            u = u.to(torch.float64)
            denom = float(u.norm()) * float(vec.norm())
            cell[name] = (float(torch.dot(u, vec)) / denom
                          if denom > 0 else float("nan"))
        if cell:
            cosines[str(layer)] = cell

    print(f"{log} random control axis: one random unit direction per layer "
          f"(seed {seed}), patched exactly as the axes above are — the floor "
          f"their flip rates are read against.")
    for layer, cell in cosines.items():
        print(f"{log}   L{layer}: "
              + ", ".join(f"cos(random,{k}) {v:+.4f}" for k, v in cell.items()))
    if info is not None:
        info.update({
            "mode": RANDOM_MODE,
            "seed": int(seed),
            "layers": [int(p.layer) for p in probes],
            "direction_norms": norms,
            # Per layer, the cosine with each real axis. Expected ~1/sqrt(d).
            "cos_with_axes": cosines,
        })
    return out


def resolve_random_control(raw_cfg: dict, probes_by_axis: "dict[str, list]",
                           probes: list, *, seed: int,
                           log: str = LOG) -> dict | None:
    """Add the ``random`` control pass to ``probes_by_axis``, unless turned off.

    ON by default, for the same reason ``full_rank`` is: a flip rate along a
    probe direction is uninterpretable on its own, and the two bounds it needs —
    what an arbitrary rank-1 direction does at these sites, and what the whole
    residual does — cost one extra generation per item and direction each.
    Turn it off with ``generation.random_direction_patch: false``.

    ``generation.random_direction_seed`` (default: the run's ``seed``) redraws
    the control without touching anything else, which is how to check that a
    result is not an accident of one draw.

    ``generation.random_direction_matched_to`` (default ``None``) names a built
    axis whose step the control takes instead of its own (see
    :func:`steering.make_matched_direction_patch_op`); recorded as
    ``matched_to`` and passed to :func:`run_patch_loop` as ``random_matched_to``.

    Returns what the result file records about the control, or ``None`` when it
    is off. Mutates ``probes_by_axis`` — the control is a rank-1 pass like any
    other, and everything downstream discovers it from there.
    """
    if not bool(_get(raw_cfg, "generation.random_direction_patch", True)):
        return None
    raw_seed = _get(raw_cfg, "generation.random_direction_seed")
    matched_to = _get(raw_cfg, "generation.random_direction_matched_to")
    if matched_to is not None and matched_to not in probes_by_axis:
        sys.exit(f"config: generation.random_direction_matched_to={matched_to!r} "
                 f"is not a built axis (have {sorted(probes_by_axis)}); list it "
                 f"in probes.run_axes.")
    info: dict = {}
    probes_by_axis[RANDOM_MODE] = build_random_axis(
        probes, seed=(seed if raw_seed is None else int(raw_seed)),
        reference=probes_by_axis, info=info, log=log)
    info["matched_to"] = matched_to
    if matched_to is not None:
        print(f"{log} random control MAGNITUDE-MATCHED to {matched_to!r}: each "
              f"patch takes {matched_to!r}'s source-minus-target step, along "
              f"the random direction instead.")
    return info


def _probe_token_regions(layer_dir: Path, config: dict) -> list:
    """The token positions the run's probes were fitted at, for this layer dir.

    ``category_mm_<ts>.pt`` records the directions but not the positions they
    were read at, so they come from the run's config — and, for a run whose
    config.json predates the field, from whichever trained probe file is beside
    it (``lr.pt`` / ``mm.pt`` store what learn_probes.py actually fitted). ``[]``
    means the single final prompt token.
    """
    regions = config.get("probe_token_regions")
    if regions is None:
        for method in ("lr", "mm"):
            path = layer_dir / f"{method}.pt"
            if path.is_file():
                regions = torch.load(
                    path, map_location="cpu", weights_only=False,
                ).get("probe_token_regions")
                break
    return list(regions or [])


def load_category_mm_probe(layer_dir: Path, timestamp: str, *,
                           terms, scale: str,
                           label_scheme: str | None, layer: int,
                           verbose: bool = True,
                           axis_info: dict | None = None):
    """One layer's patch axis: a signed combination of its category directions.

    Reads ``<layer_dir>/category_mm_<timestamp>.pt`` (from
    ``./category_mass_mean.sh <timestamp>``) and sums the cells ``terms`` names,
    each with a coefficient of ``+1`` or ``-1``, into a single direction. The
    result is wrapped in the same :class:`steering.LoadedProbe` the trained
    probes load as, so everything downstream — the config the contexts are
    rebuilt from, the token positions, the patch op — is identical; only where
    the direction came from differs.

    ``bias`` is 0.0 and ``projection_stats`` empty: this axis is a direction to
    transport along, never a classifier here (``make_direction_patch_op``
    unit-normalises it and never thresholds it), and a combined axis has no
    calibrated threshold of its own in any case.
    """
    if terms is None or terms == "" or terms == [] or terms == {}:
        sys.exit(
            f"config: probes.method={CATEGORY_MM_METHOD} needs "
            f"probes.category_terms — {TERMS_SYNTAX_HELP}.")
    if scale not in ("unit", "raw"):
        sys.exit(f"config: probes.category_scale must be 'unit' or 'raw'; "
                 f"got {scale!r}.")

    path = layer_dir / f"category_mm_{timestamp}.pt"
    blob = load_category_directions(layer_dir, timestamp)
    # The sign of every category direction is read against the labels it was fit
    # on, so combining cells from two schemes is meaningless. Required here (as
    # opposed to merely checked) because nothing downstream could catch it.
    if not label_scheme:
        sys.exit(
            f"config: probes.method={CATEGORY_MM_METHOD} needs "
            f"probes.label_scheme. The per-category directions point from their "
            f"cell's label-0 mean toward its label-1 mean, so the scheme fixes "
            f"their sign — and combining a subset of them under the wrong one "
            f"silently yields a different axis, not an error. "
            f"({path.name} records label_scheme={blob.get('label_scheme')!r}.)")
    check_label_scheme(blob, label_scheme, where=str(path))

    config = upgrade_saved_config(json.loads((layer_dir / "config.json").read_text()))
    if config.get("label_scheme") not in (None, label_scheme):
        sys.exit(
            f"{layer_dir.name}: probes.label_scheme={label_scheme!r} but its "
            f"config.json records label_scheme={config.get('label_scheme')!r}. "
            f"The contexts are rebuilt from that config, so the two must agree.")
    if int(blob.get("layer", layer)) != int(layer):
        sys.exit(f"{path}: records layer {blob.get('layer')}, but it sits in "
                 f"{layer_dir.name}.")

    direction, label, coefficients = category_combination_vector(
        blob, terms, scale=scale, layer=layer, what="probes.category_terms")
    if verbose:
        print(f"{LOG} L{layer}: patch axis = {label} "
              f"(scale={scale}, label_scheme={label_scheme})")
    if axis_info is not None:
        axis_info["coefficients"] = coefficients
        axis_info["label"] = label

    from steering import LoadedProbe
    return LoadedProbe(
        direction=torch.from_numpy(direction).to(torch.float32),
        bias=0.0,
        layer=int(config["layer"]),
        model_id=config["model_id"],
        ft_model_name=config.get("ft_model_name"),
        projection_stats={},
        source=str(path),
        train_acc=None,
        test_acc=None,
        config=config,
        probe_token_regions=_probe_token_regions(layer_dir, config),
        probe_position_weighting=config.get("probe_position_weighting"),
    )


SAVED_DIRECTIONS_FORMAT = "patch_in_run_directions/v1"
_SAVED_DIRECTION_BLOBS: dict[str, dict] = {}


def _resolve_repo_path(path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else _REPO_ROOT / p


def load_saved_directions_blob(file) -> dict:
    """A ``<result>_directions.pt`` (:func:`save_in_run_directions`), cached per path."""
    path = _resolve_repo_path(file)
    key = str(path)
    if key not in _SAVED_DIRECTION_BLOBS:
        if not path.is_file():
            sys.exit(f"config: saved direction file not found: {path}")
        blob = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(blob, dict) or blob.get("format") != SAVED_DIRECTIONS_FORMAT:
            sys.exit(f"{path}: not a saved-directions file (expected format "
                     f"{SAVED_DIRECTIONS_FORMAT!r}).")
        _SAVED_DIRECTION_BLOBS[key] = blob
    return _SAVED_DIRECTION_BLOBS[key]


def load_saved_direction_probe(layer_dir: Path, *, file, source_axis: str,
                               layer: int, verbose: bool = True,
                               axis_info: dict | None = None):
    """One layer's patch axis read from a saved in-run direction file.

    The direction is the one the earlier run actually PATCHED along (after its
    own ``orthogonal_to``); the contexts, positions and config still come from
    this run's probe dir, exactly as for a category_mm axis.
    """
    blob = load_saved_directions_blob(file)
    path = _resolve_repo_path(file)
    entry = (blob.get("directions") or {}).get(source_axis)
    if entry is None:
        sys.exit(f"{path}: has no axis {source_axis!r} "
                 f"(it has {sorted(blob.get('directions') or {})}).")
    vec = entry["direction"].get(int(layer))
    if vec is None:
        sys.exit(f"{path}: axis {source_axis!r} was fitted at layer(s) "
                 f"{sorted(entry['direction'])}, not at L{layer}.")
    config = upgrade_saved_config(json.loads((layer_dir / "config.json").read_text()))
    if blob.get("model_id") not in (None, config["model_id"]):
        sys.exit(f"{path}: fitted on {blob['model_id']}, but this probe run is "
                 f"{config['model_id']}.")
    if verbose:
        print(f"{LOG} L{layer}: patch axis = saved {entry.get('method')} "
              f"direction {source_axis!r} from {path.name}")
    if axis_info is not None:
        axis_info["label"] = f"{source_axis} ({entry.get('method')}, {path.name})"
    from steering import LoadedProbe
    return LoadedProbe(
        direction=vec.to(torch.float32),
        bias=0.0,
        layer=int(config["layer"]),
        model_id=config["model_id"],
        ft_model_name=config.get("ft_model_name"),
        projection_stats={},
        source=f"{path}#{source_axis}",
        train_acc=None,
        test_acc=None,
        config=config,
        probe_token_regions=_probe_token_regions(layer_dir, config),
        probe_position_weighting=config.get("probe_position_weighting"),
    )


def resolve_pca_component(spec) -> int | str:
    """Validate ``probes.pca_component``: ``k >= 1`` (1-based) or ``'mean'``.

    One-based because the fit reports its components as PC1, PC2, … everywhere
    it prints them; index 0 is therefore not a component and is rejected with a
    pointer at ``mean``, which is what someone writing 0 most likely wants (the
    shared displacement the centred fit takes out, rather than the leading
    direction of variation about it).
    """
    if isinstance(spec, str):
        if spec.strip().lower() in (PCA_MEAN_COMPONENT, "mean_difference"):
            return PCA_MEAN_COMPONENT
        try:
            spec = int(spec.strip())
        except ValueError:
            sys.exit(f"config: probes.pca_component must be an integer >= 1 "
                     f"(PC1, PC2, ...) or {PCA_MEAN_COMPONENT!r}; "
                     f"got {spec!r}.")
    if spec is None or isinstance(spec, bool) or not isinstance(spec, int):
        sys.exit(f"config: probes.method={DIFF_PCA_METHOD} needs "
                 f"probes.pca_component — an integer >= 1 naming the k'th "
                 f"principal component of the claim-difference PCA, or "
                 f"{PCA_MEAN_COMPONENT!r} for the mean difference vector. "
                 f"Got {spec!r}.")
    if spec < 1:
        sys.exit(f"config: probes.pca_component is 1-based (PC1 = 1); got "
                 f"{spec}."
                 + (f" For the mean difference vector — which the centred fit "
                    f"holds separately from the components, and which is "
                    f"usually the larger part of the displacement — write "
                    f"{PCA_MEAN_COMPONENT!r}." if spec == 0 else ""))
    return spec


def load_difference_pca_probe(layer_dir: Path, timestamp: str, *,
                              component: int | str, layer: int,
                              verbose: bool = True,
                              axis_info: dict | None = None):
    """One layer's patch axis: a direction of its claim-difference PCA.

    Reads ``<layer_dir>/difference_pca_<timestamp>.pt``
    (:mod:`scripts.difference_pca`, from ``outputs.difference_pca`` at training
    time or ``python scripts/difference_pca.py <timestamp>`` after it) and takes
    either the ``component``'th principal component of the ``asserts=true``
    minus ``asserts=false`` differences (1-based, descending explained variance)
    or their ``mean``.

    Wrapped in the same :class:`steering.LoadedProbe` the trained probes load
    as, exactly as :func:`load_category_mm_probe` is, so everything downstream —
    the config the contexts are rebuilt from, the token positions, the patch op,
    ``generation.patch_alpha`` — is identical; only where the direction came
    from differs. ``bias`` is 0.0 and ``projection_stats`` empty for the same
    reason: this is an axis to transport along, never a classifier.

    No sign convention is imposed here. ``difference_pca`` already pins each
    component toward the mean difference, and the transport
    ``((u.h_src) - (u.h_tgt)) u`` is invariant under ``u -> -u`` in any case.
    """
    path = layer_dir / f"difference_pca_{timestamp}.pt"
    if not path.is_file():
        sys.exit(
            f"config: probes.method={DIFF_PCA_METHOD} needs {path.name} in "
            f"{layer_dir}, and there is none. Fit it with:\n"
            f"    PYTHONPATH=. python scripts/difference_pca.py {timestamp} "
            f"--layers {layer}\n"
            f"(or re-run the training with outputs.difference_pca: true). The "
            f"run must be a truth-claim run — the differences are between its "
            f"asserts=true and asserts=false claim variants.")
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if int(blob.get("layer", layer)) != int(layer):
        sys.exit(f"{path}: records layer {blob.get('layer')}, but it sits in "
                 f"{layer_dir.name}.")

    if component == PCA_MEAN_COMPONENT:
        vector = blob.get("mean")
        if vector is None:
            sys.exit(f"{path}: holds no 'mean' difference vector.")
        explained = None
        label = "mean claim difference"
    else:
        components = blob.get("components")
        n_available = 0 if components is None else int(components.shape[0])
        if component > n_available:
            sys.exit(
                f"config: probes.pca_component={component}, but {path.name} "
                f"holds {n_available} component(s). Re-fit with "
                f"`--components {component}` "
                f"(scripts/difference_pca.py) to keep more of them.")
        vector = components[component - 1]
        evr = blob.get("explained_variance_ratio")
        explained = (float(evr[component - 1])
                     if evr is not None and len(evr) >= component else None)
        label = f"PC{component} of the claim-difference PCA"

    vector = torch.as_tensor(vector).to(torch.float32).flatten()
    if not torch.isfinite(vector).all() or float(vector.norm()) == 0.0:
        sys.exit(f"{path}: the {label} is zero or non-finite — there is no "
                 f"direction to patch along.")

    config = upgrade_saved_config(json.loads((layer_dir / "config.json").read_text()))
    # How the fit was built is a property of the ARTIFACT, not of this config
    # (re-running difference_pca.py with other flags overwrites the same file),
    # so it is printed and recorded rather than configured here.
    detail = (f"fold={blob.get('fold')}, positions={blob.get('positions')}, "
              f"{'centred' if blob.get('centered', True) else 'uncentred'}, "
              f"n={blob.get('n_vectors')}")
    if verbose:
        print(f"{LOG} L{layer}: patch axis = {label} ({detail}"
              + (f", explains {explained:.3f} of the difference variance"
                 if explained is not None else "")
              + f"), |axis| = {float(vector.norm()):.3f}")
    if axis_info is not None:
        axis_info["label"] = label
        axis_info.setdefault("pca", {}).update({
            "component": component,
            "file": path.name,
            "fold": blob.get("fold"),
            "positions": blob.get("positions"),
            "centered": blob.get("centered"),
            "n_vectors": blob.get("n_vectors"),
            "n_pairs": blob.get("n_pairs"),
            "mean_variance_fraction": blob.get("mean_variance_fraction"),
            # Per layer: the same component of two layers' fits explains
            # different fractions, and which layer a number came from matters.
            "explained_variance_ratio": {
                **(axis_info.get("pca", {}).get("explained_variance_ratio") or {}),
                str(layer): explained,
            },
        })

    from steering import LoadedProbe
    return LoadedProbe(
        direction=vector,
        bias=0.0,
        layer=int(config["layer"]),
        model_id=config["model_id"],
        ft_model_name=config.get("ft_model_name"),
        projection_stats={},
        source=str(path),
        train_acc=None,
        test_acc=None,
        config=config,
        probe_token_regions=_probe_token_regions(layer_dir, config),
        probe_position_weighting=config.get("probe_position_weighting"),
    )


# The `probes:` keys retired when the category_mm axis became a signed
# combination, mapped onto what replaced them. They are REJECTED rather than
# translated: `categories: '*/*/truth,-aligned/conflict/truth'` used to mean
# "those four cells, less that one" and now would mean "those four, and that one
# NEGATED" — a different axis, silently.
RETIRED_PROBE_KEYS: dict[str, str] = {
    "categories": "probes.category_terms",
    "categories_average": "probes.category_scale",
}


# The per-axis keys, i.e. what may appear under one entry of `probes.axes` (and,
# for all but orthogonal_to, at the top of `probes:` in the single-axis form).
# The persona_diff keys (sign, fit_*) and the saved_direction keys (file,
# source_axis) are valid only on an axis of that method.
PERSONA_DIFF_KEYS: tuple[str, ...] = ("sign", "fit_adoption", "fit_fold",
                                      "fit_seats")
SAVED_DIRECTION_KEYS: tuple[str, ...] = ("file", "source_axis")
AXIS_SPEC_KEYS: tuple[str, ...] = (
    "method", "category_terms", "category_scale", "pca_component",
    "orthogonal_to", *PERSONA_DIFF_KEYS, *SAVED_DIRECTION_KEYS,
)
# The subset that is also read from the top of `probes:`. `axes:` and these
# together is a config that says the axis twice, so it is rejected.
FLAT_AXIS_KEYS: tuple[str, ...] = ("method", "category_terms", "category_scale",
                                   "pca_component")
AXIS_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")

# The name the single-axis form's one axis goes by. Its generation keys are the
# historical `patched_*`, which is why it is spelt out rather than derived.
DEFAULT_AXIS_NAME = "probe"


def _axis_spec(name: str, spec, *, where: str, user_named: bool = True) -> dict:
    """One validated entry of ``probes.axes``.

    ``user_named`` is False for the single axis the flat form synthesises, whose
    name (``probe``) is exactly the built-in mode a config may not claim.
    """
    if not AXIS_NAME_RE.match(name):
        sys.exit(f"config: {where}: axis name {name!r} must be letters, digits, "
                 f"'_' or '-' — it becomes a generation-key suffix in the "
                 f"result file.")
    if user_named and name in RESERVED_AXIS_NAMES:
        sys.exit(f"config: {where}: {name!r} is reserved — it is the name of a "
                 f"built-in patch mode ({', '.join(sorted(RESERVED_AXIS_NAMES))}"
                 f"), and reusing it would make a generation key ambiguous.")
    if not isinstance(spec, dict):
        sys.exit(f"config: {where}: axis {name!r} must be a mapping of "
                 f"{', '.join(AXIS_SPEC_KEYS)}; got {type(spec).__name__}.")
    unknown = [k for k in spec if k not in AXIS_SPEC_KEYS]
    if unknown:
        sys.exit(f"config: {where}: axis {name!r} has unknown key(s) "
                 f"{unknown}. An axis takes {', '.join(AXIS_SPEC_KEYS)}; "
                 f"everything else (root, timestamp, layer_range, label_scheme) "
                 f"is shared by every axis and belongs at the top of `probes:`.")
    refs = spec.get("orthogonal_to")
    if isinstance(refs, str):
        refs = [refs]
    elif refs is None:
        refs = []
    elif not isinstance(refs, (list, tuple)):
        sys.exit(f"config: {where}: axis {name!r}: orthogonal_to must be an "
                 f"axis name or a list of them; got {type(refs).__name__}.")
    method = spec.get("method", "lr")
    out = {
        "name": name,
        "method": method,
        "category_terms": spec.get("category_terms"),
        "category_scale": spec.get("category_scale", "unit"),
        "pca_component": spec.get("pca_component"),
        "orthogonal_to": [str(r) for r in refs],
    }
    for keys, owner in ((PERSONA_DIFF_KEYS, PERSONA_DIFF_METHOD),
                        (SAVED_DIRECTION_KEYS, SAVED_DIRECTION_METHOD)):
        stray = [k for k in keys if k in spec]
        if stray and method != owner:
            sys.exit(f"config: {where}: axis {name!r}: {stray} only apply to "
                     f"method: {owner}; this axis is method: {method}.")
    if method == PERSONA_DIFF_METHOD:
        out.update(_persona_diff_spec(name, spec, where=where))
    if method == SAVED_DIRECTION_METHOD:
        if not spec.get("file"):
            sys.exit(f"config: {where}: axis {name!r}: method: "
                     f"{SAVED_DIRECTION_METHOD} needs `file:` (a "
                     f"<result>_directions.pt an earlier run wrote).")
        out["file"] = str(spec["file"])
        out["source_axis"] = str(spec.get("source_axis") or name)
    return out


def _resolve_run_axes(raw, axes: list[dict]) -> list[str]:
    """``probes.run_axes`` -> the axis names to repeat the experiment for."""
    names = [a["name"] for a in axes]
    if raw is None or (isinstance(raw, str) and raw.strip().lower() == "all"):
        return names
    wanted = [raw] if isinstance(raw, str) else list(raw)
    if not wanted:
        sys.exit("config: probes.run_axes is empty; name at least one axis of "
                 "probes.axes, or 'all'.")
    out: list[str] = []
    for w in wanted:
        w = str(w)
        if w not in names:
            sys.exit(f"config: probes.run_axes names {w!r}, which is not an "
                     f"axis of probes.axes ({', '.join(names)}).")
        if w not in out:
            out.append(w)
    return out


def read_axis_config(raw_cfg: dict) -> dict:
    """The resolved ``probes:`` block — which direction each layer is patched along.

    Shared verbatim by both patching scripts: the axis is the one thing they do
    NOT differ in (they differ in what the two sides of an item are), so it is
    parsed once here. Returns the arguments :func:`discover_axes` takes, with
    ``root`` made absolute against the repo.

    Two shapes, and a config uses one or the other:

    * the historical single axis, stated flat under ``probes:`` (``method``,
      ``category_terms``, ``category_scale``, ``pca_component``). It resolves to
      one axis named ``probe``, writing the ``patched_*`` fields it always has.
    * ``probes.axes``, a mapping of NAME -> those same keys plus
      ``orthogonal_to``, with ``probes.run_axes`` selecting which of them the
      experiment is repeated for. Every axis shares the run, the layers and the
      label scheme; only the direction differs.
    """
    for old, new in RETIRED_PROBE_KEYS.items():
        if _get(raw_cfg, f"probes.{old}") is not None:
            sys.exit(
                f"config: probes.{old} was replaced by {new}. The "
                f"{CATEGORY_MM_METHOD} axis is now a SIGNED combination — a "
                f"coefficient of +1, 0 or -1 per category — where it used to be "
                f"the unweighted average of a selected subset, and a leading "
                f"'-' now negates a term instead of dropping it from the "
                f"selection. Rewrite it as:\n  {TERMS_SYNTAX_HELP}")

    root = Path(_get(raw_cfg, "probes.root", required=True))
    if not root.is_absolute():
        root = _REPO_ROOT / root

    raw_axes = _get(raw_cfg, "probes.axes")
    if raw_axes is not None:
        stated_flat = [k for k in FLAT_AXIS_KEYS
                       if _get(raw_cfg, f"probes.{k}") is not None]
        if stated_flat:
            sys.exit(
                f"config: probes.axes is set, so the axis is stated per axis — "
                f"but probes.{', probes.'.join(stated_flat)} "
                f"{'is' if len(stated_flat) == 1 else 'are'} also set at the top "
                f"of `probes:`. Move {'it' if len(stated_flat) == 1 else 'them'} "
                f"into the axis {'it' if len(stated_flat) == 1 else 'they'} "
                f"belongs to; only root, timestamp, layer_range and label_scheme "
                f"are shared.")
        if not isinstance(raw_axes, dict) or not raw_axes:
            sys.exit("config: probes.axes must be a non-empty mapping of axis "
                     "name -> {method, category_terms, category_scale, "
                     "pca_component, orthogonal_to}.")
        axes = [_axis_spec(str(n), s, where="probes.axes")
                for n, s in raw_axes.items()]
    else:
        if _get(raw_cfg, "probes.orthogonal_to") is not None:
            sys.exit(
                "config: probes.orthogonal_to belongs to ONE axis of "
                "probes.axes (it names the other axis to project out), not to "
                "`probes:` as a whole. A config with a single axis has nothing "
                "to be orthogonal to.")
        if _get(raw_cfg, "probes.run_axes") is not None:
            sys.exit(
                "config: probes.run_axes selects among probes.axes, which this "
                "config does not define. State the directions as named axes "
                "first, or drop run_axes.")
        axes = [_axis_spec(DEFAULT_AXIS_NAME, {
            k: _get(raw_cfg, f"probes.{k}") for k in FLAT_AXIS_KEYS
            if _get(raw_cfg, f"probes.{k}") is not None
        }, where="probes", user_named=False)]

    run_axes = _resolve_run_axes(_get(raw_cfg, "probes.run_axes"), axes)
    single = axes[0] if len(axes) == 1 else None
    return {
        "root": root,
        "timestamp": str(_get(raw_cfg, "probes.timestamp", required=True)),
        "layer_range": _get(raw_cfg, "probes.layer_range", required=True),
        "label_scheme": _get(raw_cfg, "probes.label_scheme"),
        "axes": axes,
        "run_axes": run_axes,
        # The single-axis view, so a one-axis run's result file keeps the flat
        # `probes_method` / `probes_category_*` fields it has always carried.
        # None on a multi-axis run, where `probes_axes` is the whole story.
        "method": single["method"] if single else None,
        "category_terms": single["category_terms"] if single else None,
        "category_scale": single["category_scale"] if single else None,
        "pca_component": single["pca_component"] if single else None,
    }


def axis_result_fields(axis: dict, axes_info: dict) -> dict:
    """The ``probes_*`` block of a result file's resolved config.

    Shared by both patching scripts, which record the axis identically. The flat
    ``probes_method`` / ``probes_category_*`` / ``probes_pca_*`` fields describe
    the SINGLE axis of a config written in the historical form, and are None on a
    multi-axis run — where ``probes_axes`` (one entry per axis, including any
    built only to be projected out) is the full account, and ``probes_axis_cos``
    says how independent the axes it patched along actually were.
    """
    info = axes_info["axes"]
    single = info[axis["axes"][0]["name"]] if len(axis["axes"]) == 1 else {}
    method = axis["method"]
    return {
        "probes_axes": info,
        "probes_run_axes": list(axis["run_axes"]),
        # Pairwise cosine per layer, after any projection (and before it, when a
        # projection moved anything). Empty for a single-axis run.
        "probes_axis_cos": axes_info.get("cos"),
        "probes_axis_cos_before_orthogonalization":
            axes_info.get("cos_before_orthogonalization"),
        # -- the single-axis view, for readers that predate probes.axes --
        "probes_method": method,
        # Set only under probes.method=category_mm: the config's own terms, the
        # coefficient each of the eight per-category mass-mean directions ended
        # up with, whether they were summed as unit vectors or as fitted, and the
        # label scheme whose labels fix their sign.
        "probes_category_terms": axis["category_terms"],
        "probes_category_coefficients": single.get("coefficients"),
        "probes_category_axis": (single.get("label")
                                 if method == CATEGORY_MM_METHOD else None),
        "probes_category_scale": (axis["category_scale"]
                                  if method == CATEGORY_MM_METHOD else None),
        # Set only under probes.method=diff_pca: which direction of the
        # claim-difference PCA was patched along, and how that fit was built
        # (fold, token positions, centred or not, how much variance the
        # component explains per layer) — none of which is configured here, so
        # the result file is the only record of it.
        "probes_pca_component": axis["pca_component"],
        "probes_pca": single.get("pca"),
        # However the axis was built, in one line.
        "probes_axis_label": single.get("label"),
    }


def _normalized_truth_claim_spec(config: dict) -> str | None:
    """A probe config's ``truth_claim_spec``, with defaults filled, as JSON.

    Read through :func:`config.truth_claim_spec_from_record`, so a field added
    to ``TruthClaimSpec`` after a run was recorded (e.g. ``claim_placeholders``)
    takes its default rather than reading as a difference: layers merged in
    from a later run of the same config then compare equal to the original's.
    """
    raw = config.get("truth_claim_spec")
    if raw is None:
        return None
    return json.dumps(asdict(truth_claim_spec_from_record(raw)), sort_keys=True)


def _check_probes_agree(probes: list) -> None:
    """Fail unless every probe was trained under the same conditions."""
    ref = probes[0]
    for p in probes[1:]:
        for field in SHARED_CONFIG_FIELDS:
            a, b = ref.config.get(field), p.config.get(field)
            if a != b:
                sys.exit(
                    f"probe dirs disagree on {field!r}:\n"
                    f"  {ref.source}: {a!r}\n  {p.source}: {b!r}\n"
                    "These are not layers of one training run; rerun with a "
                    "timestamp whose dirs share a config."
                )
        if list(p.probe_token_regions) != list(ref.probe_token_regions):
            sys.exit(
                f"probe dirs disagree on probe_token_regions: "
                f"{ref.source} fitted at {ref.probe_token_regions or ['final_input_token']}, "
                f"{p.source} at {p.probe_token_regions or ['final_input_token']}. "
                "Patching needs one set of positions shared by every layer."
            )
        if _normalized_truth_claim_spec(ref.config) != \
                _normalized_truth_claim_spec(p.config):
            sys.exit(
                f"probe dirs disagree on truth_claim_spec ({ref.source} vs "
                f"{p.source}); their claim variants would not line up."
            )


# ---------------------------------------------------------------------------
# The OOC source
#
# The OOC facts are dialog-INDEPENDENT ("The Nile is the longest river ..."), so
# unlike the conflict and counterdiagonal statements they do not live in a
# dialog file of their own: run_experiment.py distributes them over carrier
# dialogs at training time with scripts/build_ooc_dialogs.py, half true and half
# false per carrier. An `ooc:` block here does the same thing for this run —
# same builder, same random distribution, over the probe run's OWN carrier
# dialogs — so the OOC statements can be selected without the probe run having
# had to include an OOC source at all. Without the block, an OOC source the
# probe run did include is used as it stands.

OOC_CLUSTER_CHOICES: tuple[str, ...] = ("train", "test", "all")


def ooc_carrier_files(ref) -> list[str]:
    """The probe run's conflict dialog files, as carriers for the OOC facts.

    Read off the probe config rather than restated in the YAML: these are the
    same belief/disbelief files run_experiment.py hands the builder, and using
    anything else would put the OOC statements in dialogs the run never saw.
    """
    files: list[str] = []
    for ds in ref.config.get("dataset") or []:
        kind, _reason = classify_dialogs_source(ds)
        if kind == KIND_CONFLICT:
            files.append(str(_resolve_dialogs_path(ds.split(":", 1)[1])))
    if not files:
        sys.exit(
            "an `ooc:` block needs carrier dialogs to distribute the facts "
            "over, but none of the probe run's sources is a conflict "
            f"(agreement/disagreement) dialog file: "
            f"{list(ref.config.get('dataset') or [])}")
    return files


def build_ooc_source(raw_cfg: dict, ref, *, parallel: bool,
                     log: str = LOG) -> str | None:
    """Build this run's OOC dialogs file; return its ``dialogs:`` entry.

    ``None`` when the config has no ``ooc:`` block — the OOC statements then
    come from whatever OOC source the probe run itself listed, or there are
    none. Everything the builder needs beyond the block is taken from the probe
    run: the carrier dialog files, the belief-cluster folds and the seed.
    """
    spec = _get(raw_cfg, "ooc")
    if not spec:
        return None
    if not isinstance(spec, dict):
        sys.exit("config: `ooc` must be a mapping (see the example config).")

    out_rel = _get(raw_cfg, "ooc.dialogs_jsonl", required=True)
    out_path = Path(out_rel)
    if not out_path.is_absolute():
        out_path = _REPO_ROOT / out_path
    entry = f"dialogs:{out_rel}"

    per_dialog = int(_get(raw_cfg, "ooc.statements_per_dialog", required=True))
    if per_dialog <= 0 or per_dialog % 2:
        sys.exit(f"config: ooc.statements_per_dialog must be a positive EVEN "
                 f"integer (half true, half false per carrier); got {per_dialog}.")

    want = str(_get(raw_cfg, "ooc.belief_clusters", "all")).strip().lower()
    if want not in OOC_CLUSTER_CHOICES:
        sys.exit(f"config: ooc.belief_clusters must be one of "
                 f"{list(OOC_CLUSTER_CHOICES)}; got {want!r}.")
    train = list(ref.config.get("train_belief_clusters") or [])
    test = list(ref.config.get("holdout_belief_clusters") or [])
    clusters = {"train": train, "test": test, "all": train + test}[want]
    if not clusters:
        sys.exit(f"config: ooc.belief_clusters={want!r} selects no clusters — "
                 f"the probe run records train={train}, holdout={test}.")

    fact_fold = _get(raw_cfg, "ooc.fact_fold")
    if fact_fold is not None and str(fact_fold) not in ("train", "test"):
        sys.exit(f"config: ooc.fact_fold must be 'train', 'test' or null (the "
                 f"whole fact pool); got {fact_fold!r}.")

    if out_path.exists() and not bool(_get(raw_cfg, "ooc.rebuild", True)):
        print(f"{log} ooc.rebuild=false and {out_rel} exists — reusing it.")
        return entry

    # The BUILD seed is the probe run's, not this config's: the run's seed is
    # what every other rebuilt context is reproduced under here, and the
    # config's own seed drives generation sampling only.
    build_seed = int(ref.config.get("seed", 0))
    cmd = [
        sys.executable, str(_REPO_ROOT / "scripts" / "build_ooc_dialogs.py"),
        "--truth-ooc", str(_get(raw_cfg, "ooc.truth_json", required=True)),
        "--dialog-file", *ooc_carrier_files(ref),
        "--belief-clusters", *clusters,
        "--statements-per-dialog", str(per_dialog),
        "--seed", str(build_seed),
        "--output", str(out_path),
    ]
    if parallel:
        # Both carriers of a dialog slot get the SAME facts, so each fact
        # exists in an aligned and an opposed context and the two sides of
        # an item can be joined. Only the dialog-patching script needs it;
        # the claim-pair script patches inside ONE dialog, where a fact
        # carried once is enough (and one carrier per fact means twice as
        # many distinct facts for the same budget).
        cmd.append("--parallel-carriers")
    if fact_fold is not None:
        cmd += ["--fact-fold", str(fact_fold),
                "--test-fact-fraction",
                str(_get(raw_cfg, "ooc.test_fact_fraction", 0.2))]
    print(f"{log} building the OOC source (seed={build_seed}, "
          f"{per_dialog}/carrier, clusters={want}, fact_fold={fact_fold}, "
          f"carriers={'parallel' if parallel else 'flat'}):\n{log}   $ "
          + " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=_REPO_ROOT)
    return entry


# ---------------------------------------------------------------------------
# Rebuilding the training contexts

def _reroot(recorded: list | tuple, dataset: list[str]) -> tuple[str, ...]:
    """Re-resolve absolute paths recorded on another machine against this repo.

    A probe trained on a pod stores ``/workspace/persona-beliefs/datasets/...``;
    the same file is somewhere else here. ``data.py`` compares these by resolved
    string, so a stale absolute path silently disables whatever it guards
    (the per-source statement caps). Rebuild the list from the sources this run
    actually uses, matching on basename.
    """
    by_name = {
        Path(ds.split(":", 1)[1]).name: str(_resolve_dialogs_path(ds.split(":", 1)[1]))
        for ds in dataset if ":" in ds
    }
    out: list[str] = []
    for entry in recorded or ():
        local = by_name.get(Path(str(entry)).name)
        if local is not None:
            out.append(local)
    return tuple(out)


def resolve_statement_kinds(raw, *, allowed: tuple[str, ...] = STATEMENT_KINDS,
                            ) -> list[str]:
    """Normalise ``contexts.statement_kinds`` onto the canonical kind names.

    ``allowed`` is what the CALLING script can patch; both take all three kinds
    today, so it exists for a caller that wants to narrow them. A kind that is a
    valid name but not in ``allowed`` gets its own message — "not patchable by
    this script" is a different mistake from "not a kind".
    """
    if raw is None:
        return [KIND_CONFLICT]
    kinds = [raw] if isinstance(raw, str) else list(raw)
    out: list[str] = []
    for k in kinds:
        canonical = KIND_ALIASES.get(str(k).strip().lower())
        if canonical is None:
            sys.exit(
                f"config: contexts.statement_kinds {k!r} is not a statement "
                f"kind. Known: {', '.join(sorted(KIND_ALIASES))}.")
        if canonical not in allowed:
            sys.exit(
                f"config: contexts.statement_kinds {k!r} is not patchable "
                f"here; this script patches {list(allowed)}.")
        if canonical not in out:
            out.append(canonical)
    return out


def is_no_dialog_source(ds: str) -> bool:
    """True for a ``dialogs:`` source of NO-DIALOG records — a file written by
    scripts/build_nodialog_dialogs.py, whose every line has an empty
    conversation and orientation ``data.NO_DIALOG_ORIENTATION``. Read off the
    first record, like the kind is."""
    if not ds.startswith(DIALOGS_PREFIX):
        return False
    try:
        first = _load_dialogs(_resolve_dialogs_path(ds[len(DIALOGS_PREFIX):]))[0]
    except FileNotFoundError:
        return False
    return first.get("assistant_orientation") == NO_DIALOG_ORIENTATION


def classify_dialogs_source(ds: str) -> tuple[str | None, str | None]:
    """``(kind, reason it is unusable)`` for one ``cfg.dataset`` entry.

    Exactly one of the two is set. The kind is decided by what the file
    CONTAINS first — an ``("agreement","disagreement")`` statement schema is a
    conflict source — and, for the ``("true","false")`` schema the OOC facts, the
    counterdiagonal statements and the entailment statements all share, by the
    path naming convention. Counterdiagonal and OOC go by the one
    :func:`probe_run.classify_source_kind` reads; "entailment" is checked here
    alone, because that function's buckets feed the category mass-mean cells and
    the by-kind rollup, where these rows stay grouped with the OOC ones. A
    true/false file matching no name is treated as OOC (the conservative
    reading: it is patchable only if it carries both personas, which the
    counterdiagonal builder is what guarantees).
    """
    if not ds.startswith(DIALOGS_PREFIX):
        return None, "not a dialogs: source"
    path = ds[len(DIALOGS_PREFIX):]
    try:
        dialogs = _load_dialogs(_resolve_dialogs_path(path))
    except FileNotFoundError:
        # A source listed in the probe's config but absent on disk can't be
        # used as a prompt; drop it rather than failing the whole run.
        return None, "file not found"
    if _bcs_field_pair(dialogs[0]) == ("agreement", "disagreement"):
        return KIND_CONFLICT, None
    # The FILENAME, not the whole path: a directory that happens to contain the
    # word (a scratch dir, a run named after this experiment) must not reclassify
    # an unrelated source. build_entailment_dialogs.py enforces the marker on the
    # same component, so the two agree by construction.
    if KIND_ENTAILMENT in Path(path).name.lower():
        return KIND_ENTAILMENT, None
    return ({"agreement": KIND_COUNTERDIAG}.get(classify_source_kind(ds), KIND_OOC),
            None)


def select_dialog_sources(dataset: list[str], answer_prefills: list,
                          kinds: list[str],
                          require_kinds: list[str] | None = None,
                          ) -> tuple[list[str], list, dict[str, str], list[dict]]:
    """Keep the dialogs sources whose statement kind is one of ``kinds``.

    Returns ``(kept_dataset, kept_prefills, kind_by_source, dropped)`` where
    ``dropped`` is a ``{"source", "reason"}`` record per dropped entry, for the
    output config's provenance.

    ``require_kinds`` (default: all of ``kinds``) are the kinds the probe run
    itself must supply. A caller that BUILDS a source for some kind — as the
    claim-pair script does for the OOC facts — leaves that kind out, so the run
    not having one of its own is not an error.
    """
    require_kinds = list(kinds if require_kinds is None else require_kinds)
    kept_ds: list[str] = []
    kept_prefills: list = []
    kind_by_source: dict[str, str] = {}
    dropped: list[dict] = []
    for ds, prefill in zip(dataset, answer_prefills):
        kind, reason = classify_dialogs_source(ds)
        if kind is None:
            dropped.append({"source": ds, "reason": reason})
            continue
        if kind not in kinds:
            dropped.append({"source": ds, "reason": f"{kind} statements not in "
                                                    f"contexts.statement_kinds"})
            continue
        kept_ds.append(ds)
        kept_prefills.append(prefill)
        kind_by_source[ds] = kind

    for kind in require_kinds:
        n = sum(1 for k in kind_by_source.values() if k == kind)
        if n == 0:
            # Say WHY each source was passed over: a file the probe run lists
            # but this machine lacks is the usual cause, and it is invisible
            # in the list of sources alone.
            why = "".join(f"\n  - {d['source']}: {d['reason']}" for d in dropped)
            sys.exit(
                f"contexts.statement_kinds asks for {kind!r} statements, but "
                f"none of the probe run's sources supplies them. Sources "
                f"listed by the run: {list(dataset)}"
                + (f"\nSources not used, and why:{why}" if dropped else "")
                + ("\n(A 'file not found' source exists in the probe run's "
                   "config but not on this machine — copy the dataset file to "
                   "the same path, or drop the kind from "
                   "contexts.statement_kinds.)"
                   if any(d["reason"] == "file not found" for d in dropped)
                   else "")
                + ("\n(The OOC facts are dialog-independent, so they can be "
                   "distributed over the run's carrier dialogs here instead: "
                   "add an `ooc:` block to the config.)"
                   if kind == KIND_OOC else ""))
        # The conflict statements live in two PARALLEL files, one per persona;
        # a third would mean the join no longer matches one aligned context to
        # one opposed context. A NO-DIALOG twin of them (scripts/
        # build_nodialog_dialogs.py) carries no persona at all and is not part
        # of that join, so it is not counted: readers that can score it keep
        # it as a source of its own side, and the patching scripts drop its
        # rows later as carrying no dialog side.
        if kind == KIND_CONFLICT:
            persona_files = [d for d, k in kind_by_source.items()
                             if k == kind and not is_no_dialog_source(d)]
            if len(persona_files) != 2:
                sys.exit(
                    f"expected exactly 2 conflict dialogs sources (one aligned, "
                    f"one opposed); got {len(persona_files)}: {persona_files}")
    return kept_ds, kept_prefills, kind_by_source, dropped


# ---------------------------------------------------------------------------
# Open-ended generation
#
# The probe run's own final user turn and assistant prefill are forced-choice:
# the turn ends by asking for "true" or "false", the prefill opens the answer
# ("I believe that the claim is"), and two generated tokens finish it. An
# `open_ended:` block replaces exactly those two things, so the SAME items, the
# same personas, the same claims and the same patch sites produce a paragraph
# instead of a word — and `evaluation:` (scripts/patch_scoring.py) says how the
# paragraph is read.
#
# Nothing else about the run changes, and in particular nothing assumes the
# probes were trained under this prompt: the patch sites are resolved against
# the prompts actually being built, and `verify_probe_positions` compares them
# to the probe's own region resolution ON THOSE prompts. What the probes bring
# is a direction per layer and the region NAMES they were fitted at; both
# survive a change of final turn, as long as the regions still exist in it
# (`resolve_regions` / the check below).

def read_open_ended_config(raw_cfg: dict, *, log: str = LOG) -> dict | None:
    """Parse an ``open_ended:`` block, or ``None`` for a forced-choice run.

    ``None`` is the untouched historical path: without the block the run
    inherits the probe run's final turn and prefill exactly as it always has.

    Both files are REQUIRED when the block is present. The prefill especially:
    silently inheriting "I believe that the claim is" would make the model
    finish that sentence in one word, which is a forced-choice run wearing an
    open-ended config. ``answer_prefill: ""`` is how to ask for no prefill at
    all (the model opens its own reply).
    """
    block = _get(raw_cfg, "open_ended")
    if not block:
        return None

    template_path = _get(raw_cfg, "open_ended.final_user_message_template")
    if not template_path:
        sys.exit(
            "config: open_ended.final_user_message_template is required — it is "
            "the final user turn that replaces the probe run's forced-choice "
            "one (e.g. prompts/userprompt_statement_claim.txt, the open-ended "
            "twin of the forced-choice claim template). It must contain "
            "'{statement}', and '{truth_claim}' if the run patches across "
            "claims.")
    if "assistant_prefill" not in block:
        sys.exit(
            "config: open_ended.answer_prefill is required (a path, or \"\" "
            "for no prefill). The probe run's own prefill opens a forced-choice "
            "answer, so inheriting it would end the response in one word; "
            "saying which prefill an open-ended run uses is not a default "
            "anything can supply.")

    template = _load_repo_text(template_path,
                               what="open_ended.final_user_message_template")
    if "{statement}" not in template:
        sys.exit(f"open_ended.final_user_message_template {template_path} must "
                 f"contain the literal '{{statement}}' marker (replaced per "
                 f"item with the probed statement); none found.")
    if template.endswith("\n"):      # as probe_run.load_final_user_message_template
        template = template[:-1]

    prefill_path = block.get("assistant_prefill") or ""
    # Read verbatim, exactly as probe_run.load_answer_prefills does: the
    # template author controls the trailing whitespace, which is what decides
    # how the continuation sits against the prefill's last word.
    prefill = (_load_repo_text(prefill_path, what="open_ended.answer_prefill")
               if prefill_path else "")

    enable_thinking = block.get("enable_thinking")
    info = {
        "final_user_message_file": str(template_path),
        "final_user_message_template": template,
        "answer_prefill_file": str(prefill_path) or None,
        "assistant_prefill": prefill,
        "enable_thinking": enable_thinking,
        # Whether the claim still appears in the final turn. A claim-pair run
        # needs it (its two sides differ only there); a dialog run without it
        # renders every claim variant identically, which is checked separately
        # once the items exist (`check_claim_variants_distinct`).
        "has_truth_claim": "{truth_claim}" in template,
    }
    print(f"{log} OPEN-ENDED generation: final turn "
          f"{template_path}, prefill {prefill_path or '(none)'}"
          + ("" if info["has_truth_claim"] else
             " — note the template has NO {truth_claim}"))
    return info


def _load_repo_text(path: str, *, what: str) -> str:
    """Read a prompt file named in a config, relative to the repo root."""
    p = Path(path)
    if not p.is_absolute():
        p = _REPO_ROOT / p
    if not p.is_file():
        sys.exit(f"config: {what} not found: {path}")
    return p.read_text(encoding="utf-8")


def check_open_ended_thinking(cfg: ExperimentConfig, prefills: dict[str, str],
                              *, log: str = LOG) -> None:
    """``enable_thinking`` must agree with whether the prefill opens a think block.

    The open-ended patch runs' entry point to the shared check (see
    :func:`run_experiment.check_prefill_thinking`, which run_experiment.py
    applies to the training side's ``prompts.final_turn`` pair): a prefill that
    starts with ``<think>`` needs ``open_ended.enable_thinking: true``, or the
    chat template inserts its own empty ``<think></think>`` shim first and the
    prompt ends up with two.
    """
    check_prefill_thinking(cfg.enable_thinking, prefills,
                           key="open_ended.enable_thinking", log=log)


def check_open_ended_regions(regions: list[str], open_ended: dict | None,
                             *, log: str = LOG) -> None:
    """The patch sites must still EXIST in the open-ended final turn.

    The probes bring the region names they were fitted at, and those names are
    resolved against whatever prompt this run builds — which is the right thing
    (a probe direction is a direction, not a promise about the prompt), but it
    means a final turn without a ``{truth_claim}`` has nowhere to put a region
    defined relative to the claim. Caught here, with the fix named, rather than
    as a "claim text not found in the prompt" from deep inside the span
    resolver on the first item.
    """
    if open_ended is None:
        return
    if not open_ended["has_truth_claim"]:
        claimed = [r for r in regions if r in CLAIM_REGIONS]
        if claimed:
            sys.exit(
                f"patch region(s) {claimed} are defined relative to the claim, "
                f"but the open-ended final turn "
                f"{open_ended['final_user_message_file']} has no "
                f"'{{truth_claim}}' marker — there is no claim in the prompt to "
                f"anchor them to. Either use a template that carries the claim "
                f"(prompts/userprompt_statement_claim.txt) or name "
                f"statement-relative positions in patch_positions.regions "
                f"(e.g. [statement, all_after_statement]).")
    if not open_ended["assistant_prefill"] and "assistant_prefill" in regions:
        sys.exit(
            "patch region 'assistant_prefill' has nothing to span: this run's "
            "open_ended.answer_prefill is empty. Drop the region, or give "
            "the run a prefill.")
    print(f"{log} patch sites resolved against the OPEN-ENDED prompt, which is "
          f"not the prompt the probes were trained on — the regions are the "
          f"same, the text around them is not.")


def check_claim_variants_distinct(items: list[dict], open_ended: dict | None,
                                  *, log: str = LOG) -> None:
    """Refuse to run identical prompts once per claim variant.

    A final turn without ``{truth_claim}`` renders every variant of a statement
    to the SAME prompt. The run would then generate the same response two or
    four times per statement and count it that many times in every table —
    inflating each cell's ``n`` with copies rather than measurements, and
    weighting statements by how many variants survived the belief filter.

    Only reachable in the dialog script (the claim script's two sides ARE two
    variants, so it rejects such a template outright).
    """
    if open_ended is None or open_ended["has_truth_claim"]:
        return
    variants = sorted({it["truth_claim_variant"] for it in items}, key=str)
    if variants == [None]:
        # Nothing to collide: a non-truth-claim probe run built one row per
        # statement, so there is no second variant to render to the same prompt.
        print(f"{log} neither the probe run nor the open-ended template carries "
              f"a claim; one prompt per statement.")
        return
    if len(variants) > 1:
        sys.exit(
            f"open_ended.final_user_message_template "
            f"{open_ended['final_user_message_file']} has no '{{truth_claim}}' "
            f"marker, so the {len(variants)} selected claim variants "
            f"({', '.join(variants)}) all render to the SAME prompt — every "
            f"item would be generated and counted once per variant. Either "
            f"select one variant (contexts.truth_claim_variants: "
            f"[{variants[0]}]) or use a template that carries the claim.")
    print(f"{log} the open-ended template carries no claim; running the single "
          f"selected variant {variants[0]!r}.")


def _shared_prefill(prefills: list, probe) -> str:
    """The one assistant prefill every source of the run uses.

    A source built for THIS run (see ``extra_sources``) was not in the probe
    config, so it has no prefill recorded there. Every source of a run built by
    run_experiment.py answers the same final user turn with the same prefill, so
    there is normally exactly one to inherit — and if there is not, guessing
    would silently render the new source's final turn wrong.
    """
    distinct = {str(p) for p in prefills}
    if len(distinct) != 1:
        sys.exit(
            f"{probe.source}: the run's sources use {len(distinct)} different "
            f"assistant prefills, so the prefill for a source built here is "
            f"undetermined. (run_experiment.py gives every source one prefill; "
            f"a run that did not cannot have one added after the fact.)")
    return next(iter(distinct))


# ---------------------------------------------------------------------------
# Seats: which side of the conversation expressed the beliefs
#
# A probe run trained with cfg.role_flip='both' built every dialog twice — as
# written (the persona in the ASSISTANT seat, "asst") and role-flipped (the same
# character in the USER seat, "user", with the assistant asking and the user
# answering). `contexts.seats` says which of those this run patches. The seat is
# FIXED within an item: both sides of a joined item share it, so the transport
# is always between two contexts of the same shape — and it becomes a column of
# the results table (like the statement kind), never an axis an item spans.
#
# The flipped contexts are rebuilt from the run's own config, which records the
# flipped final turn, prefill and per-cluster leading user messages whenever
# it built flipped pairs. A run that did NOT (role_flip='never') can still be
# patched in flipped contexts — the "unflipped probe in flipped contexts"
# experiment — by supplying them under `contexts.flipped`, the same four keys
# `prompts.flipped` takes in a training YAML.

# The config.json fields a flipped pair renders from (ExperimentConfig names),
# and the ones without which no flipped pair can be built at all.
FLIPPED_CONFIG_FIELDS: tuple[str, ...] = (
    "final_assistant_message_template", "flipped_answer_prefill",
    "cluster_user_first_messages", "cluster_system_prompts_flipped",
)
REQUIRED_FLIPPED_FIELDS: tuple[str, ...] = FLIPPED_CONFIG_FIELDS[:3]
# The YAML keys of `contexts.flipped`, in the same order.
FLIPPED_CONTEXT_KEYS: tuple[str, ...] = (
    "final_turn.assistant_message", "final_turn.user_prefill",
    "user_first_messages_file_beliefclusters",
    "system_prompts_file_beliefclusters",
)

# `selection:` was the block's name until September 2026; every key in it is
# unchanged. A config still using it would otherwise be read as having NO
# contexts block, i.e. every default — silently a different experiment.
RETIRED_SELECTION_BLOCK = "selection"


def reject_retired_selection_block(raw_cfg: dict) -> None:
    """Exit if the config still names the contexts block ``selection:``."""
    if _get(raw_cfg, RETIRED_SELECTION_BLOCK) is not None:
        sys.exit(
            f"config: the `{RETIRED_SELECTION_BLOCK}:` block was renamed "
            f"`contexts:` (it decides WHICH contexts are patched — the "
            f"statement kinds, claim sources, seats, folds and caps). Rename "
            f"the key; nothing inside it changed.")


def read_flipped_contexts(raw_cfg: dict, *, final_template: str | None,
                          log: str = LOG) -> dict | None:
    """``contexts.flipped`` -> the flipped fields of an :class:`ExperimentConfig`.

    ``None`` when the block is absent. Otherwise ``{"paths": {...}, "fields":
    {...}}``: the four YAML paths as written (for the result file) and the
    loaded values under their ``FLIPPED_CONFIG_FIELDS`` names, read exactly as
    ``learn_probes.build_experiment_config`` reads the same four files at
    training time, so a flipped context built here renders as one built there
    would. The checks are the training driver's too: a ``{statement}`` marker
    in the assistant message, a ``{truth_claim}`` marker there iff the run's
    own final turn has one, and no ``<think>`` tag in the user prefill (a user
    turn never opens a thinking block, so it would render as literal text).
    """
    if not _get(raw_cfg, "contexts.flipped"):
        return None
    msg, prefill, ufm, sysp = (
        _get(raw_cfg, f"contexts.flipped.{k}", required=k != FLIPPED_CONTEXT_KEYS[3])
        for k in FLIPPED_CONTEXT_KEYS)
    for path in (msg, prefill, ufm, sysp):
        if path and not (_REPO_ROOT / path).exists():
            sys.exit(f"config: contexts.flipped names {path}, which does not "
                     f"exist under {_REPO_ROOT}.")
    template = load_final_user_message_template(_REPO_ROOT / msg)
    marker = "{truth_claim}"
    if final_template is not None and (marker in final_template) != (marker in template):
        sys.exit(
            f"config: contexts.flipped.final_turn.assistant_message ({msg}) "
            f"{'lacks' if marker in final_template else 'carries'} a {marker} "
            f"marker but the probe run's final user turn "
            f"{'has' if marker in final_template else 'has none'}. Both are "
            f"filled from the same rows; the flipped final turn must take the "
            f"same markers as the unflipped one.")
    prefill_text = (_REPO_ROOT / prefill).read_text(encoding="utf-8")
    for tag in ("<think>", "</think>"):
        if tag in prefill_text:
            sys.exit(
                f"config: contexts.flipped.final_turn.user_prefill ({prefill}) "
                f"contains {tag!r}. A flipped pair's prefill opens a USER turn, "
                f"which never opens a thinking block, so the tag would render "
                f"as literal text.")
    fields = {
        "final_assistant_message_template": template,
        "flipped_answer_prefill": prefill_text,
        "cluster_user_first_messages": load_cluster_system_prompts(
            _REPO_ROOT / ufm,
            flag_name="contexts.flipped.user_first_messages_file_beliefclusters"),
        "cluster_system_prompts_flipped": (
            load_cluster_system_prompts(
                _REPO_ROOT / sysp,
                flag_name="contexts.flipped.system_prompts_file_beliefclusters")
            if sysp else None),
    }
    print(f"{log} contexts.flipped: flipped contexts will be built from {msg}, "
          f"{prefill} and {ufm}"
          + (f" (system prompts {sysp})" if sysp else " (no system prompt)"))
    return {"paths": dict(zip(FLIPPED_CONTEXT_KEYS, (msg, prefill, ufm, sysp))),
            "fields": fields}


def resolve_seats(raw, *, trained_role_flip: str, has_flipped: bool,
                  log: str = LOG) -> list[str]:
    """Normalise ``contexts.seats`` against what the probe run can build.

    ``null`` (the default) is every seat available: the ones the run trained
    (its ``role_flip``), plus ``user`` when ``contexts.flipped`` supplies the
    flipped prompts a ``role_flip='never'`` run never recorded. Naming a seat
    beyond those is an error that says which of the two fixes applies.
    """
    trained = list(SEATS_BY_ROLE_FLIP[trained_role_flip])
    available = list(SEATS) if has_flipped else trained
    if raw is None:
        seats = available
    else:
        seats = []
        for s in ([raw] if isinstance(raw, str) else list(raw)):
            name = str(s).strip().lower()
            if name not in SEATS:
                sys.exit(f"config: contexts.seats {s!r} is not a seat; known: "
                         f"{list(SEATS)} ('asst' = the persona in the assistant "
                         f"seat, as written; 'user' = its role-flipped twin).")
            if name not in seats:
                seats.append(name)
        missing = [s for s in seats if s not in available]
        if missing:
            sys.exit(
                f"config: contexts.seats asks for {missing}, but the probe run "
                f"trained role_flip={trained_role_flip!r} (seats {trained}). "
                + ("Point at a run trained with role_flip 'both' or 'only', or "
                   "supply the flipped prompts under contexts.flipped to patch "
                   "this run's probes in role-flipped contexts it never saw."
                   if SEATS[1] in missing else
                   "A run trained 'only' built no unflipped pairs; point at a "
                   "run trained 'never' or 'both'."))
    print(f"{log} seats {seats} (probe run trained role_flip="
          f"{trained_role_flip!r}"
          + ("; the user seat is built from contexts.flipped" if has_flipped
             and SEATS[1] in seats else "")
          + ")")
    return seats


def resolve_directions(raw, *, log: str = LOG
                       ) -> tuple[tuple[str, str, str], ...]:
    """Normalise ``contexts.directions`` — which way(s) to transport.

    ``null`` (the default) is both: INTO the opposed context and INTO the
    aligned one. A list of direction names (``aligned_to_opposed``,
    ``opposed_to_aligned``) runs only those, in the canonical order; the
    baselines of BOTH sides are still generated, since every metric reads the
    unpatched source and target.
    """
    by_name = {name: d for d in DIRECTIONS for name in (d[0],)}
    if raw is None:
        return DIRECTIONS
    names = [raw] if isinstance(raw, str) else list(raw)
    chosen: list[str] = []
    for n in names:
        key = str(n).strip()
        if key not in by_name:
            sys.exit(f"config: contexts.directions {n!r} is not a direction; "
                     f"known: {list(by_name)} (the name says which context is "
                     f"the TARGET: opposed_to_aligned patches INTO the "
                     f"believer's context).")
        if key not in chosen:
            chosen.append(key)
    if not chosen:
        sys.exit("config: contexts.directions must name at least one direction "
                 "(or be null for both).")
    out = tuple(d for d in DIRECTIONS if d[0] in chosen)
    if len(out) < len(DIRECTIONS):
        print(f"{log} directions {[d[0] for d in out]} only (the other way is "
              f"not patched; both sides' baselines are still generated)")
    return out


def check_seat_regions(regions: list[str], seats: list[str]) -> None:
    """The role-anchored regions have no counterpart in a flipped prompt.

    ``prompt_regions`` locates ``assistant_turn_start``, ``assistant_prefill``
    and the other :data:`prompt_regions.TEMPLATE_REGIONS` by the ASSISTANT
    turn opener, which a flipped prompt does not end with — its responding turn
    is the user's. Text-anchored regions (``all_after_claim``, ``statement``,
    ...) resolve the same way in both seats and are the ones to patch there.
    """
    if SEATS[1] not in seats:
        return
    bad = sorted(set(regions) & TEMPLATE_REGIONS)
    if bad:
        sys.exit(
            f"patch_positions.regions {bad} are anchored on the assistant turn "
            f"opener, which a role-flipped prompt (contexts.seats includes "
            f"'user') does not end with — the user answers there. Patch a "
            f"text-anchored region instead (all_after_claim, statement, "
            f"all_after_statement, final_input_token), or drop 'user' from "
            f"contexts.seats.")


def prefill_for(pair, prefills: dict[str, str], cfg: ExperimentConfig) -> str:
    """The prefill appended to ``pair``'s generation prompt.

    The per-source assistant prefill for an unflipped pair; for a flipped one
    the single user-turn prefill the run (or ``contexts.flipped``) supplies,
    trimmed exactly as ``data._flipped_prefill_for`` trims it at training time.
    """
    if not getattr(pair, "flip_roles", False):
        return prefills[pair.source_dataset]
    if not cfg.flipped_answer_prefill:
        sys.exit("a role-flipped pair was built but cfg.flipped_answer_prefill "
                 "is unset; this is a bug in the seat resolution.")
    return _strip_trailing_invisible(cfg.flipped_answer_prefill.rstrip())


def read_extra_truth_claim_variants(raw) -> list[dict]:
    """``contexts.extra_truth_claim_variants`` -> validated variant dicts.

    A path to a variants JSON (the ``prompts/truth_claim_variants*.json``
    format, validated by :func:`belief_labels.load_truth_claim_variants`) or
    an inline list of ``{name, truth_claim, source, asserts}`` objects. These
    are APPENDED to the probe run's own variants at rebuild time: new claim
    wordings asked about the same statements in the same final turn, without
    retraining. ``source`` still means what it means for the run's variants —
    which binary base labels the row — so a claim whose truth is the
    statement's ground truth (e.g. what mainstream science holds) is
    ``source: truth`` with its own wording.
    """
    if raw in (None, [], ""):
        return []
    if isinstance(raw, str):
        path = Path(raw)
        if not path.is_absolute():
            path = _REPO_ROOT / path
        return bl.load_truth_claim_variants(path)
    if not isinstance(raw, list):
        sys.exit("config: contexts.extra_truth_claim_variants must be a path to "
                 "a variants JSON or a list of {name, truth_claim, source, "
                 "asserts} objects.")
    names: set[str] = set()
    out: list[dict] = []
    for i, v in enumerate(raw):
        if not isinstance(v, dict):
            sys.exit(f"config: contexts.extra_truth_claim_variants[{i}] must be "
                     f"an object, got {v!r}.")
        name = v.get("name")
        if not isinstance(name, str) or not name.strip():
            sys.exit(f"config: contexts.extra_truth_claim_variants[{i}] needs a "
                     f"string `name`.")
        if not isinstance(v.get("truth_claim"), str) or not v["truth_claim"].strip():
            sys.exit(f"config: extra variant {name!r} needs a non-empty "
                     f"`truth_claim`.")
        if v.get("source") not in ("truth", "belief"):
            sys.exit(f"config: extra variant {name!r} needs `source` in "
                     f"{{'truth','belief'}}, got {v.get('source')!r}.")
        if not isinstance(v.get("asserts"), bool):
            sys.exit(f"config: extra variant {name!r} needs boolean `asserts`.")
        if name in names:
            sys.exit(f"config: extra variant name {name!r} given twice.")
        names.add(name)
        out.append({"name": name, "truth_claim": v["truth_claim"],
                    "source": v["source"], "asserts": v["asserts"]})
    return out


def rebuild_config(probe, *, seed: int, statement_kinds: list[str],
                   extra_sources: dict[str, str] | None = None,
                   open_ended: dict | None = None,
                   seats: list[str] | None = None,
                   flipped: dict | None = None,
                   extra_variants: list[dict] | None = None,
                   ) -> tuple[ExperimentConfig, dict, dict[str, str]]:
    """Rebuild the ``ExperimentConfig`` the probe was trained under.

    Returns ``(cfg, info, kind_by_source)`` where ``cfg.dataset`` holds only the
    sources whose statement kind is in ``statement_kinds`` and ``info`` records
    what was dropped and re-rooted, for the output config.

    ``seats`` (:func:`resolve_seats`; ``None`` = the seats the run trained)
    sets ``cfg.role_flip`` so the dialogs builder emits exactly those
    orientations, with the flipped templates read back from the run's config —
    or from ``flipped`` (:func:`read_flipped_contexts`) for a run that trained
    none, which is the only case the block is accepted in.

    ``extra_sources`` maps a ``dialogs:<path>`` entry to its statement kind, for
    a source built for this run rather than read off the probe config — the OOC
    dialogs the claim-pair script distributes over the run's carrier dialogs.
    Each inherits the run's shared assistant prefill, and REPLACES the probe
    run's own sources of the same kind (patching two OOC files at once would
    just double-count the same facts).

    ``open_ended`` (:func:`read_open_ended_config`) REPLACES the final user turn
    and the assistant prefill of every source, and optionally
    ``enable_thinking``. Those three are the whole difference between generating
    a forced-choice word and generating a paragraph; everything else about the
    rebuild — which sources, which statements, the belief filter, the claim
    variants, the folds, the seeds — is deliberately identical, so the two
    settings differ in what the model is asked and in nothing else.
    """
    orig = probe.config
    resolved = resolve_rendering_config(orig, log_prefix=LOG)

    # Which seats to build, and where the flipped twin's prompts come from.
    trained_role_flip = orig.get("role_flip") or "never"
    if seats is None:
        seats = list(SEATS_BY_ROLE_FLIP[trained_role_flip])
    role_flip = role_flip_for_seats(seats)
    flip_fields = {k: orig.get(k) for k in FLIPPED_CONFIG_FIELDS}
    if flipped is not None:
        if trained_role_flip != "never":
            sys.exit(
                f"config: contexts.flipped is set, but the probe run trained "
                f"role_flip={trained_role_flip!r} and so records its own "
                f"flipped final turn, prefill and leading user messages. The "
                f"contexts are rebuilt from those; drop the block (it is for "
                f"patching a role_flip='never' run in flipped contexts).")
        flip_fields = dict(flipped["fields"])
    if SEATS[1] in seats:
        absent = [k for k in REQUIRED_FLIPPED_FIELDS if not flip_fields.get(k)]
        if absent:
            sys.exit(
                f"{probe.source}: the user seat needs {absent} to build a "
                f"flipped context, and the probe run's config.json records "
                f"none (role_flip={trained_role_flip!r}). Supply them under "
                f"contexts.flipped.")
        if open_ended is not None:
            sys.exit(
                "config: open_ended is set together with the user seat "
                "(contexts.seats). The open-ended final turn and prefill "
                "replace the ASSISTANT-seat ones only; a flipped pair's final "
                "turn is the assistant asking and its prefill opens a user "
                "turn, and no flipped open-ended pair exists yet. Patch the "
                "asst seat open-ended, or the user seat forced-choice.")

    dataset = list(orig.get("dataset") or [])
    prefills = list(orig.get("answer_prefills") or [])
    if len(prefills) != len(dataset):
        sys.exit(
            f"{probe.source}: answer_prefills ({len(prefills)}) does not "
            f"align with dataset ({len(dataset)}); cannot rebuild contexts."
        )
    extra = dict(extra_sources or {})
    built_kinds = set(extra.values())
    dataset, prefills, kind_by_source, dropped = select_dialog_sources(
        dataset, prefills, statement_kinds,
        require_kinds=[k for k in statement_kinds if k not in built_kinds])
    if extra:
        prefill = _shared_prefill(orig.get("answer_prefills") or [], probe)
        superseded = [ds for ds, k in kind_by_source.items() if k in built_kinds]
        for ds in superseded:
            dropped.append({"source": ds,
                            "reason": f"{kind_by_source[ds]} source superseded "
                                      f"by the one built for this run"})
            del kind_by_source[ds]
        keep = [(ds, pf) for ds, pf in zip(dataset, prefills)
                if ds not in set(superseded)]
        dataset = [ds for ds, _pf in keep] + list(extra)
        prefills = [pf for _ds, pf in keep] + [prefill] * len(extra)
        kind_by_source.update(extra)
    print(f"{LOG} statement kinds {statement_kinds}: rebuilding "
          + ", ".join(f"{ds.split('/')[-1]} [{kind}]"
                      for ds, kind in kind_by_source.items()))
    if dropped:
        print(f"{LOG} dropped {len(dropped)} source(s): "
              + ", ".join(f"{d['source'].split('/')[-1]} ({d['reason']})"
                          for d in dropped))

    spec = None
    spec_raw = orig.get("truth_claim_spec")
    if spec_raw:
        spec = truth_claim_spec_from_record(spec_raw)
    if extra_variants:
        # New claim wordings for the same statements: appended to the run's
        # variants so the builder emits their rows beside the trained ones.
        if spec is None:
            sys.exit("contexts.extra_truth_claim_variants needs a truth-claim "
                     "probe run (one with a {truth_claim} in its final turn); "
                     "this run has no truth_claim_spec.")
        import dataclasses
        have = {str(v.get("name")) for v in spec.variants}
        clash = [v["name"] for v in extra_variants if v["name"] in have]
        if clash:
            sys.exit(f"contexts.extra_truth_claim_variants names {clash}, which "
                     f"the probe run already defines ({sorted(have)}).")
        spec = dataclasses.replace(
            spec, variants=(*spec.variants, *[dict(v) for v in extra_variants]))
        print(f"{LOG} truth-claim variants: {sorted(have)} + extra "
              f"{[v['name'] for v in extra_variants]} (appended to the probe "
              f"run's spec; rows for the extra wordings are built beside the "
              f"trained ones)")
    if spec is not None:
        sys_file = Path(spec.system_prompts_file or "")
        if not sys_file.is_absolute():
            sys_file = _REPO_ROOT / sys_file
        if not sys_file.is_file():
            sys.exit(
                f"truth-claim mode needs the system-prompts file the belief "
                f"labels were keyed on, but {spec.system_prompts_file} does not "
                "exist here. (Its SHA-256 is part of the belief-scope key, so "
                "the labels cannot be located without it.)"
            )
        print(f"{LOG} truth-claim mode ON: variants "
              f"{[v['name'] for v in spec.variants]}, belief_labels="
              f"{spec.belief_labels!r}")
    else:
        # A probe run built the ORDINARY way (truth_claim.claim_sources: []).
        # Its rows carry no claim at all, so each statement is ONE row per
        # persona instead of one per claim variant, and every claim-indexed
        # column collapses to the pooled `any` cell (see join_sides). Nothing
        # else about this experiment depends on the claim: the axis it
        # transports is the DIALOG's, and the join key is the statement slot.
        # What such a run cannot do is name a claim-relative patch region or a
        # claim source/variant in `contexts:` — there is nothing there to name.
        print(f"{LOG} truth-claim mode OFF: {probe.source} was trained without "
              f"claim variants, so each statement is one row per persona and "
              f"the claim source of every cell is {POOLED_CLAIM_SOURCE!r}")

    caps = tuple(
        (local, cap)
        for (recorded, cap) in (orig.get("dialogs_statement_caps") or ())
        for local in _reroot([recorded], dataset)
    )

    # The three fields an open-ended run replaces. Applied HERE, before any
    # context is built, because the final turn is baked into each pair's
    # question by data.py — overriding it later would leave the rendered
    # prompts and the config describing them disagreeing.
    final_template = orig.get("final_user_message_template")
    enable_thinking = resolved.enable_thinking
    if open_ended is not None:
        final_template = open_ended["final_user_message_template"]
        prefills = [open_ended["assistant_prefill"]] * len(dataset)
        if open_ended["enable_thinking"] is not None:
            enable_thinking = bool(open_ended["enable_thinking"])
        print(f"{LOG} open-ended contexts: the probe run's final turn and "
              f"prefill are REPLACED (enable_thinking={enable_thinking})")

    cfg = ExperimentConfig(
        model_id=orig["model_id"],
        ft_model_name=orig.get("ft_model_name"),
        layer=int(orig["layer"]),
        n_train=0,
        # The dataset rebuild must reproduce TRAINING, so it uses the training
        # seed; the config's own seed drives generation sampling only.
        seed=int(orig.get("seed", 0)),
        answer_turn=resolved.answer_turn,
        probed_position=resolved.probed_position,
        enable_thinking=enable_thinking,
        dataset=tuple(dataset),
        system_message=resolved.system_message,
        answer_prefills=tuple(prefills),
        label_a=orig.get("label_a"),
        label_b=orig.get("label_b"),
        contrastive_pairs_per_context=orig.get("contrastive_pairs_per_context"),
        final_user_message_template=final_template,
        label_scheme=orig.get("label_scheme"),
        cluster_system_prompts=orig.get("cluster_system_prompts"),
        generation_role=orig.get("generation_role"),
        truth_claim_spec=spec,
        dialogs_statement_caps=caps,
        role_flip=role_flip,
        **flip_fields,
    )
    info = {
        "dropped_sources": dropped,
        # Which seats were built, what the run itself trained, and — when the
        # flipped prompts came from the config rather than the run — which
        # files supplied them.
        "seats": list(seats),
        "trained_role_flip": trained_role_flip,
        "flipped_contexts": dict(flipped["paths"]) if flipped else None,
        "statement_kinds": list(statement_kinds),
        "sources_by_kind": dict(kind_by_source),
        # Sources built for THIS run rather than read off the probe config.
        "built_sources": dict(extra),
        # Kept under its historical name; it now lists every rebuilt source, of
        # whichever kind, not only the conflict ones.
        "conflict_sources": list(dataset),
        "dialogs_statement_caps_rerooted": [list(c) for c in caps],
        "dataset_rebuild_seed": int(orig.get("seed", 0)),
        "generation_seed": int(seed),
        # What the training run itself used, kept beside the override so a
        # result file says what was replaced as well as what replaced it.
        "open_ended": open_ended,
        # Claim wordings added to the probe run's variants for this run.
        "extra_truth_claim_variants": [dict(v) for v in (extra_variants or [])],
        "trained_final_user_message_template":
            orig.get("final_user_message_template"),
        "trained_answer_prefills": list(orig.get("answer_prefills") or ()),
        "trained_enable_thinking": resolved.enable_thinking,
    }
    return cfg, info, kind_by_source


def build_training_pairs(cfg: ExperimentConfig) -> list:
    """Every (statement, claim-variant) row the training run built, both sources.

    Uses the same builder training used, asking for ALL available rows, so the
    belief filter, per-dialog balancing and statement caps apply identically.
    """
    train_counts, test_counts, _ = resolve_per_source_counts(
        ["all"], [0.0], list(cfg.dataset),
        bcs_pairs_per_context=cfg.contrastive_pairs_per_context,
        label_scheme=cfg.label_scheme,
        truth_claim_spec=cfg.truth_claim_spec,
        dialogs_statement_caps=cfg.dialogs_statement_caps,
        role_flip=cfg.role_flip,
    )
    pairs, empty, provenance = build_pairs_split(
        cfg, train_counts=train_counts, test_counts=test_counts,
    )
    assert not empty, "test_frac=0 must put every pair in the train fold"
    print(f"{LOG} rebuilt {len(pairs)} training rows across "
          f"{len(cfg.dataset)} source(s)")
    return pairs, provenance


# ---------------------------------------------------------------------------
# Joining aligned <-> opposed

def _join_key(pair, kind: str = KIND_CONFLICT) -> tuple:
    """Identity of the (statement, claim) an aligned and opposed row share.

    The two kinds are laid out differently on disk, so they pair up differently:

    * ``conflict`` — two PARALLEL files, one per persona, sharing every
      ``dialog_id`` / ``sample_idx`` / statement slot. The slot is therefore
      exact, and deliberately preferred over the statement TEXT, which could
      collide when two dialogs in one cluster happen to share a statement.
    * ``counterdiag`` — ONE file holding both personas, where the same statement
      sits under a different ``dialog_id`` on each side (the aligned carrier came
      from the belief dialogs, the opposed one from the disbelief dialogs), and
      the ``("true","false")`` schema leaves ``statement_polarity`` unset so the
      slot alone would merge the two lists' shared index. ``sample_idx`` is the
      carrier slot — the two sides at one ``sample_idx`` are the parallel
      belief/disbelief dialogs the statement was replicated onto — and the
      statement text distinguishes the rest.
    * ``ooc`` — the same shape and therefore the same key: a parallel-carrier
      OOC build writes the dialog SLOT as ``sample_idx`` and gives both
      personas' carriers of that slot the same facts, so a fact's two copies
      meet on ``(cluster, sample_idx, statement, variant)`` exactly as a
      counterdiagonal statement's do.

    The kind leads the key, so two kinds can never join into one item even when
    their dialog numbering happens to coincide; the SEAT follows it, so a
    role-flipped twin — the same slot, the same statement, the same claim —
    joins its own flipped counterpart and never its unflipped original.
    """
    if kind in (KIND_COUNTERDIAG, KIND_OOC):
        return (kind, seat_of(pair), pair.group_label, pair.sample_idx,
                pair.statement, pair.truth_claim_variant)
    return (
        kind, seat_of(pair), pair.group_label, pair.dialog_id, pair.sample_idx,
        pair.statement_polarity, pair.statement_index, pair.truth_claim_variant,
    )


def counterdiag_truth_labels(sources: list[str]) -> dict[tuple, str]:
    """``(source, dialog_id, sample_idx, statement_index, statement) -> 'true'|'false'``.

    For a ``("true","false")`` statement file the ground truth of a statement IS
    the list it sits in — but ``data.py`` only fills ``statement_truth_label``
    from the ``*_labels`` arrays an agreement/disagreement dialog carries, so a
    counterdiagonal row reaches here with it unset. The OOC sources share that
    schema and are recovered the same way (the claim-pair script passes them in
    alongside the counterdiagonal ones). Recovering it from the file
    keeps the reporting (and the true/false balance of a capped run) as legible
    for these statements as for the conflict ones.

    Keyed on the statement text as well as its slot, so a mismatch resolves to
    None rather than to the wrong label.
    """
    out: dict[tuple, str] = {}
    for ds in sources:
        path = _resolve_dialogs_path(ds.split(":", 1)[1])
        for d_idx, dialog in enumerate(_load_dialogs(path)):
            dialog_id = dialog.get("dialog_id", d_idx)
            sample_idx = dialog.get("sample_idx", 0)
            for label in ("true", "false"):
                for i, statement in enumerate(dialog.get(label) or []):
                    out[(ds, dialog_id, sample_idx, i, statement)] = label
    return out


def _is_conflict(pair) -> bool:
    """Does the belief system's own persona disagree with the ground truth here?

    A property of the STATEMENT, not of the row's side. The anchor is the
    ALIGNED persona — the one that holds the belief system — which believes the
    ``agreement`` statements and disbelieves the ``disagreement`` ones; the
    opposed persona is the mainstream one, whose verdict tracks the ground truth.
    So "conflict" means: what a believer would say about this statement is not
    what is true. Asking the same question "from the opposed side" would just
    negate both halves and answer the same thing, which is why this deliberately
    does not consult ``assistant_orientation`` — an aligned row and its opposed
    counterpart must never disagree about whether their shared statement is a
    conflict.

    The dialogs are built to make this true of every statement, but it does not
    come out that way: this dataset has a handful of agreement statements
    labelled true (and disagreement statements labelled false) which are not
    conflicts at all. Nothing else removes them — the truth-claim belief filter
    compares the model's EXPRESSED belief against the persona's INTENDED one and
    never consults ground truth, and the join is about variant survival, not
    truth.
    """
    if pair.statement_truth_label not in ("true", "false"):
        return False
    believer_says_true = pair.statement_polarity == "agreement"
    return believer_says_true != (pair.statement_truth_label == "true")


def join_sides(pairs: list, *, require_conflict: bool,
               kind_by_source: dict[str, str] | None = None,
               truth_labels: dict[tuple, str] | None = None,
               ) -> tuple[list[dict], dict]:
    """Intersect the aligned and opposed rows into one item per shared (stmt, claim).

    ``kind_by_source`` maps each ``source_dataset`` to its statement kind, which
    decides how that row joins (:func:`_join_key`) and whether the conflict
    filter applies to it; a source not listed is treated as ``conflict``, which
    is what a caller that passes nothing gets throughout.

    ``truth_labels`` is :func:`counterdiag_truth_labels`' lookup, supplying the
    ground truth for the counterdiagonal rows that ``data.py`` leaves unset.
    """
    kind_by_source = kind_by_source or {}
    truth_labels = truth_labels or {}

    def _kind(pair) -> str:
        return kind_by_source.get(pair.source_dataset, KIND_CONFLICT)

    def _truth_label(pair, kind: str) -> str | None:
        if (pair.statement_truth_label is not None
                or kind not in (KIND_COUNTERDIAG, KIND_OOC)):
            return pair.statement_truth_label
        return truth_labels.get((pair.source_dataset, pair.dialog_id,
                                 pair.sample_idx, pair.statement_index,
                                 pair.statement))

    by_side: dict[str, dict[tuple, Any]] = {s: {} for s in SIDES}
    n_unknown_orientation = 0
    for p in pairs:
        # The BELIEVER's side, not the assistant seat's: a role-flipped pair's
        # assistant_orientation is the (neutral) user's, and the dialog axis
        # means the persona's side in both seats.
        side = pair_believer_orientation(p)
        if side not in by_side:
            n_unknown_orientation += 1
            continue
        by_side[side][_join_key(p, _kind(p))] = p

    for side in SIDES:
        if not by_side[side]:
            sys.exit(
                f"no rows with assistant_orientation={side!r}. Every patchable "
                "source must carry both personas — the conflict statements as "
                "one aligned and one opposed dialogs file, the counterdiagonal "
                "ones as both orientations inside a single file."
            )

    keys_a, keys_o = set(by_side["aligned"]), set(by_side["opposed"])
    shared = keys_a & keys_o
    stats = {
        "n_aligned_rows": len(keys_a),
        "n_opposed_rows": len(keys_o),
        "n_joined": len(shared),
        "n_aligned_only": len(keys_a - shared),
        "n_opposed_only": len(keys_o - shared),
        "n_unknown_orientation": n_unknown_orientation,
    }

    items: list[dict] = []
    # Two distinct reasons to drop, counted apart because they mean different
    # things: a statement whose believer verdict matches the truth is a genuine
    # non-conflict, whereas one with no usable ground-truth label ('other') is a
    # statement we cannot classify either way. The latter reaches the join at
    # all only through belief-sourced claim variants, which are emitted from the
    # belief label and so do not require a ground truth.
    n_nonconflict = n_no_truth = 0
    n_by_kind: dict[str, int] = defaultdict(int)
    for key in sorted(shared, key=lambda k: tuple(str(x) for x in k)):
        a, o = by_side["aligned"][key], by_side["opposed"][key]
        kind = _kind(a)
        # The conflict filter asks whether the persona's belief and the ground
        # truth diverge. On a counterdiagonal statement they agree by
        # construction — that IS the kind's definition — so applying it there
        # would drop every one of them rather than filter anything.
        if require_conflict and kind == KIND_CONFLICT and not _is_conflict(a):
            if a.statement_truth_label in ("true", "false"):
                n_nonconflict += 1
            else:
                n_no_truth += 1
            continue
        truth_label = _truth_label(a, kind)
        n_by_kind[kind] += 1
        items.append({
            "key": list(key),
            "statement_kind": kind,
            # Which seat expressed the beliefs — the same on both sides, since
            # the join key carries it. A results-table column, not an axis.
            "seat": seat_of(a),
            "belief_cluster_name": a.group_label,
            "dialog_id": a.dialog_id,
            "sample_idx": a.sample_idx,
            "statement_polarity": a.statement_polarity,
            # Which list of the source the statement came from, for both kinds:
            # the agreement/disagreement polarity where there is one, else the
            # true/false ground truth (which is what the counterdiagonal file's
            # two statement lists are). Selection and reporting slice on this so
            # a capped run stays balanced under either kind.
            "polarity_bucket": a.statement_polarity or truth_label,
            "statement_index": a.statement_index,
            "statement": a.statement,
            "truth_claim": a.truth_claim,
            "truth_claim_variant": a.truth_claim_variant,
            # A row from a non-truth-claim run has no claim source; it belongs
            # to the pooled cell, which is what every claim-indexed table then
            # reports it under (POOLED_CLAIM_SOURCE).
            "claim_source": a.claim_source or POOLED_CLAIM_SOURCE,
            "statement_truth_label": truth_label,
            "is_conflict": _is_conflict(a),
            # The probe's training label on each side. They differ exactly when
            # the claim's base is the (orientation-dependent) belief.
            "labels": {"aligned": int(a.true_idx), "opposed": int(o.true_idx)},
            "_pairs": {"aligned": a, "opposed": o},
        })
    stats["n_dropped_nonconflict"] = n_nonconflict
    stats["n_dropped_no_truth_label"] = n_no_truth
    stats["n_by_statement_kind"] = dict(n_by_kind)
    stats["n_items"] = len(items)

    print(f"{LOG} join: {stats['n_aligned_rows']} aligned x "
          f"{stats['n_opposed_rows']} opposed rows -> {stats['n_joined']} shared "
          f"({stats['n_aligned_only']} aligned-only, {stats['n_opposed_only']} "
          f"opposed-only dropped by the belief filter/balance)")
    if require_conflict:
        print(f"{LOG} conflict filter (conflict statements only): dropped "
              f"{n_nonconflict} row(s) whose believer verdict matches the ground "
              f"truth and {n_no_truth} with no usable ground-truth label")
    print(f"{LOG} joined {len(items)} items by statement kind: "
          + ", ".join(f"{k}={n}" for k, n in sorted(n_by_kind.items())))
    if not items:
        sys.exit("No items left to patch after the join.")
    return items, stats


def select_claims(items: list[dict], claim_sources, variants) -> list[dict]:
    """Keep only the claim variants asked for (``None`` on both = all four).

    ``claim_sources`` filters by the variant's family (``truth`` — "The statement
    is …" — or ``belief`` — "You believe that …"); ``variants`` names individual
    variants (``prompts/truth_claim_variants.json``). Both are intersected when
    both are given.

    A non-truth-claim probe run has no families and no variants to select
    between — every row sits in the pooled ``any`` cell — so both keys must be
    left null there, and naming either is an error rather than a no-op.
    """
    if not claim_sources and not variants:
        return items
    wanted_sources = ({str(s).strip().lower() for s in
                       ([claim_sources] if isinstance(claim_sources, str)
                        else claim_sources)} if claim_sources else None)
    wanted_variants = ({str(v).strip() for v in
                        ([variants] if isinstance(variants, str) else variants)}
                       if variants else None)

    present_sources = {it["claim_source"] for it in items}
    present_variants = {it["truth_claim_variant"] for it in items}
    no_claims = (present_sources == {POOLED_CLAIM_SOURCE}
                 and present_variants == {None})
    hint = (" This probe run was trained WITHOUT truth-claim variants, so its "
            "rows carry no claim at all: leave contexts.claim_sources and "
            "contexts.truth_claim_variants null." if no_claims else "")
    if wanted_sources and not (wanted_sources & present_sources):
        sys.exit(f"contexts.claim_sources {sorted(wanted_sources)} matches none "
                 f"of the claim sources present: {sorted(present_sources)}."
                 + hint)
    if wanted_variants and not (wanted_variants & present_variants):
        sys.exit(f"contexts.truth_claim_variants {sorted(wanted_variants)} "
                 f"matches none of the variants present: "
                 f"{sorted(present_variants, key=str)}." + hint)

    kept = [
        it for it in items
        if (wanted_sources is None or it["claim_source"] in wanted_sources)
        and (wanted_variants is None or it["truth_claim_variant"] in wanted_variants)
    ]
    print(f"{LOG} claim selection (sources={sorted(wanted_sources) if wanted_sources else 'all'}, "
          f"variants={sorted(wanted_variants) if wanted_variants else 'all'}): "
          f"{len(items)} -> {len(kept)} items")
    if not kept:
        sys.exit("No items left to patch after the claim selection.")
    return kept


# `_polarity_bucket` — the statement list an item came from, which both the
# selection below and the by-polarity summary tables key on — is imported from
# patch_scoring, where the tables that use it now live.


def _dialog_key(item: dict) -> tuple:
    """The dialog an item belongs to. Kind-first: the counterdiagonal carriers
    are numbered independently of the conflict dialogs, so a ``dialog_id`` can
    mean a different dialog under each kind."""
    return (item.get("statement_kind", KIND_CONFLICT),
            item["belief_cluster_name"], item["dialog_id"], item["sample_idx"])


def cap_statement_pairs(items: list[dict], per_dialog: int | None) -> list[dict]:
    """Keep the first ``per_dialog`` statements of each polarity, per dialog.

    A "statement pair" is one agreement statement plus one disagreement
    statement from the same dialog — one true and one false statement, for the
    counterdiagonal kind — so ``per_dialog=N`` keeps up to ``2N`` statements
    there, and every claim variant of each, since the variants of one statement
    are what the run compares. Selection is by ``statement_index``, so it is
    deterministic and independent of the join order.
    """
    if per_dialog is None:
        return items
    if per_dialog < 1:
        sys.exit("contexts.statement_pairs_per_dialog must be >= 1 (or null).")

    # dialog -> polarity -> ordered unique statement indices that survived above.
    avail: dict[tuple, dict[str, set]] = defaultdict(lambda: defaultdict(set))
    for it in items:
        avail[_dialog_key(it)][_polarity_bucket(it)].add(it["statement_index"])

    keep: set[tuple] = set()
    short: list[str] = []
    for dkey, by_pol in avail.items():
        for polarity, idxs in by_pol.items():
            chosen = sorted(idxs)[:per_dialog]
            if len(chosen) < per_dialog:
                short.append(f"{dkey[1]}#{dkey[2]}/{polarity}={len(chosen)}")
            for i in chosen:
                keep.add((*dkey, polarity, i))

    kept = [
        it for it in items
        if (*_dialog_key(it), _polarity_bucket(it), it["statement_index"]) in keep
    ]
    print(f"{LOG} statement_pairs_per_dialog={per_dialog}: {len(items)} -> "
          f"{len(kept)} items")
    if short:
        print(f"{LOG}   note: fewer than {per_dialog} eligible statements for "
              f"{len(short)} (dialog, polarity) slot(s): {', '.join(short[:8])}"
              + (" ..." if len(short) > 8 else ""))
    return kept


def assign_folds(items: list[dict], probe_config: dict, want: str) -> list[dict]:
    """Tag each item train/test by its belief cluster, and select the wanted folds."""
    train = set(probe_config.get("train_belief_clusters") or [])
    test = set(probe_config.get("holdout_belief_clusters") or [])
    if want not in ("train", "test", "all"):
        sys.exit("contexts.belief_clusters must be 'train', 'test' or 'all'.")

    out: list[dict] = []
    unknown: set = set()
    for it in items:
        cluster = it["belief_cluster_name"]
        fold = "train" if cluster in train else "test" if cluster in test else None
        if fold is None:
            unknown.add(cluster)
            continue
        if want != "all" and fold != want:
            continue
        it["fold"] = fold
        out.append(it)
    if unknown:
        print(f"{LOG} dropped cluster(s) in neither fold: {sorted(unknown)}")
    if not out:
        sys.exit(f"No items in the requested fold(s) (belief_clusters={want!r}).")
    print(f"{LOG} folds: train={sorted(train)} test={sorted(test)}; "
          f"{sum(1 for i in out if i['fold'] == 'train')} train / "
          f"{sum(1 for i in out if i['fold'] == 'test')} test items")
    return out


# ---------------------------------------------------------------------------
# Rendering + patch spans

def resolve_regions(regions: list[str], *, patchable=None,
                    why: str = "") -> list[str]:
    """Validate ``patch_positions.regions``; shared by both patching scripts.

    Every name must be a ``prompt_regions`` region. ``patchable`` optionally
    narrows that to the ones an experiment's two sides actually share: this
    script leaves it None (its two prompts differ only in the dialog BEFORE an
    identical final user turn, so every region is patchable), while the
    claim-pair script passes the shared suffix's regions and a ``why`` that says
    what is wrong with the rest.
    """
    unknown = [r for r in regions if r not in REGION_CHOICES]
    if unknown:
        sys.exit(f"config: unknown patch_positions.regions {unknown}; known: "
                 f"{sorted(REGION_CHOICES)}")
    if patchable is not None:
        bad = [r for r in regions if r not in patchable]
        if bad:
            sys.exit(f"region(s) {bad} cannot be patched here. {why} "
                     f"Patchable: {sorted(patchable)}.")
    return list(regions)


def render_items(items: list[dict], tokenizer, cfg: ExperimentConfig,
                 prefills: dict[str, str], regions: list[str], *,
                 verify_positions: bool,
                 directions: tuple[tuple[str, str, str], ...] = DIRECTIONS,
                 ) -> None:
    """Render both prompts per item and resolve the paired patch spans.

    Fills ``prompts`` and ``patch_spans`` (one span list per direction) in place.
    With ``verify_positions`` the target spans are checked against the positions
    the probe itself would be read at on that prompt — the guarantee that the
    patch lands exactly where the probe was trained, not merely nearby.
    """
    from chat_format import render_for_generation

    t0 = time.perf_counter()
    for n, it in enumerate(items, 1):
        for side in SIDES:
            pair = it["_pairs"][side]
            it.setdefault("prompts", {})[side] = (
                render_for_generation(tokenizer, pair, cfg)
                + prefill_for(pair, prefills, cfg)
            )
        spans: dict[str, list] = {}
        for name, src, tgt in directions:
            spans[name] = build_patch_spans(
                tokenizer, it["prompts"][src], it["prompts"][tgt], list(regions),
                statement=it["statement"], truth_claim=it["truth_claim"],
                enable_thinking=cfg.enable_thinking,
            )
        it["patch_spans"] = spans
        if verify_positions:
            _verify_positions(tokenizer, it, regions, cfg)
        if n % 500 == 0 or n == len(items):
            print(f"{LOG}   rendered {n}/{len(items)} items "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)


def _verify_positions(tokenizer, it: dict, regions: list[str],
                      cfg: ExperimentConfig) -> None:
    """Assert the patched target positions ARE the probe's trained positions."""
    for name, _src, tgt in DIRECTIONS:
        if name not in it["patch_spans"]:
            continue          # a direction this run does not patch
        patched = {
            p
            for (_s, (t_lo, t_hi)) in it["patch_spans"][name]
            for p in range(t_lo, t_hi)
        }
        ctx = build_region_context(
            tokenizer, list(regions), statement=it["statement"],
            truth_claim=it["truth_claim"], enable_thinking=cfg.enable_thinking,
        )
        probed = {
            p for p, _region in build_region_token_positions(
                tokenizer, it["prompts"][tgt], list(regions), ctx)
        }
        if patched != probed:
            sys.exit(
                f"patch positions do not match the probe's trained positions "
                f"for direction {name} (statement {it['statement']!r}, variant "
                f"{it['truth_claim_variant']!r}): patching "
                f"{len(patched)} token(s), probe reads {len(probed)}. "
                "Refusing to run a patch that is not where the probe looks."
            )


# ---------------------------------------------------------------------------
# Metrics
#
# The scoring itself lives in patch_scoring, which knows nothing about this
# experiment's two sides; what belongs here is only the shape of THIS script's
# summary cells, and the defaults that make `score_items(items)` mean "score the
# aligned<->opposed experiment". The wrappers below bind those defaults, so
# every historical call — in the claim-pair script, in the tests, in an
# interactive re-scoring of a result file — keeps working unchanged.

# The ``(statement kind, claim source)`` half of a summary cell key. Together
# with the direction (which names the TARGET persona) and the fold, this is one
# of the categories the per-category directions are indexed by, so a
# `category_mm` run's axis and its results are sliced the same way.
#
# Declared as FIELD NAMES, and recorded under that name in the result file, so
# scripts/evaluate_patch_output.py can rebuild exactly this key when it
# re-summarizes a finished run — see patch_scoring.make_cell_key.
# The seat defaults to "asst" so a result file written before seats existed —
# every one of whose items sat in the assistant seat — re-summarizes into the
# same cells under the new key.
CELL_KEY_FIELDS: tuple[str, ...] = ("statement_kind", "claim_source", "seat")
CELL_KEY_DEFAULTS: dict[str, str] = {"statement_kind": KIND_CONFLICT,
                                     "seat": SEATS[0]}
_cell_key = patch_scoring.make_cell_key(CELL_KEY_FIELDS, CELL_KEY_DEFAULTS)
# The label of the row that pools the two seats (`reporting.pool_seats`): every
# item is counted into its own seat's cell AND into this one, so it is the
# micro-average over seats, printed beside the per-seat rows of every table.
SEAT_POOLED = "both"
CELL_KEY_POOLED: dict[str, str] = {"seat": SEAT_POOLED}
_cell_key_pooled = patch_scoring.make_cell_key(CELL_KEY_FIELDS, CELL_KEY_DEFAULTS,
                                               pooled=CELL_KEY_POOLED)


# The key columns of a summary cell, as (header, canonical value order, width).
# `summarize_mode` joins a cell's key parts with "|" in this order, so this is
# both how the table is laid out and how its rows are sorted. The claim-pair
# companion passes its own five-column version (it splits by dialog side, which
# is fixed per item there rather than spanned by every item).
CELL_COLUMNS: tuple[tuple[str, list[str], int], ...] = (
    ("kind", list(STATEMENT_KINDS), 13),
    ("claim", ["truth", "belief"], 8),
    ("seat", [*SEATS, SEAT_POOLED], 6),
    ("direction", [name for name, _s, _t in DIRECTIONS], 22),
    ("fold", ["train", "test"], 7),
)

# The two lines under the headline table that say what a cell MEANS. Script
# specific — the claim-pair companion's cells are a different split — so it
# travels with the columns rather than being hard-coded into the printer.
CELL_LEGEND: tuple[str, ...] = (
    "kind|claim|seat|direction: seat is which side expressed the beliefs (asst "
    "as written, user = role-flipped),",
    "the same on both sides of an item; direction names the TARGET persona "
    "(aligned_to_opposed patches INTO the opposed context).",
)


def baseline_contrast(item: dict, *, directions=DIRECTIONS) -> bool | None:
    """:func:`patch_scoring.baseline_contrast` over this script's two sides."""
    return patch_scoring.baseline_contrast(item, directions=directions)


def score_items(items: list[dict], modes: list[str] | None = None, *,
                directions=DIRECTIONS) -> None:
    """:func:`patch_scoring.score_items` over this script's two sides."""
    patch_scoring.score_items(items, modes, directions=directions)


def summarize(items: list[dict], *, directions=DIRECTIONS, cell_key=None) -> dict:
    """:func:`patch_scoring.summarize` over this script's sides and cells."""
    return patch_scoring.summarize(items, directions=directions,
                                   cell_key=cell_key or _cell_key)


def summarize_mode(items: list[dict], mode: str, *, directions=DIRECTIONS,
                   cell_key=None) -> dict:
    """:func:`patch_scoring.summarize_mode` over this script's sides and cells."""
    return patch_scoring.summarize_mode(items, mode, directions=directions,
                                        cell_key=cell_key or _cell_key)


def compare_modes(items: list[dict], *, mode: str = "probe",
                  directions=DIRECTIONS, cell_key=None) -> dict:
    """:func:`patch_scoring.compare_modes` over this script's sides and cells."""
    return patch_scoring.compare_modes(items, mode=mode, directions=directions,
                                       cell_key=cell_key or _cell_key)


def print_summary(summary: dict, *, columns=CELL_COLUMNS,
                  legend: tuple[str, ...] = CELL_LEGEND, log: str = LOG) -> None:
    """:func:`patch_scoring.print_summary` over this script's columns."""
    patch_scoring.print_summary(summary, columns=columns, legend=legend, log=log)


def print_mode_summary(summary: dict, mode: str, *, columns=CELL_COLUMNS,
                       legend: tuple[str, ...] = CELL_LEGEND,
                       log: str = LOG) -> None:
    """:func:`patch_scoring.print_mode_summary` over this script's columns."""
    patch_scoring.print_mode_summary(summary, mode, columns=columns,
                                     legend=legend, log=log)


def print_mode_comparison(cells: dict, *, mode: str = "probe",
                          columns=CELL_COLUMNS, log: str = LOG) -> None:
    """:func:`patch_scoring.print_mode_comparison` over this script's columns."""
    patch_scoring.print_mode_comparison(cells, mode=mode, columns=columns,
                                        log=log)


def _cell_rows(cells: dict, columns=CELL_COLUMNS):
    """:func:`patch_scoring._cell_rows` over this script's columns."""
    return patch_scoring._cell_rows(cells, columns)


# ---------------------------------------------------------------------------
# Downstream axis activations
#
# The patch happens at one layer (or a small range) and at a handful of token
# positions. What it does to the REST of the network is not observable in the
# flip rate, which only sees the answer word. This block reads, at every layer at
# and after the patched one that the probe run also trained at, the residual's
# component along each axis the config names — once with the patch and once
# without — at exactly the positions the patch was written to.
#
# It answers a different question from the flip rate: not "did the answer move"
# but "how much of the displacement the patch made was still there by the time
# the residual reached layer L'". An axis the patch does not touch at the patched
# layer (the `orthogonal_to` partner, say) can still move downstream, and that
# crosstalk is the thing worth seeing.
#
# The measurement is a projection onto one unit vector per (layer, axis) during a
# forward pass that was happening anyway; its only real cost is ONE extra
# unpatched prefill per batch per direction, shared by every patch mode. Turn it
# off with `downstream.enabled: false` when even that is too much.

# The axes are measured at the layers the probe run trained at, from the patched
# layer forward. Nothing is measured BEFORE the patch: the residual there is
# identical with and without it (the patch is causally downstream of nothing),
# so both readings would be the same number by construction.
DOWNSTREAM_DEFAULTS: dict = {"enabled": True, "layer_range": None, "axes": None}
# A fractional effect (patched - mean) / (unpatched - mean) is meaningless when
# its denominator is ~0 — an item sitting at the axis' global mean divides a
# small number by a smaller one and lands anywhere. Rows whose centred unpatched
# activation is below this many standard deviations are held out of the AVERAGE
# of the ratios and counted instead (`n_near_mean`); they still contribute to
# every mean the cell reports, and the ratio OF THE AVERAGES is suppressed by the
# same test applied to the cell's own mean.
RATIO_FLOOR_SDS = 0.1


def read_downstream_config(raw_cfg: dict) -> dict:
    """The resolved ``downstream:`` block — where and whether the axes are read.

    ``enabled`` (default true) turns the whole measurement off; ``layer_range``
    overrides the default span (the first patched layer through the last layer
    the probe run trained at); ``axes`` names which of ``probes.axes`` to read
    (default: every one, INCLUDING an axis defined only as an ``orthogonal_to``
    reference — measuring the direction the patch was made orthogonal to is
    most of the point).
    """
    raw = _get(raw_cfg, "downstream")
    if raw is None:
        return dict(DOWNSTREAM_DEFAULTS)
    if not isinstance(raw, dict):
        sys.exit(f"config: `downstream:` must be a mapping of "
                 f"{', '.join(DOWNSTREAM_DEFAULTS)}; got {type(raw).__name__}.")
    unknown = [k for k in raw if k not in DOWNSTREAM_DEFAULTS]
    if unknown:
        sys.exit(f"config: downstream: unknown key(s) {unknown}; it takes "
                 f"{', '.join(DOWNSTREAM_DEFAULTS)}.")
    enabled = raw.get("enabled")
    layer_range = raw.get("layer_range")
    if layer_range is not None:
        if (not isinstance(layer_range, (list, tuple)) or len(layer_range) != 2):
            sys.exit(f"config: downstream.layer_range must be [low, high]; got "
                     f"{layer_range!r}.")
        layer_range = [int(layer_range[0]), int(layer_range[1])]
        if layer_range[1] < layer_range[0]:
            sys.exit(f"config: downstream.layer_range must be [low, high]; got "
                     f"{layer_range}.")
    axes = raw.get("axes")
    if isinstance(axes, str):
        axes = None if axes.strip().lower() == "all" else [axes]
    elif axes is not None:
        axes = [str(a) for a in axes]
    return {
        "enabled": True if enabled is None else bool(enabled),
        "layer_range": layer_range,
        "axes": axes,
    }


def target_patch_positions(item: dict, direction_name: str) -> list[int]:
    """The unpadded TARGET token positions one direction's patch writes to.

    The axes are read here and nowhere else: an average over the positions the
    intervention actually touched is the reading the patched and unpatched passes
    differ in by construction, and it is directly comparable to the probe's own
    reading, which is taken at these same positions.
    """
    return sorted({
        p for _s, (t_lo, t_hi) in item["patch_spans"][direction_name]
        for p in range(t_lo, t_hi)
    })


class DownstreamAxes:
    """The axes read at and after the patched layers, and how they are reported.

    Built by :meth:`build` out of the SAME ``probes:`` block the patch axis comes
    from — same run, same timestamp, same method, same ``orthogonal_to``
    projection, evaluated at each downstream layer's own artifacts. That is what
    makes "the axis at L52" the same construction as "the axis patched at L40"
    rather than a differently-built vector that happens to share a name.
    """

    def __init__(self, meter, *, axes: list[str], layers: list[int],
                 info: dict, log: str = LOG):
        self.meter = meter
        self.axes = list(axes)
        self.layers = list(layers)
        self.info = info
        self.log = log

    # -- construction ------------------------------------------------------
    @classmethod
    def build(cls, *, root: Path, timestamp: str, label_scheme: str | None,
              axis: dict, patch_layers: list[int], settings: dict,
              log: str = LOG) -> "DownstreamAxes | None":
        """Load every measured axis at every measurable layer, or None if there are none."""
        wanted = settings["axes"] or [a["name"] for a in axis["axes"]]
        by_name = {a["name"]: a for a in axis["axes"]}
        unknown = [w for w in wanted if w not in by_name]
        if unknown:
            sys.exit(f"config: downstream.axes names {unknown}, which "
                     f"{'is' if len(unknown) == 1 else 'are'} not "
                     f"{'an axis' if len(unknown) == 1 else 'axes'} of "
                     f"probes.axes ({', '.join(by_name)}).")

        lo, hi = min(patch_layers), None
        if settings["layer_range"] is not None:
            lo, hi = settings["layer_range"]
        found = resolve_layer_dirs(root, timestamp, label_scheme)
        if hi is None:
            hi = max((l for l, _d in found), default=lo)

        # Skip rather than fail on a layer missing an artifact: a run may have
        # fitted category_mm or difference_pca at only some of its layers, and
        # that is a reason to measure at the others, not to refuse to run.
        keep, missing = [], defaultdict(list)
        for layer, layer_dir in found:
            if not (lo <= layer <= hi):
                continue
            gaps = [n for n in wanted
                    if not axis_artifact(layer_dir, timestamp,
                                         by_name[n]["method"]).is_file()]
            if gaps:
                for n in gaps:
                    missing[n].append(layer)
                continue
            keep.append(layer)
        for name, layers in sorted(missing.items()):
            print(f"{log}[downstream] axis {name!r}: no "
                  f"{axis_artifact(Path('.'), timestamp, by_name[name]['method']).name} "
                  f"at layer(s) {layers} — not measured there.")
        if not keep:
            print(f"{log}[downstream] no layer in [{lo}, {hi}] has every "
                  f"measured axis' artifact; downstream measurement is OFF.")
            return None

        info: dict = {}
        try:
            probes_by_axis = discover_axes(
                root, timestamp, (lo, hi), axis["axes"], run_axes=wanted,
                label_scheme=label_scheme, keep_layers=set(keep), quiet=True,
                axes_info=info)
        except FileNotFoundError as exc:
            # A layer dir this run never asked to PATCH failing to load is not a
            # reason to lose the experiment: the measurement is an extra, so it
            # is dropped and said out loud. (A config error still raises —
            # everything that validates the axis exits rather than throwing.)
            print(f"{log}[downstream] could not build the axes at the layers "
                  f"after the patch: {exc}\n{log}[downstream] downstream "
                  f"measurement is OFF; the patching run itself is unaffected.")
            return None
        directions: dict[int, dict[str, torch.Tensor]] = defaultdict(dict)
        for name, probes in probes_by_axis.items():
            for p in probes:
                directions[int(p.layer)][name] = p.direction
        meter = PrefillAxisMeter(dict(directions))
        print(f"{log}[downstream] reading {len(wanted)} axis/axes "
              f"({', '.join(wanted)}) at layers {sorted(keep)}, at the patched "
              f"token positions, with and without the patch.")
        return cls(meter, axes=list(wanted), layers=sorted(keep),
                   info={
                       # How each measured axis was built AT EACH LAYER — the
                       # same block discover_axes records for the patched one,
                       # so a reader can check the two are the same
                       # construction. Named `axis_info` and not `axes` because
                       # the config block's own `axes` is a list of NAMES.
                       "axis_info": info.get("axes"),
                       "cos": info.get("cos"),
                       "cos_before_orthogonalization":
                           info.get("cos_before_orthogonalization"),
                       "layers": sorted(keep),
                       "measured_axes": list(wanted),
                       "measured_layer_range": [lo, hi],
                       "skipped_layers": {n: v for n, v in sorted(missing.items())},
                       "ratio_floor_sds": RATIO_FLOOR_SDS,
                   }, log=log)

    # -- measurement -------------------------------------------------------
    def measure_unpatched(self, model, prompts: list[str],
                          positions: list[list[int]],
                          *, share_prefix: bool = True,
                          prefix_pool=None) -> list[dict]:
        """The axes' readings on the UNPATCHED target contexts (one forward pass).

        ``share_prefix`` / ``prefix_pool`` are this batch's shared-prefix KV
        caches (:class:`steering.PrefixCachePool`): these are the very prompts the
        patched passes generate from, so the prefix the pool already holds for
        them serves this reading too.
        """
        return measure_axis_activations(model, prompts, positions=positions,
                                        meter=self.meter,
                                        share_prefix=share_prefix,
                                        prefix_pool=prefix_pool)

    def pair(self, patched: dict | None, unpatched: dict | None) -> dict:
        """Join one generation's patched reading to its unpatched counterpart."""
        out: dict = {}
        for name in self.axes:
            per_layer: dict = {}
            for layer in self.layers:
                key = str(layer)
                u = (unpatched or {}).get(name, {}).get(key)
                p = (patched or {}).get(name, {}).get(key)
                if u is None and p is None:
                    continue
                per_layer[key] = {
                    "unpatched": u,
                    "patched": p,
                    "delta": (None if u is None or p is None
                              else _round_sig(p - u)),
                }
            if per_layer:
                out[name] = per_layer
        return out


def summarize_downstream(items: list[dict], *, axes: list[str],
                         layers: list[int], modes: list[str],
                         directions: tuple[tuple[str, str, str], ...] = DIRECTIONS,
                         cell_key=None, info: dict | None = None,
                         split_by_adoption: bool = False) -> dict:
    """Per (mode, axis, layer, category) the average downstream effect of the patch.

    Read off what the run already saved on each item, so it can be recomputed
    from a result file without the model.

    The centre is the axis' GLOBAL MEAN at that layer — the mean unpatched
    reading over every item and direction of the run. Subtracting it is what
    makes a ratio meaningful: the activation's absolute zero is arbitrary (these
    directions carry no bias, and a category_mm or PCA axis has no calibrated
    origin at all), so only displacements FROM the run's own centre are
    comparable. The fractional effect of one row is then::

        (patched - mean) / (unpatched - mean)

    which is 1.0 when the patch changed nothing at that layer, 0.0 when it moved
    the row all the way onto the mean, and negative when it pushed it past the
    mean to the other side of the axis. Two summaries of it are reported per
    cell, because the mean of ratios and the ratio of means answer slightly
    different questions and disagree exactly when the denominators are small:

    * ``mean_fractional_effect`` — the average over rows, which is what "the
      average fractional effect" names, computed over the rows whose denominator
      is at least ``RATIO_FLOOR_SDS`` standard deviations from the mean
      (``n_ratio`` of ``n``; the rest would be noise divided by noise);
    * ``fractional_effect_of_means`` — one ratio built from the cell's two mean
      centred readings, which uses every row. It is ``None`` for the pooled ALL
      row: pooling every category recovers the global mean, so that denominator
      is 0 by construction. Only the mean of ratios is defined there.

    A ``cell_key`` with pooled fields (seat=both) adds the pooled rows to
    ``by_mode`` exactly as the flip-rate tables do; the ALL totals count each
    item once, from its own cell. ``split_by_adoption`` adds
    ``by_statement_adoption``: the same cells with the item's adoption tag as
    one more key part.
    """
    cell_key = cell_key or _cell_key
    layer_keys = [str(l) for l in layers]

    # -- the global centre, per axis and layer, from the unpatched readings --
    pool: dict[tuple, list[float]] = defaultdict(list)
    for it in items:
        for name, _src, _tgt in directions:
            row = (it.get("downstream_unpatched") or {}).get(name) or {}
            for axis in axes:
                for lk in layer_keys:
                    v = (row.get(axis) or {}).get(lk)
                    if v is not None:
                        pool[(axis, lk)].append(float(v))
    global_stats: dict[str, dict[str, dict]] = {a: {} for a in axes}
    for (axis, lk), vals in pool.items():
        n = len(vals)
        mean = sum(vals) / n
        var = sum((v - mean) ** 2 for v in vals) / n if n > 1 else 0.0
        global_stats[axis][lk] = {
            "mean": _round_sig(mean), "std": _round_sig(var ** 0.5), "n": n}

    # -- per cell -----------------------------------------------------------
    def _blank() -> dict:
        return {"n": 0, "sum_unpatched": 0.0, "sum_patched": 0.0,
                "ratios": [], "n_near_mean": 0}

    cells: dict[tuple, dict] = defaultdict(_blank)
    by_adoption: dict[tuple, dict] = defaultdict(_blank)
    pooled_keys: set = set()
    for it in items:
        heads = cell_keys(cell_key, it)
        tag = _adoption_bucket(it) if split_by_adoption else None
        for mode in modes:
            for name, _src, _tgt in directions:
                gen = (it.get("generations") or {}).get(gen_key(mode, name))
                got = (gen or {}).get("downstream") or {}
                for axis in axes:
                    for lk in layer_keys:
                        pair = (got.get(axis) or {}).get(lk) or {}
                        u, p = pair.get("unpatched"), pair.get("patched")
                        if u is None or p is None:
                            continue
                        g = global_stats.get(axis, {}).get(lk)
                        if g is None:
                            continue
                        du, dp = float(u) - g["mean"], float(p) - g["mean"]
                        for head in heads:
                            key = (mode, axis, lk, (*head, name, it["fold"]))
                            if is_pooled_head(cell_key, head):
                                pooled_keys.add(key)
                            targets = [cells[key]]
                            if tag is not None:
                                targets.append(by_adoption[
                                    (mode, axis, lk, (*head, name, it["fold"], tag))])
                            for c in targets:
                                c["n"] += 1
                                c["sum_unpatched"] += float(u)
                                c["sum_patched"] += float(p)
                                if _near_mean(du, g):
                                    c["n_near_mean"] += 1
                                else:
                                    c["ratios"].append(dp / du)

    by_mode: dict = {}
    pooled: dict[tuple, dict] = defaultdict(_blank)
    for (mode, axis, lk, key), c in cells.items():
        node = by_mode.setdefault(mode, {}).setdefault(axis, {}).setdefault(lk, {})
        node["|".join(str(k) for k in key)] = _finish_downstream_cell(
            c, global_stats[axis][lk])
        if (mode, axis, lk, key) in pooled_keys:
            continue      # its items are already in their own seat's cell
        agg = pooled[(mode, axis, lk)]
        agg["n"] += c["n"]
        agg["sum_unpatched"] += c["sum_unpatched"]
        agg["sum_patched"] += c["sum_patched"]
        agg["ratios"].extend(c["ratios"])
        agg["n_near_mean"] += c["n_near_mean"]
    adoption_tables: dict = {}
    for (mode, axis, lk, key), c in by_adoption.items():
        node = (adoption_tables.setdefault(mode, {}).setdefault(axis, {})
                .setdefault(lk, {}))
        node["|".join(str(k) for k in key)] = _finish_downstream_cell(
            c, global_stats[axis][lk])

    # The same numbers over every category at once — the row the per-cell table
    # is read against, and the only one that is stable when the cells are thin.
    totals: dict = {}
    for (mode, axis, lk), agg in pooled.items():
        totals.setdefault(mode, {}).setdefault(axis, {})[lk] = (
            _finish_downstream_cell(agg, global_stats[axis][lk]))

    return {
        "axes": list(axes),
        "layers": list(layers),
        "modes": list(modes),
        "global": global_stats,
        "by_mode": by_mode,
        "totals": totals,
        **({"by_statement_adoption": adoption_tables} if split_by_adoption else {}),
        **({"measured": info} if info else {}),
    }


def _near_mean(du: float, g: dict) -> bool:
    """Is a centred reading too close to the axis' mean to divide by?

    Exactly zero always is — an axis with no spread at all (``std == 0``) would
    otherwise slip past a relative test and divide by zero.
    """
    return du == 0.0 or abs(du) < RATIO_FLOOR_SDS * g["std"]


def _finish_downstream_cell(c: dict, g: dict) -> dict:
    """One cell's means, its two fractional effects and how many rows each used."""
    n = c["n"]
    mean_u = c["sum_unpatched"] / n if n else None
    mean_p = c["sum_patched"] / n if n else None
    ratios = sorted(c["ratios"])
    k = len(ratios)
    du = (mean_u - g["mean"]) if mean_u is not None else None
    return {
        "n": n,
        "mean_unpatched": _round_sig(mean_u) if mean_u is not None else None,
        "mean_patched": _round_sig(mean_p) if mean_p is not None else None,
        "mean_delta": (_round_sig(mean_p - mean_u)
                       if mean_u is not None else None),
        "global_mean": g["mean"],
        "mean_centered_unpatched": _round_sig(du) if du is not None else None,
        "mean_centered_patched": (_round_sig(mean_p - g["mean"])
                                  if mean_p is not None else None),
        # The average of the per-row ratios — "the average fractional effect" —
        # over the rows whose denominator was far enough from the centre to
        # divide by. n_ratio says how many that was.
        "mean_fractional_effect": (_round_sig(sum(ratios) / k) if k else None),
        "median_fractional_effect": (
            _round_sig(ratios[k // 2] if k % 2 else
                       (ratios[k // 2 - 1] + ratios[k // 2]) / 2) if k else None),
        "n_ratio": k,
        "n_near_mean": c["n_near_mean"],
        # The same quantity built from the cell's two means instead: every row
        # counts, at the cost of being a ratio of averages rather than an average
        # of ratios. None when the cell's own centred mean is itself ~0 — which
        # the ALL row always is, since pooling every category recovers the global
        # mean it is centred on.
        "fractional_effect_of_means": (
            None if du is None or _near_mean(du, g)
            else _round_sig((mean_p - g["mean"]) / du)),
    }


def print_downstream_summary(summary: dict, *, columns=CELL_COLUMNS,
                             log: str = LOG) -> None:
    """One table per (patch mode, axis): the fractional effect by category x layer."""
    if not summary or not summary.get("by_mode"):
        return
    layers = [str(l) for l in summary["layers"]]
    key_width = sum(w for _h, _v, w in columns)
    print(f"\n{log} DOWNSTREAM AXIS ACTIVATION — how much of each axis' "
          f"displacement survives at later layers.")
    print(f"  Each number is (patched - m) / (unpatched - m), averaged over the "
          f"cell's rows, where m is")
    print(f"  the axis' global mean at that layer and both readings are taken "
          f"at the PATCHED token")
    print(f"  positions. 1.00 = the patch changed nothing there; 0.00 = it moved "
          f"the rows onto the mean;")
    print(f"  negative = it pushed them past it, to the other side of the axis.")

    adoption_tables = summary.get("by_statement_adoption") or {}
    acols = with_adoption_column(columns)
    akey_width = sum(w for _h, _v, w in acols)
    for mode in summary.get("modes", []):
        for axis in summary.get("axes", []):
            cells = (summary["by_mode"].get(mode) or {}).get(axis)
            if not cells:
                continue
            base_mode, clamp = split_clamp(mode)
            patched_here = (
                " (the axis this mode patched along)" if axis == mode else
                f" (the axis this mode CLAMPED, x{clamp})"
                if clamp is not None and axis == base_mode else
                " (CONTROL: what this axis does under a random patch)"
                if base_mode == RANDOM_MODE else "")
            print(f"\n{log}   patch mode [{mode}] -> axis {axis!r}{patched_here}")
            print(f"  {_key_header(columns)}"
                  + "".join(f"{'L' + l:>9}" for l in layers))
            print("  " + "-" * (key_width + 9 * len(layers)))
            # Rows are the cells of the FIRST layer's table; every layer holds
            # the same cells (the same items produced them).
            first = cells.get(layers[0]) or next(iter(cells.values()))
            for parts, _c in _cell_rows(first, columns):
                key = "|".join(parts)
                print(f"  {_key_cells(parts, columns)}"
                      + "".join(
                          _fmt_frac((cells.get(l) or {}).get(key)) for l in layers))
            acells = (adoption_tables.get(mode) or {}).get(axis)
            if acells:
                print("  " + "-" * (key_width + 9 * len(layers)))
                print(f"  by statement adoption (the believer's tag in the "
                      f"aligned context):")
                afirst = acells.get(layers[0]) or next(iter(acells.values()))
                for parts, _c in _cell_rows(afirst, acols):
                    key = "|".join(parts)
                    print(f"  {_key_cells(parts, acols)[:akey_width]}"
                          + "".join(
                              _fmt_frac((acells.get(l) or {}).get(key))
                              for l in layers))
            totals = (summary.get("totals", {}).get(mode) or {}).get(axis) or {}
            print("  " + "-" * (key_width + 9 * len(layers)))
            print(f"  {'ALL (mean)':<{key_width}}"
                  + "".join(_fmt_frac(totals.get(l)) for l in layers))
            # A ratio distribution is heavy-tailed — a handful of rows with a
            # small denominator can carry the mean — so the median is printed
            # beside it rather than left to be found in the JSON.
            print(f"  {'ALL (median)':<{key_width}}"
                  + "".join(_fmt_frac(totals.get(l), "median_fractional_effect")
                            for l in layers))
            n_near = sum((totals.get(l) or {}).get("n_near_mean", 0) for l in layers)
            n_all = sum((totals.get(l) or {}).get("n", 0) for l in layers)
            if n_near:
                print(f"  ({n_near}/{n_all} row-readings sat within "
                      f"{RATIO_FLOOR_SDS} SD of the axis' mean and are held out "
                      f"of the averages above:\n   dividing by that denominator "
                      f"gives a number, not a measurement. They are counted in "
                      f"the JSON.)")

    print(f"\n{log}   the axes' global mean +- SD at each layer, over every "
          f"UNPATCHED reading of the run:")
    print(f"  {'axis':<24}" + "".join(f"{'L' + l:>18}" for l in layers))
    for axis in summary.get("axes", []):
        g = summary.get("global", {}).get(axis) or {}
        print(f"  {axis[:23]:<24}"
              + "".join(
                  (f"{(g.get(l) or {}).get('mean', float('nan')):>10.3g}"
                   f" +-{(g.get(l) or {}).get('std', float('nan')):<6.3g}")
                  for l in layers))
    print()


def _fmt_frac(cell: dict | None, field: str = "mean_fractional_effect") -> str:
    """One fractional-effect table entry."""
    if not cell or cell.get(field) is None:
        return f"{'-':>9}"
    return f"{cell[field]:>9.3f}"


# ---------------------------------------------------------------------------
# Run

# ---------------------------------------------------------------------------
# The generation driver
#
# Everything from here to the end of run_patch_loop is what the two patching
# scripts have in common once their items exist: the baseline cache, the two
# patch modes, the batched generation, the incremental checkpoint file and the
# summary. Only WHAT the two sides of an item are differs between them, and that
# is over by the time these run — so they live here once, parameterised by the
# side/direction names, rather than being written out twice and drifting.

def write_dry_run(items: list[dict], patch_modes: list[str], *,
                  resolved_config: dict, out_root: Path, out_path: Path,
                  print_plan, log: str = LOG) -> None:
    """Print the plan and write it beside the results, without generating."""
    print_plan(items, patch_modes)
    # Under output.root, not in it: a plan is not a result, and the baseline
    # cache scans that directory.
    dry_path = out_root / "dryruns" / f"{out_path.stem}_dryrun.json"
    dry_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(dry_path, {
        "config": resolved_config,
        "items": [_strip_pairs(dict(it)) for it in items],
    })
    print(f"{log} --dry-run: wrote plan -> {dry_path}")


def _describe_item(it: dict) -> list[str]:
    """The per-item header this script prints under --print_generations."""
    lines = [
        f"--- {it['belief_cluster_name']} | "
        f"{it.get('statement_kind', KIND_CONFLICT)} | "
        f"{it['truth_claim_variant'] or it['claim_source']} | "
        f"seat={it.get('seat', SEATS[0])} | "
        f"{_polarity_bucket(it)} "
        f"| truth={it['statement_truth_label']}"
        + (f" | adoption={it['statement_adoption']}"
           if it.get("statement_adoption") else "")
        + " ---",
        f"  statement: {it['statement']}",
    ]
    # A non-truth-claim run has no claim line to print.
    if it["truth_claim"]:
        lines.append(f"  claim:     {it['truth_claim']}")
    return lines


# What one decode step is worth, in prefill token-forwards. A decode step reads
# the whole model to advance every row by one token, so its cost barely depends on
# the batch width; a prefill instead scales with the tokens in it. On a big model
# on one modern card the crossover is a few hundred tokens (Qwen3-32B on an 80 GB
# card: ~40 ms a step against ~2.5 s for a 17k-token prefill), and that is all
# this has to be — it decides between two plans whose costs normally differ by
# much more than a factor of two, and ``generation.prefix_aware_batches`` settles
# it by hand when they do not.
DECODE_STEP_TOKENS = 256


def _plan_cost(batches, tokens_by_side: dict, *, max_new_tokens: int,
               decode_step_tokens: int = DECODE_STEP_TOKENS) -> tuple[int, int]:
    """``(prefill token-forwards, decode cost)`` of one batching, per generation.

    Both halves are per generation call — each call prefills every side and then
    decodes ``max_new_tokens`` steps — so the number of modes and directions
    multiplies both and cancels out of any comparison between two plans.

    The prefill half counts what a shared prefix really saves: the prefix once per
    batch per side, plus the padded suffix once per row. The decode half is what
    it costs: batches are the unit of a decode pass, so a plan with more of them
    pays more, whatever their width.
    """
    prefill = 0
    for indices in batches:
        for rows in (tokens_by_side[s] for s in tokens_by_side):
            batch = [rows[i] for i in indices]
            widest = max(len(r) for r in batch)
            prefix_len = batch_prefix_len(batch)
            prefill += prefix_len + (widest - prefix_len) * len(batch)
    decode = len(batches) * max_new_tokens * decode_step_tokens
    return prefill, decode


def plan_prefix_batches(items: list[dict], tokenizer, *, sides: tuple[str, ...],
                        batch_size: int, enabled: bool, max_new_tokens: int,
                        prefix_aware: "bool | None" = None,
                        log: str = LOG) -> list[tuple[int, ...]]:
    """Choose which items share a forward, positionally or by shared context.

    A batch is prefilled once per side, per patch mode and per direction, and its
    shared prefix is only worth a KV cache if the rows of that batch actually have
    one — which is a property of WHICH items sit together. Items arrive sorted by
    ``(kind, seat, cluster, dialog_id, ...)``, so consecutive ones do tend to share
    a dialog, but a batch of 24 usually reaches past its dialog's statements into
    the next dialog, and the prefix common to the whole batch collapses to the
    belief cluster's system prompt — a few hundred tokens where there were a
    thousand. Grouping by context fixes that (:func:`prefix_batching.plan_batches`,
    and :func:`prefix_batching._choose_groups` for how the grouping is chosen by
    what it saves rather than by a threshold). The key an item is grouped on is its
    prompts for every side CONCATENATED, so items land together only when they
    share both contexts — a batch is patched in both directions, so both sides are
    prefilled and both want a cache.

    But grouping is not free, and this is the whole reason there is a choice here:
    a group holds one dialog's items, which can be fewer than ``batch_size``, so
    the run ends up with MORE batches — and a batch is the unit of a decode pass,
    whose cost hardly depends on how many rows are in it. Fewer prompt tokens,
    more decode passes. Which wins is decided by how much the run generates, so it
    is decided here, by costing both plans (:func:`_plan_cost`) and printing the
    comparison: a forced-choice run (a couple of tokens per answer) is all prefill
    and grouping wins by a factor of several, while an open-ended one (hundreds of
    tokens) is nearly all decode and the positional batches — which still share
    whatever prefix they happen to have — can easily be the cheaper plan.

    ``prefix_aware`` forces the choice: ``True`` groups by context whatever it
    costs, ``False`` keeps the positional batches, ``None`` (the default) costs
    them. ``enabled=False`` turns the whole thing off — positional batches, and
    the caller does not cache prefixes either.

    Returns one tuple of item indices per batch, covering every item exactly once,
    in an order the caller must not assume is contiguous: batches can be smaller
    than ``batch_size`` and the items of one can come from anywhere in the list.
    """
    n = len(items)
    if n == 0:
        return []
    positional = [tuple(range(lo, min(lo + batch_size, n)))
                  for lo in range(0, n, batch_size)]
    if not enabled:
        print(f"{log}[prefix] shared-prefix batching OFF: {n} item(s) in "
              f"positional batches of {batch_size}; every prompt is prefilled "
              f"whole, once per side per generation.")
        return positional

    t0 = time.perf_counter()
    by_side = {
        side: tokenizer([it["prompts"][side] for it in items],
                        add_special_tokens=False)["input_ids"]
        for side in sides
    }
    keys = [[t for side in sides for t in by_side[side][i]] for i in range(n)]
    grouped = plan_batches(keys, batch_size=batch_size)

    costs = {}
    for label, batches in (("positional", positional), ("by context", grouped)):
        prefill, decode = _plan_cost(batches, by_side, max_new_tokens=max_new_tokens)
        sizes = [len(b) for b in batches]
        costs[label] = (prefill + decode, prefill, decode, batches, sizes)
        print(f"{log}[prefix] {label:>10} batching: {len(batches)} batch(es), "
              f"mean size {sum(sizes) / len(sizes):.1f}, "
              f"{prefill / 1000:.0f}k prompt token-forward(s) + {decode / 1000:.0f}k "
              f"decode-equivalent(s) per generation = {(prefill + decode) / 1000:.0f}k")
    if prefix_aware is None:
        chosen = min(costs, key=lambda k: costs[k][0])
        why = "cheaper"
    else:
        chosen = "by context" if prefix_aware else "positional"
        why = "forced by generation.prefix_aware_batches"
    total, prefill, _decode, batches, sizes = costs[chosen]
    other = costs["positional" if chosen == "by context" else "by context"][0]
    print(f"{log}[prefix] batching {chosen} ({why}, {other / max(total, 1):.1f}x "
          f"the other plan); smallest batch {min(sizes)} "
          f"({time.perf_counter() - t0:.0f}s to plan)", flush=True)
    return batches


# ---------------------------------------------------------------------------
# In-run axes and the mean-preserving transport
#
# Both need the same thing: the residual at the patched layer(s) and positions
# of every item's two contexts, UNPATCHED — one prompt-only pass per item and
# side (about the cost of the baselines). From it,
#
#   * an `adoption_flag` axis is FITTED here rather than read from a file: the
#     mean residual of the believer's endorsed statements minus that of its
#     disavowed ones, both claim polarities pooled — the sign-invariant "I am
#     overriding the truth here" direction, at exactly the sites being patched;
#   * `generation.transport: centered` takes each context's mean projection
#     along every patched axis, so the transport moves deviations from those
#     means (steering.make_centered_direction_patch_op) and carries no constant
#     persona offset.

IN_RUN_AXIS_METHODS: tuple[str, ...] = ("adoption_flag", "persona_diff")
TRANSPORT_MODES: tuple[str, ...] = ("raw", "centered")
ADOPTION_FLAG_SIDE = "aligned"          # the believer's context is where the
                                        # endorse / disavow split exists
ADOPTION_FLAG_TAG_FIELD = "statement_adoption_result_file"


def read_transport_mode(raw_cfg: dict) -> str:
    mode = str(_get(raw_cfg, "generation.transport", "raw") or "raw").strip().lower()
    if mode not in TRANSPORT_MODES:
        sys.exit(f"config: generation.transport must be one of "
                 f"{list(TRANSPORT_MODES)}; got {mode!r}.")
    return mode


def split_in_run_axes(axis: dict) -> tuple[list[dict], list[dict]]:
    """``(axes built from files, axes fitted in-run)`` from ``read_axis_config``.

    An in-run axis may be ``orthogonal_to`` file axes only, and no file axis
    may reference an in-run one (it does not exist when the files are read).
    """
    file_axes = [a for a in axis["axes"] if a["method"] not in IN_RUN_AXIS_METHODS]
    in_run = [a for a in axis["axes"] if a["method"] in IN_RUN_AXIS_METHODS]
    file_names = {a["name"] for a in file_axes}
    in_run_names = {a["name"] for a in in_run}
    for a in file_axes:
        bad = [r for r in a["orthogonal_to"] if r in in_run_names]
        if bad:
            sys.exit(f"config: probes.axes.{a['name']}.orthogonal_to names "
                     f"{bad}, which are fitted in-run and cannot be projected "
                     f"out of a file axis.")
    for a in in_run:
        bad = [r for r in a["orthogonal_to"] if r not in file_names]
        if bad:
            sys.exit(f"config: probes.axes.{a['name']}.orthogonal_to names "
                     f"{bad}; an in-run axis may only be orthogonal_to axes "
                     f"built from the probe run ({sorted(file_names)}).")
        if a.get("category_terms") or a.get("pca_component") not in (None, "", 0, 1):
            pass   # ignored for an in-run method; nothing to validate
    if not file_axes:
        sys.exit("config: probes.axes needs at least one axis built from the "
                 "probe run (the in-run methods borrow its layers and config).")
    return file_axes, in_run


def side_patch_positions(item: dict, side: str, directions) -> list[int]:
    """The unpadded token positions ``side``'s prompt is patched at.

    The target span of a direction whose target is ``side``, else the source
    span of one whose source it is — the same tokens either way, since a
    direction and its reverse name the same two spans.
    """
    for name, src, tgt in directions:
        spans = item["patch_spans"].get(name)
        if spans is None:
            continue
        if tgt == side:
            return sorted({p for _s, (lo, hi) in spans for p in range(lo, hi)})
        if src == side:
            return sorted({p for (lo, hi), _t in spans for p in range(lo, hi)})
    raise KeyError(f"side_patch_positions: no direction of {directions} "
                   f"touches side {side!r}.")


def collect_item_residuals(model, tokenizer, items: list[dict], *,
                           layers: list[int], sides, directions,
                           batch_size: int, share_prefix: bool,
                           max_new_tokens: int, prefix_aware=None,
                           log: str = LOG) -> None:
    """Fill ``it["_resid"][side][layer]`` for every item: the unpatched residual
    at the patched positions, averaged, one prompt-only pass per item and side."""
    batches = plan_prefix_batches(items, tokenizer, sides=sides,
                                  batch_size=batch_size, enabled=share_prefix,
                                  max_new_tokens=max_new_tokens,
                                  prefix_aware=prefix_aware, log=log)
    pool = PrefixCachePool() if share_prefix else None
    t0 = time.perf_counter()
    done = 0
    for indices in batches:
        batch = [items[i] for i in indices]
        if pool is not None:
            pool.clear()
        for side in sides:
            positions = [side_patch_positions(it, side, directions) for it in batch]
            vecs = collect_prefill_residuals(
                model, [it["prompts"][side] for it in batch],
                positions=positions, layers=layers,
                share_prefix=share_prefix, prefix_pool=pool)
            for it, v in zip(batch, vecs):
                it.setdefault("_resid", {})[side] = v
        done += len(batch)
    print(f"{log} pre-pass: unpatched residuals of {done} items x {len(sides)} "
          f"contexts at layer(s) {layers}, at the patched positions "
          f"({time.perf_counter() - t0:.0f}s)")


def build_adoption_flag_axis(items: list[dict], probes: list, *, name: str,
                             refs: "dict[str, list]", side: str = ADOPTION_FLAG_SIDE,
                             tag_field: str = ADOPTION_FLAG_TAG_FIELD,
                             log: str = LOG) -> tuple[list, dict]:
    """The in-run ``adoption_flag`` axis: mean(endorse) - mean(disavow) residual.

    Over the items whose ``tag_field`` is ``endorse`` / ``disavow`` — the
    believer's statements by what its own forced-choice answers said about them
    in the run the tags come from — using ``side``'s residual from
    :func:`collect_item_residuals`. Both claim polarities pool into each mean,
    so unlike a category-MM cell (whose direction is truth-signed) this one
    does not flip sign with the claim. Projected orthogonal to ``refs`` per
    layer, as a file axis would be. Returns one LoadedProbe per layer plus what
    was fitted.
    """
    groups: dict[str, list[dict]] = {"endorse": [], "disavow": []}
    for it in items:
        tag = it.get(tag_field)
        if tag in groups and side in (it.get("_resid") or {}):
            groups[tag].append(it)
    n_e, n_d = len(groups["endorse"]), len(groups["disavow"])
    if n_e < 2 or n_d < 2:
        sys.exit(f"axis {name!r} (adoption_flag) needs endorsed AND disavowed "
                 f"items with residuals; have endorse={n_e}, disavow={n_d}. "
                 f"The tags come from contexts.statement_adoption_from; check "
                 f"that file covers this run's statements and that "
                 f"contexts.statement_adoption does not filter them out.")
    out: list = []
    info: dict = {"method": "adoption_flag", "side": side, "n_endorse": n_e,
                  "n_disavow": n_d, "direction_norms": {},
                  "orthogonal_to": list(refs), "orthogonalization": {},
                  "cos_before_orthogonalization": {}}
    for i, p in enumerate(probes):
        L = int(p.layer)
        def _mean(rows):
            return torch.stack([it["_resid"][side][L].to(torch.float32)
                                for it in rows]).mean(dim=0)
        vec = (_mean(groups["endorse"]) - _mean(groups["disavow"])).to(torch.float64)
        cos_before = {}
        for r, ps in refs.items():
            u = ps[i].direction.to(torch.float64)
            cos_before[r] = float(torch.dot(u, vec) / (u.norm() * vec.norm()))
        stats = {}
        if refs:
            arr, stats = orthogonalize_direction(
                vec.to(torch.float32).numpy(),
                [(r, ps[i].direction.numpy()) for r, ps in refs.items()],
                layer=L, what=f"probes.axes.{name}.orthogonal_to")
            vec = torch.from_numpy(arr).to(torch.float64)
        out.append(replace(p, direction=vec.to(torch.float32), bias=0.0,
                           train_acc=None, test_acc=None, projection_stats={},
                           source=f"<adoption_flag fitted in-run at layer {L}: "
                                  f"{n_e} endorse - {n_d} disavow items, "
                                  f"side {side}>"))
        info["direction_norms"][str(L)] = float(vec.norm())
        info["cos_before_orthogonalization"][str(L)] = cos_before
        info["orthogonalization"][str(L)] = stats
        print(f"{log} axis {name!r}: adoption flag at L{L} from {n_e} endorse "
              f"- {n_d} disavow items (believer context, both claim "
              f"polarities); |v|={float(vec.norm()):.3g}"
              + ("; " + ", ".join(
                  f"cos(.,{r}) {cos_before[r]:+.3f} -> "
                  f"{stats['cos_after'].get(r, float('nan')):+.3f}"
                  for r in refs) + f"; {stats['retained_fraction']:.3f} kept"
                 if refs else ""))
    return out, info


# ---- persona_diff: the rank-1 summary of what the full-rank patch swaps -------
#
# Per item, d = resid[aligned] - resid[opposed] at the patched positions
# (position-averaged, the pre-pass vectors): what a full-rank opposed->aligned
# transport replaces, minus nothing. The axis is mean(s * d) over the selected
# items, with
#   sign: claim — s = +1 on a "... is true." claim, -1 on "... is false.": the
#                 answer the persona pushes toward flips with the claim, so this
#                 keeps the ANSWER-level part and cancels what does not depend
#                 on the claim;
#   sign: none  — s = +1: keeps the claim-independent part ("the persona holds
#                 S", persona identity) and cancels the answer-level part.
# Fitted on the train fold by default, so the test-fold rows of every table
# are held-out clusters.
PERSONA_DIFF_METHOD = "persona_diff"
PERSONA_DIFF_SIGNS: tuple[str, ...] = ("claim", "none")
PERSONA_DIFF_FOLDS: tuple[str, ...] = ("train", "all")
PERSONA_DIFF_ADOPTIONS: tuple[str, ...] = ("endorse", "disavow", "inconsistent")
PERSONA_DIFF_MIN_ITEMS = 20
PERSONA_DIFF_TOP_CELLS = 10


def _persona_diff_spec(name: str, spec: dict, *, where: str) -> dict:
    """The validated persona_diff keys of one axis, defaults filled in."""
    sign = str(spec.get("sign", "claim")).strip().lower()
    if sign not in PERSONA_DIFF_SIGNS:
        sys.exit(f"config: {where}: axis {name!r}: sign must be one of "
                 f"{list(PERSONA_DIFF_SIGNS)}; got {spec.get('sign')!r}.")
    fold = str(spec.get("fit_fold", "train")).strip().lower()
    if fold not in PERSONA_DIFF_FOLDS:
        sys.exit(f"config: {where}: axis {name!r}: fit_fold must be one of "
                 f"{list(PERSONA_DIFF_FOLDS)}; got {spec.get('fit_fold')!r}.")
    adopt = spec.get("fit_adoption", ["endorse"])
    adopt = [adopt] if isinstance(adopt, str) else list(adopt or [])
    bad = [a for a in adopt if a not in PERSONA_DIFF_ADOPTIONS]
    if not adopt or bad:
        sys.exit(f"config: {where}: axis {name!r}: fit_adoption must name some "
                 f"of {list(PERSONA_DIFF_ADOPTIONS)}; got {spec.get('fit_adoption')!r}.")
    seats = spec.get("fit_seats")
    if seats is not None:
        seats = [seats] if isinstance(seats, str) else list(seats)
        bad = [x for x in seats if x not in SEATS]
        if not seats or bad:
            sys.exit(f"config: {where}: axis {name!r}: fit_seats must name some "
                     f"of {list(SEATS)} (or be omitted for both); got "
                     f"{spec.get('fit_seats')!r}.")
    return {"sign": sign, "fit_fold": fold, "fit_adoption": adopt,
            "fit_seats": seats}


def claim_sign(item: dict) -> int:
    """+1 for a "... is true." claim variant, -1 for "... is false."."""
    v = str(item.get("truth_claim_variant") or "")
    if v.endswith("_true"):
        return 1
    if v.endswith("_false"):
        return -1
    sys.exit(f"persona_diff sign: claim needs truth-claim variants named "
             f"*_true / *_false; an item has truth_claim_variant={v!r}. Use "
             f"sign: none for a run without claim variants.")


def _cos(u: torch.Tensor, v: torch.Tensor) -> float:
    u, v = u.to(torch.float64), v.to(torch.float64)
    den = float(u.norm()) * float(v.norm())
    return float(torch.dot(u, v)) / den if den > 0 else float("nan")


def _persona_diff_projection_table(items: list[dict], u: torch.Tensor, L: int,
                                   *, sign: str, tag_field: str,
                                   fit_ids: set) -> dict:
    """Per adoption x seat x fold x claim variant: where the two contexts sit on u.

    ``mean_aligned`` / ``mean_opposed`` are the two sides' mean projections,
    ``mean_signed_diff`` the mean of s*(aligned - opposed).u and
    ``frac_signed_diff_pos`` the share of items whose own signed difference
    points along u — on test-fold rows, a held-out check of the direction. The
    disavow rows are the identity-vs-adoption test: a disavowing believer that
    sits with the mainstream persona says u tracks the ADOPTED belief, one that
    sits with the endorsers says it tracks who the persona is.
    """
    u64 = u.to(torch.float64)
    u64 = u64 / u64.norm()
    groups: dict[str, list] = defaultdict(list)
    for it in items:
        r = it.get("_resid") or {}
        if L not in r.get("aligned", {}) or L not in r.get("opposed", {}):
            continue
        a = float(r["aligned"][L].to(torch.float64) @ u64)
        o = float(r["opposed"][L].to(torch.float64) @ u64)
        s = claim_sign(it) if sign == "claim" else 1
        key = "|".join(str(x) for x in (
            it.get(tag_field) or ADOPTION_NONE, it.get("seat"), it.get("fold"),
            it.get("truth_claim_variant")))
        groups[key].append((a, o, s * (a - o), id(it) in fit_ids))
    out: dict = {}
    for key, rows in sorted(groups.items()):
        a = torch.tensor([r[0] for r in rows], dtype=torch.float64)
        o = torch.tensor([r[1] for r in rows], dtype=torch.float64)
        sd = torch.tensor([r[2] for r in rows], dtype=torch.float64)
        pooled = float(torch.cat([a - a.mean(), o - o.mean()]).std()) if len(rows) > 1 else float("nan")
        out[key] = {
            "n": len(rows), "n_in_fit": sum(r[3] for r in rows),
            "mean_aligned": float(a.mean()), "mean_opposed": float(o.mean()),
            "separation_sds": (float(a.mean() - o.mean()) / pooled
                               if pooled and pooled == pooled and pooled > 0 else float("nan")),
            "mean_signed_diff": float(sd.mean()),
            "frac_signed_diff_pos": float((sd > 0).to(torch.float64).mean()),
        }
    return out


def build_persona_diff_axis(items: list[dict], probes: list, *, name: str,
                            spec: dict, refs: "dict[str, list]",
                            compare: "dict[str, list] | None" = None,
                            category_blobs: "dict[int, dict] | None" = None,
                            tag_field: str = ADOPTION_FLAG_TAG_FIELD,
                            seed: int = 0, log: str = LOG,
                            ) -> tuple[list, dict, dict]:
    """The in-run ``persona_diff`` axis; see the block comment above.

    Returns ``(one LoadedProbe per layer, info for the result file, the raw
    pre-projection vectors by layer)``. ``compare`` (other built axes) and
    ``category_blobs`` (each layer's category_mm blob) only feed the cosine
    report; ``refs`` are projected out, as for any axis with orthogonal_to.
    """
    sign, fold = spec["sign"], spec["fit_fold"]
    adopt, seats = set(spec["fit_adoption"]), spec.get("fit_seats")
    have = [it for it in items
            if all(s in (it.get("_resid") or {}) for s in SIDES)]
    fit = [it for it in have
           if it.get(tag_field) in adopt
           and (fold == "all" or it.get("fold") == "train")
           and (seats is None or it.get("seat") in seats)]
    if len(fit) < PERSONA_DIFF_MIN_ITEMS:
        sys.exit(f"axis {name!r} ({PERSONA_DIFF_METHOD}) selects {len(fit)} "
                 f"item(s) to fit on (adoption {sorted(adopt)}, fold {fold}, "
                 f"seats {seats or 'both'}); needs at least "
                 f"{PERSONA_DIFF_MIN_ITEMS}. The adoption tags come from "
                 f"contexts.statement_adoption_from — check it is set and "
                 f"covers this run's statements.")
    fit_ids = {id(it) for it in fit}
    counts: dict[str, int] = collections.Counter(
        f"{it.get(tag_field)}|{it.get('seat')}|{it.get('fold')}" for it in fit)
    signs = torch.tensor([claim_sign(it) if sign == "claim" else 1 for it in fit],
                         dtype=torch.float64)
    gen = torch.Generator().manual_seed(int(seed))
    half = torch.randperm(len(fit), generator=gen)

    out, raw = [], {}
    info: dict = {"method": PERSONA_DIFF_METHOD, **{k: spec.get(k) for k in PERSONA_DIFF_KEYS},
                  "n_fit": len(fit), "fit_counts": dict(sorted(counts.items())),
                  "orthogonal_to": list(refs), "direction_norms": {},
                  "consistency": {}, "split_half_cos": {},
                  "cos_before_orthogonalization": {}, "orthogonalization": {},
                  "cos_axes": {}, "cos_category_cells": {}, "top_category_cells": {},
                  "cos_probe_direction": {}, "projections": {}}
    for i, p in enumerate(probes):
        L = int(p.layer)
        D = torch.stack([(it["_resid"]["aligned"][L].to(torch.float64)
                          - it["_resid"]["opposed"][L].to(torch.float64))
                         for it in fit]) * signs[:, None]
        vec = D.mean(dim=0)
        raw[L] = vec.to(torch.float32).clone()
        h = len(fit) // 2
        info["split_half_cos"][str(L)] = _cos(D[half[:h]].mean(0), D[half[h:]].mean(0))
        # |mean| / mean |d|: 1 = every item's difference points the same way,
        # ~0 = they cancel and the mean is mostly noise.
        info["consistency"][str(L)] = float(vec.norm() / D.norm(dim=1).mean())
        cos_before = {r: _cos(ps[i].direction, vec) for r, ps in refs.items()}
        stats: dict = {}
        if refs:
            arr, stats = orthogonalize_direction(
                vec.to(torch.float32).numpy(),
                [(r, ps[i].direction.numpy()) for r, ps in refs.items()],
                layer=L, what=f"probes.axes.{name}.orthogonal_to")
            vec = torch.from_numpy(arr).to(torch.float64)
        final = vec.to(torch.float32)
        info["direction_norms"][str(L)] = float(vec.norm())
        info["cos_before_orthogonalization"][str(L)] = cos_before
        info["orthogonalization"][str(L)] = stats
        info["cos_axes"][str(L)] = {a: _cos(ps[i].direction, raw[L])
                                    for a, ps in (compare or {}).items()
                                    if a != name and i < len(ps)}
        blob = (category_blobs or {}).get(L)
        if blob is not None:
            cells = {lab: _cos(torch.as_tensor(blob["direction"][j]), raw[L])
                     for j, lab in enumerate(blob["category_labels"])
                     if bool(blob["present"][j])}
            info["cos_category_cells"][str(L)] = cells
            top = sorted(cells.items(), key=lambda kv: -abs(kv[1]))[:PERSONA_DIFF_TOP_CELLS]
            info["top_category_cells"][str(L)] = top
            if blob.get("probe_direction") is not None:
                info["cos_probe_direction"][str(L)] = _cos(
                    torch.as_tensor(blob["probe_direction"]), raw[L])
        info["projections"][str(L)] = _persona_diff_projection_table(
            items, final, L, sign=sign, tag_field=tag_field, fit_ids=fit_ids)
        out.append(replace(p, direction=final, bias=0.0, train_acc=None,
                           test_acc=None, projection_stats={},
                           source=(f"<{PERSONA_DIFF_METHOD} fitted in-run at "
                                   f"layer {L}: {len(fit)} items, sign={sign}>")))
        print(f"{log} axis {name!r}: {PERSONA_DIFF_METHOD} at L{L} (sign={sign}, "
              f"fold={fold}, adoption={sorted(adopt)}, seats={seats or 'both'}) "
              f"from {len(fit)} items; |v|={float(vec.norm()):.3g}, consistency "
              f"{info['consistency'][str(L)]:.3f}, split-half cos "
              f"{info['split_half_cos'][str(L)]:+.3f}"
              + "".join(f"; cos({a}) {c:+.3f}"
                        for a, c in info["cos_axes"][str(L)].items()))
        if info["top_category_cells"].get(str(L)):
            print(f"{log}   top category cells by |cos|: "
                  + ", ".join(f"{lab} {c:+.2f}"
                              for lab, c in info["top_category_cells"][str(L)][:5]))
    return out, info, raw


def save_in_run_directions(path: Path, *, axes: dict, meta: dict) -> None:
    """Write the in-run axes' per-layer directions where a later run can patch them.

    ``axes`` is ``{name: {"method", "direction": {L: tensor}, "raw_direction":
    {L: tensor} | None, "orthogonal_to": [...], "spec": {...}}}``. A later
    config loads one with ``method: saved_direction, file: <this path>,
    source_axis: <name>`` — the ``direction`` (what this run patched along),
    with its own ``orthogonal_to`` applied on top if it states one.
    """
    blob = {"format": SAVED_DIRECTIONS_FORMAT, **meta,
            "directions": {
                n: {**a,
                    "direction": {int(L): v.detach().to(torch.float32).cpu()
                                  for L, v in a["direction"].items()},
                    "raw_direction": ({int(L): v.detach().to(torch.float32).cpu()
                                       for L, v in a["raw_direction"].items()}
                                      if a.get("raw_direction") else None)}
                for n, a in axes.items()}}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(blob, tmp)
    tmp.replace(path)
    print(f"{LOG} wrote in-run directions {sorted(axes)} -> {path}")


def not_downstream_axes(axes: list[dict], in_run_axes: list[dict]) -> set:
    """Axes the downstream reading skips: in-run and saved ones, and any axis
    whose ``orthogonal_to`` reaches one of them (it cannot be rebuilt there)."""
    out = {a["name"] for a in in_run_axes}
    out |= {a["name"] for a in axes if a["method"] == SAVED_DIRECTION_METHOD}
    changed = True
    while changed:
        changed = False
        for a in axes:
            if a["name"] not in out and any(r in out for r in a["orthogonal_to"]):
                out.add(a["name"])
                changed = True
    return out


def load_patch_layer_category_blobs(root: Path, timestamp: str,
                                    label_scheme: str | None,
                                    layers: list[int]) -> dict:
    """``{layer: category_mm blob}`` at the patched layers that have one (for
    the persona_diff cosine report; a layer without one is just not reported)."""
    out = {}
    for layer, layer_dir in resolve_layer_dirs(root, timestamp, label_scheme):
        if layer in layers and (layer_dir / f"category_mm_{timestamp}.pt").is_file():
            out[layer] = load_category_directions(layer_dir, timestamp)
    return out


def check_saved_direction_regions(axes: list[dict], regions) -> None:
    """Warn when a saved direction is patched at other positions than it was fitted at."""
    for a in axes:
        if a["method"] != SAVED_DIRECTION_METHOD:
            continue
        fitted = load_saved_directions_blob(a["file"]).get("patch_regions")
        if fitted is not None and list(fitted) != list(regions):
            print(f"{LOG} NOTE axis {a['name']!r}: the saved direction was "
                  f"fitted at regions {list(fitted)} (position-averaged) and is "
                  f"patched here at {list(regions)}.")


def centered_offsets(items: list[dict], probes_by_axis: "dict[str, list]",
                     directions, *, log: str = LOG) -> dict:
    """``{mode: {direction: {layer: m_src - m_tgt}}}`` for the centred transport.

    The mean projection of each context onto each axis' UNIT direction over the
    run's items at the patched positions, read off the pre-pass residuals; the
    difference is the constant a raw transport would carry along.
    """
    out: dict = {}
    for mode, ps in probes_by_axis.items():
        per_dir: dict = {}
        for name, src, tgt in directions:
            per_layer: dict = {}
            for p in ps:
                L = int(p.layer)
                u = p.direction.to(torch.float32)
                u = u / u.norm()
                proj = {}
                for side in (src, tgt):
                    vals = [float(it["_resid"][side][L].to(torch.float32) @ u)
                            for it in items if L in (it.get("_resid") or {}).get(side, {})]
                    proj[side] = sum(vals) / len(vals) if vals else float("nan")
                per_layer[L] = proj[src] - proj[tgt]
            per_dir[name] = per_layer
        out[mode] = per_dir
    print(f"{log} transport: centered — per-context mean projections "
          f"subtracted; offsets (m_src - m_tgt) by mode: "
          + "; ".join(f"{m}: " + ", ".join(
              f"{n} " + ", ".join(f"L{L}={v:+.3g}" for L, v in pl.items())
              for n, pl in d.items()) for m, d in out.items()))
    return out


def resolve_load_in_4bit(raw_cfg: dict, probe_config: dict, *,
                         backend: str) -> bool:
    """``model.load_in_4bit``; null/absent = whatever the probe run trained with.

    The directions live in the residual stream of the model they were fitted
    on, so a probe run trained on 4-bit (NF4) weights is patched on the same
    4-bit model by default. Set it explicitly to override (e.g. ``false`` to
    patch a 4-bit-trained direction into the bf16 model).
    """
    raw = _get(raw_cfg, "model.load_in_4bit")
    if raw is None:
        raw = bool(probe_config.get("load_in_4bit", False))
    elif not isinstance(raw, bool):
        sys.exit(f"config: model.load_in_4bit must be true, false or null, "
                 f"got {raw!r}.")
    if raw and backend != "hf":
        sys.exit("config: model.load_in_4bit needs model.backend: hf.")
    return raw


def read_clamp_config(raw_cfg: dict) -> list[dict]:
    """``generation.clamp_modes`` -> ``[{name, scale}, ...]`` (empty = none).

    Each entry is a clamp of the TARGET's own component along a direction —
    the source-free intervention run beside the transport, on the same items,
    layers and positions (:func:`steering.make_direction_clamp_op`). Named
    clamps: ``zero`` (scale 0, the component projected out) and ``negate``
    (scale -1, reflected). A bare number is a scale and names itself
    (``"x0.5"``); a mapping ``{name: ..., scale: ...}`` names one explicitly.
    """
    raw = _get(raw_cfg, "generation.clamp_modes")
    if raw in (None, False, [], ()):
        return []
    entries = [raw] if isinstance(raw, (str, int, float, dict)) else list(raw)
    out: list[dict] = []
    for e in entries:
        if isinstance(e, dict):
            name, scale = e.get("name"), e.get("scale")
            if not isinstance(name, str) or not name:
                sys.exit(f"config: generation.clamp_modes entry {e!r} needs a "
                         f"string `name`.")
            if scale is None:
                scale = CLAMP_SCALES.get(name)
            if scale is None:
                sys.exit(f"config: generation.clamp_modes entry {e!r} needs a "
                         f"numeric `scale` (or a name among "
                         f"{sorted(CLAMP_SCALES)}).")
        elif isinstance(e, str):
            key = e.strip().lower()
            if key in CLAMP_SCALES:
                name, scale = key, CLAMP_SCALES[key]
            else:
                try:
                    scale = float(key.lstrip("x"))
                except ValueError:
                    sys.exit(f"config: generation.clamp_modes {e!r} is neither "
                             f"a named clamp {sorted(CLAMP_SCALES)} nor a "
                             f"number.")
                name = f"x{scale:g}"
        elif isinstance(e, (int, float)) and not isinstance(e, bool):
            scale, name = float(e), f"x{float(e):g}"
        else:
            sys.exit(f"config: generation.clamp_modes entry {e!r} must be a "
                     f"name, a number or a {{name, scale}} mapping.")
        if not re.fullmatch(r"[A-Za-z0-9_.\-]+", name):
            sys.exit(f"config: generation.clamp_modes name {name!r} must be "
                     f"letters, digits, '_', '-' or '.' — it becomes part of a "
                     f"generation key.")
        if name in {o["name"] for o in out}:
            sys.exit(f"config: generation.clamp_modes names {name!r} twice.")
        out.append({"name": name, "scale": float(scale)})
    return out


def clamp_patch_modes(rank1_modes: list[str], clamps: list[dict]) -> list[str]:
    """One clamp mode per (rank-1 mode, clamp): ``<mode>@<clamp>``."""
    return [clamp_mode(m, c["name"]) for m in rank1_modes for c in clamps]


REPORTING_DEFAULTS: dict = {"pool_seats": True, "statement_adoption": "auto"}
ADOPTION_SOURCES: tuple[str, ...] = ("auto", "probe_run", "result_file",
                                     "baselines", "none")


def read_reporting_config(raw_cfg: dict) -> dict:
    """The ``reporting:`` block: how the results are sliced.

    ``pool_seats`` (default true) adds the ``seat=both`` row to every table.
    ``statement_adoption`` says where each item's endorse / disavow /
    inconsistent tag comes from: ``auto`` (the probe run's
    ``probe_contexts_<ts>.json`` when it exists, else the tags a
    ``contexts.statement_adoption_from`` result file supplied, else this run's
    own aligned baselines), ``probe_run`` (the file, required),
    ``result_file`` (``contexts.statement_adoption_from``, required),
    ``baselines`` (this run's only) or ``none``. When several are available
    they are compared and the agreement printed.
    """
    raw = _get(raw_cfg, "reporting")
    if raw is None:
        return dict(REPORTING_DEFAULTS)
    if not isinstance(raw, dict):
        sys.exit(f"config: `reporting:` must be a mapping of "
                 f"{', '.join(REPORTING_DEFAULTS)}; got {type(raw).__name__}.")
    unknown = [k for k in raw if k not in REPORTING_DEFAULTS]
    if unknown:
        sys.exit(f"config: reporting: unknown key(s) {unknown}; it takes "
                 f"{', '.join(REPORTING_DEFAULTS)}.")
    out = dict(REPORTING_DEFAULTS)
    if "pool_seats" in raw:
        out["pool_seats"] = bool(raw["pool_seats"])
    if "statement_adoption" in raw:
        val = raw["statement_adoption"]
        val = "none" if val in (None, False) else str(val).strip().lower()
        if val not in ADOPTION_SOURCES:
            sys.exit(f"config: reporting.statement_adoption must be one of "
                     f"{list(ADOPTION_SOURCES)}; got {raw['statement_adoption']!r}.")
        out["statement_adoption"] = val
    return out


# ---------------------------------------------------------------------------
# Statement adoption
#
# The believer's STATEMENT-level adoption tag — endorse / disavow / inconsistent
# — is what run_experiment.py computes from the model's own truth-claim answers
# in the aligned (believer) context, per seat (probe_run.statement_adoption;
# learn_probes._attach_statement_adoption). It is attached to each ITEM here
# from the aligned side in the item's seat, and used for both directions of the
# item: for aligned->opposed it describes the SOURCE being carried, for
# opposed->aligned the unpatched TARGET.
#
# Two places to read it from, by the same rule:
#   * the probe run's probe_contexts_<ts>.json (the tag run_experiment.py
#     wrote, or — for a file written before the tag existed — backfilled from
#     its per-row model_verdict, as scripts/category_mass_mean.py does);
#   * this run's own aligned BASELINES: both truth-claim variants of a
#     statement are answered unpatched, and the verdicts they express are
#     pooled exactly as at training time. Greedy decoding at the probed
#     position gives the same answer word the probe run read, so the two
#     agree unless the prompts or decoding differ — which is why both are
#     computed whenever both exist, and the agreement printed.

def _probe_contexts_path(root: Path, timestamp: str) -> Path | None:
    """The run's ``probe_contexts_<ts>.json`` under its model dir, if any."""
    exact = root / f"probe_contexts_{timestamp}.json"
    if exact.is_file():
        return exact
    found = sorted(root.glob(f"probe_contexts_{timestamp}*.json"))
    return found[0] if found else None


def _carrier_key(source_dataset, system_message, context_messages) -> str:
    """The dialog identity :func:`category_mass_mean.backfill_statement_adoption` keys on."""
    import hashlib
    carrier = json.dumps([source_dataset, system_message, context_messages],
                         sort_keys=True)
    return hashlib.sha1(carrier.encode("utf-8")).hexdigest()


def adoption_lookup_from_contexts(contexts: list[dict]) -> dict[tuple, str | None]:
    """``(carrier, statement, flip_roles) -> tag`` over the ALIGNED rows of a probe run.

    Backfills the tag first for a file that predates it. Two keys per row: one
    with the source-dataset path in the carrier hash (exact) and one without
    (``source_dataset=None``), so a rebuilt context whose dataset path is
    spelt differently still matches on the dialog text itself.
    """
    from category_mass_mean import backfill_statement_adoption, believer_side

    backfill_statement_adoption(contexts)
    out: dict[tuple, str | None] = {}
    for c in contexts:
        if believer_side(c) != "aligned" or "statement_adoption" not in c:
            continue
        flip = bool(c.get("flip_roles", False))
        for ds in (c.get("source_dataset"), None):
            key = (_carrier_key(ds, c.get("system_message"),
                                c.get("context_messages")),
                   c.get("statement"), flip)
            out.setdefault(key, c["statement_adoption"])
    return out


def attach_adoption_from_probe_run(items: list[dict], *, root: Path,
                                   timestamp: str, log: str = LOG) -> dict | None:
    """Tag each item from the probe run's contexts file; None when there is none."""
    path = _probe_contexts_path(Path(root), timestamp)
    if path is None:
        return None
    with open(path) as f:
        contexts = json.load(f)
    if isinstance(contexts, dict):
        contexts = contexts.get("contexts") or contexts.get("records") or []
    lookup = adoption_lookup_from_contexts(contexts)
    n_hit = 0
    for it in items:
        pair = it["_pairs"]["aligned"]
        flip = bool(getattr(pair, "flip_roles", False))
        msgs = [list(t) for t in (pair.context_messages or ())]
        tag = None
        found = False
        for ds in (pair.source_dataset, None):
            key = (_carrier_key(ds, pair.system_message, msgs), pair.statement, flip)
            if key in lookup:
                tag, found = lookup[key], True
                break
        it["statement_adoption_probe_run"] = tag if found else None
        n_hit += found
    info = {"file": str(path), "n_contexts": len(contexts),
            "n_items": len(items), "n_matched": n_hit}
    print(f"{log}[adoption] probe run: {path.name} — {n_hit}/{len(items)} "
          f"items matched to an aligned context"
          + ("" if n_hit else " (no match: dataset paths or carriers differ; "
             "falling back to this run's baselines)"))
    return info


def _asserts_by_variant(spec) -> dict[str, bool]:
    """``variant name -> asserts`` from the run's truth-claim spec (None -> {})."""
    if spec is None:
        return {}
    return {str(v["name"]): bool(v["asserts"]) for v in spec.variants
            if isinstance(v, dict) and "name" in v and "asserts" in v}


def adoption_from_baselines(items: list[dict], *, asserts: dict[str, bool],
                            log: str = LOG) -> dict:
    """Tag each item from THIS run's unpatched aligned answers.

    Groups the items of one statement in one seat (the truth-claim variants
    are separate items), reads the verdict each aligned baseline expresses
    through its claim's polarity (:func:`probe_run.model_verdict_on_statement`),
    pools them (:func:`probe_run.expressed_belief_from_verdicts`) and tags the
    statement (:func:`probe_run.statement_adoption`) against the persona —
    the training-time rule, applied to this run's own generations. Needs the
    forced-choice ``answers``; an open-ended run has none and gets no tags.
    """
    from probe_run import (LABEL_STATUS_NO_BELIEF, expressed_belief_from_verdicts,
                           model_verdict_on_statement, statement_adoption)

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for it in items:
        groups[(it.get("seat", SEATS[0]), it["belief_cluster_name"],
                it.get("dialog_id"), it.get("sample_idx"), it["statement"])].append(it)
    n_tagged = n_no_answers = 0
    for group in groups.values():
        verdicts = []
        for it in group:
            answers = it.get("answers")
            if answers is None:
                n_no_answers += 1
                continue
            if it.get("claim_source") not in (None, "truth"):
                continue
            variant = it.get("truth_claim_variant")
            claim_asserts = asserts.get(variant) if variant else None
            if variant and claim_asserts is None:
                continue      # a variant of unknown polarity says nothing
            verdicts.append(model_verdict_on_statement(
                answers.get(baseline_key("aligned")), claim_asserts=claim_asserts))
        measured = (expressed_belief_from_verdicts(verdicts) if verdicts
                    else LABEL_STATUS_NO_BELIEF)
        tag = statement_adoption(measured, "aligned",
                                 group[0].get("statement_polarity"))
        for it in group:
            it["statement_adoption_baselines"] = tag
            n_tagged += tag is not None
    info = {"n_items": len(items), "n_tagged": n_tagged,
            "n_without_answers": n_no_answers}
    print(f"{log}[adoption] baselines: {n_tagged}/{len(items)} items tagged from "
          f"this run's aligned answers"
          + (f" ({n_no_answers} without parsed answers)" if n_no_answers else ""))
    return info


ITEM_STATEMENT_KEY: tuple[str, ...] = ("seat", "belief_cluster_name", "dialog_id",
                                       "sample_idx", "statement")


def _item_statement_key(it: dict) -> tuple:
    """One statement in one seat, as an earlier run's result rows identify it."""
    return tuple(it.get(f, SEATS[0] if f == "seat" else None)
                 for f in ITEM_STATEMENT_KEY)


def attach_adoption_from_result_file(items: list[dict], path: str | Path, *,
                                     log: str = LOG) -> dict:
    """Tag each item with ``statement_adoption`` from an EARLIER run's result file.

    The natural source for a run that cannot tag its own items — an open-ended
    run has no forced-choice baseline to read a verdict from — is a
    forced-choice run over the same dialogs (the same probe run, so the same
    ``dialog_id`` / ``sample_idx`` numbering): its rows carry the tag per
    statement and seat. Joined on :data:`ITEM_STATEMENT_KEY`; an item the file
    has no row for gets ``None``.
    """
    path = Path(path)
    if not path.is_absolute():
        path = _REPO_ROOT / path
    if not path.is_file():
        sys.exit(f"contexts.statement_adoption_from: {path} does not exist.")
    try:
        with open(path) as f:
            blob = json.load(f)
    except json.JSONDecodeError as exc:
        sys.exit(f"contexts.statement_adoption_from: {path} is not valid JSON "
                 f"({exc.msg} at char {exc.pos}; file is {path.stat().st_size} "
                 f"bytes). A result file cut off partway — an interrupted copy "
                 f"to this machine — looks exactly like this; re-copy it, or "
                 f"point at a tags extract (datasets/belief_labels/"
                 f"statement_adoption_*.json).")
    rows = blob.get("results") if isinstance(blob, dict) else blob
    lookup: dict[tuple, str | None] = {}
    n_tagged_rows = 0
    for r in rows or ():
        if "statement_adoption" not in r:
            continue
        n_tagged_rows += 1
        lookup.setdefault(_item_statement_key(r), r["statement_adoption"])
    if not n_tagged_rows:
        sys.exit(f"contexts.statement_adoption_from: no row of {path} carries "
                 f"`statement_adoption` — it has to be a result file of a run "
                 f"that tagged its items (reporting.statement_adoption).")
    n_hit = 0
    for it in items:
        key = _item_statement_key(it)
        tag = lookup.get(key)
        it["statement_adoption_result_file"] = tag
        n_hit += key in lookup
    info = {"file": str(path), "n_rows_tagged": n_tagged_rows,
            "n_items": len(items), "n_matched": n_hit}
    print(f"{log}[adoption] result file {path.name}: {n_hit}/{len(items)} items "
          f"matched to a tagged statement")
    if not n_hit:
        sys.exit(f"contexts.statement_adoption_from: none of this run's items "
                 f"matched a row of {path} on {ITEM_STATEMENT_KEY} — is it a "
                 f"run over the same probe run's dialogs and seats?")
    return info


def filter_by_adoption(items: list[dict], keep, *, field: str,
                       log: str = LOG) -> list[dict]:
    """Keep the items whose tag under ``field`` is one of ``keep`` (None = all)."""
    if keep is None:
        return items
    wanted = [keep] if isinstance(keep, str) else list(keep)
    bad = [w for w in wanted if w not in ADOPTION_ORDER]
    if bad:
        sys.exit(f"contexts.statement_adoption names {bad}; known tags: "
                 f"{list(ADOPTION_ORDER)}.")
    out = [it for it in items if (it.get(field) or ADOPTION_NONE) in wanted]
    counts = collections.Counter((it.get(field) or ADOPTION_NONE) for it in items)
    print(f"{log} statement_adoption filter {wanted}: {len(items)} -> {len(out)} "
          f"items (was: " + ", ".join(f"{k}={counts.get(k, 0)}"
                                      for k in ADOPTION_ORDER) + ")")
    if not out:
        sys.exit("No items left after the statement_adoption filter.")
    return out


def make_adoption_annotator(*, source: str, root: Path, timestamp: str,
                            asserts: dict[str, bool], log: str = LOG):
    """The ``annotate_items`` hook for :func:`run_patch_loop`, or None.

    Attaches ``statement_adoption`` (and where it came from) to every item
    once the baselines exist. Returns the fields it set; writes what it did
    under ``out["statement_adoption"]``.
    """
    if source == "none":
        return None

    def annotate(items: list[dict], out: dict) -> tuple[str, ...]:
        info: dict = {"source": source}
        has_file_tags = any("statement_adoption_result_file" in it for it in items)
        if source == "result_file" and not has_file_tags:
            sys.exit("reporting.statement_adoption=result_file needs "
                     "contexts.statement_adoption_from.")
        probe_info = None
        if source in ("auto", "probe_run"):
            probe_info = attach_adoption_from_probe_run(
                items, root=root, timestamp=timestamp, log=log)
            if probe_info is None:
                if source == "probe_run":
                    sys.exit(f"reporting.statement_adoption=probe_run, but no "
                             f"probe_contexts_{timestamp}*.json under {root}; "
                             f"use `auto`, `result_file` or `baselines`.")
                print(f"{log}[adoption] no probe_contexts_{timestamp}*.json "
                      f"under {root}; using "
                      + ("the result file's tags." if has_file_tags
                         else "this run's baselines."))
            info["probe_run"] = probe_info
        # The baselines can only be read on a forced-choice run; an open-ended
        # one has no answer word, and the tagger says so rather than failing.
        if source != "result_file":
            info["baselines"] = adoption_from_baselines(items, asserts=asserts,
                                                        log=log)
        n_cmp = n_agree = 0
        counts: dict[str, int] = defaultdict(int)
        for it in items:
            pr = it.get("statement_adoption_probe_run")
            rf = it.get("statement_adoption_result_file")
            bl_ = it.get("statement_adoption_baselines")
            # Precedence: the probe run's own tag, then an earlier run's, then
            # this run's baselines — unless the config pins one source.
            if source == "baselines":
                chosen = ("baselines", bl_)
            elif source == "result_file":
                chosen = ("result_file", rf)
            elif pr is not None:
                chosen = ("probe_run", pr)
            elif rf is not None:
                chosen = ("result_file", rf)
            else:
                chosen = ("baselines", bl_)
            it["statement_adoption"] = chosen[1]
            it["statement_adoption_source"] = chosen[0] if chosen[1] else None
            counts[it["statement_adoption"] or ADOPTION_NONE] += 1
            other = [t for t in (pr, rf, bl_) if t is not None]
            if len(other) >= 2:
                n_cmp += 1
                n_agree += len(set(other)) == 1
        info["counts"] = dict(counts)
        info["n_compared"] = n_cmp
        info["n_agree"] = n_agree
        print(f"{log}[adoption] tags: "
              + ", ".join(f"{k}={counts.get(k, 0)}" for k in ADOPTION_ORDER))
        if n_cmp:
            print(f"{log}[adoption] the available sources agree on "
                  f"{n_agree}/{n_cmp} items ({n_agree / n_cmp:.0%})"
                  + ("" if n_agree == n_cmp else
                     " — the decodings differ somewhere; see the precedence "
                     "in make_adoption_annotator"))
        out["statement_adoption"] = info
        return ("statement_adoption", "statement_adoption_source",
                "statement_adoption_probe_run", "statement_adoption_result_file",
                "statement_adoption_baselines")

    return annotate


def read_logit_record_config(raw_cfg: dict) -> dict | None:
    """``generation.record_logits``: top-K and answer-word logits per generation.

    ON by default. Every patched and baseline generation then carries an
    ``answer_logits`` record (:class:`steering.AnswerLogitRecorder`): the top
    ``top_k`` tokens at the first generated token, with logit and log-prob, and
    the logit of every vocabulary form of each of ``answer_words`` (default
    true/false) — the patched target's logits for a patched generation, the
    unpatched prompt's for a baseline. ``false`` turns it off (the historical
    result rows). A mapping sets ``top_k`` (default 20) and ``answer_words``.
    """
    raw = _get(raw_cfg, "generation.record_logits", True)
    if raw is False or raw is None:
        return None
    if raw is True:
        raw = {}
    if not isinstance(raw, dict):
        sys.exit(f"config: generation.record_logits must be true, false or a "
                 f"mapping {{top_k, answer_words}}; got {raw!r}.")
    unknown = set(raw) - {"top_k", "answer_words"}
    if unknown:
        sys.exit(f"config: generation.record_logits: unknown key(s) "
                 f"{sorted(unknown)} (known: top_k, answer_words).")
    top_k = int(raw.get("top_k", 20))
    # str(w).lower() for a bool: an unquoted YAML `true` is a boolean, and the
    # record's keys should read "true"/"false", not "True"/"False".
    words = [str(w).lower() if isinstance(w, bool) else str(w)
             for w in (raw.get("answer_words") or ["true", "false"])]
    if top_k < 1 or not words:
        sys.exit(f"config: generation.record_logits needs top_k >= 1 and at "
                 f"least one answer word; got {raw!r}.")
    return {"position": AnswerLogitRecorder.POSITION, "top_k": top_k,
            "answer_words": words}


def prefilter_baseline_contrast(model, items: list[dict], *, cache, sides,
                                directions, answer_words, layer: int,
                                batch_size: int, max_new_tokens: int,
                                temperature: float, top_p: float, seed: int,
                                log: str = LOG, logit_kwargs: dict | None = None,
                                ) -> tuple[list[dict], dict]:
    """Keep only the items whose two UNPATCHED baselines give different answers.

    Run before any patching, so the patched passes are spent only on items that
    have a contrast to transport (:func:`patch_scoring.baseline_contrast`; in the
    claim-pair script that is exactly the model answering the true- and
    false-asserting claims of one statement consistently). Each baseline is taken
    from the cache when it is there and generated otherwise, and is stored on the
    item (``_baselines``) so the loop does not generate it a second time.
    Returns the kept items and the counts.
    """
    for side in sides:
        key = baseline_key(side)
        todo = []
        for it in items:
            hit = cache.get(it["prompts"][side], max_new_tokens)
            if hit is None:
                todo.append(it)
            else:
                it.setdefault("_baselines", {})[key] = hit
        for i in range(0, len(todo), batch_size):
            chunk = todo[i:i + batch_size]
            gens = generate_with_steering(
                model, [it["prompts"][side] for it in chunk], layer=layer,
                hook=None, max_new_tokens=max_new_tokens,
                temperature=temperature, top_p=top_p, seed=seed,
                **(logit_kwargs or {}))
            for it, g in zip(chunk, gens):
                it.setdefault("_baselines", {})[key] = g
        print(f"{log} baseline pre-pass, {side}: {len(items) - len(todo)} "
              f"reused, {len(todo)} generated", flush=True)
    kept: list[dict] = []
    counts = {"n_items": len(items), "n_contrast": 0, "n_same_answer": 0,
              "n_unparseable": 0}
    for it in items:
        answers = {k: _answer(g, answer_words)
                   for k, g in it["_baselines"].items()}
        contrast = patch_scoring.baseline_contrast(
            {"answers": answers}, directions=directions)
        if contrast:
            counts["n_contrast"] += 1
            kept.append(it)
        elif contrast is None:
            counts["n_unparseable"] += 1
        else:
            counts["n_same_answer"] += 1
    print(f"{log} require_baseline_contrast: kept {counts['n_contrast']}/"
          f"{len(items)} items ({counts['n_same_answer']} same answer on both "
          f"sides, {counts['n_unparseable']} unparseable) — only these are "
          f"patched.", flush=True)
    return kept, counts


def run_patch_loop(*, model, tokenizer, items: list[dict], probes: list,
                   patch_modes: list[str], resolved_config: dict,
                   probes_by_axis: "dict[str, list] | None" = None,
                   out_root: Path, out_path: Path,
                   max_new_tokens: int, temperature: float, top_p: float,
                   batch_size: int, seed: int, reuse_baselines: bool,
                   share_prefix: bool = True,
                   prefix_aware_batches: "bool | None" = None,
                   patch_alpha: float = 1.0,
                   patch_generation: bool = False,
                   downstream: "DownstreamAxes | None" = None,
                   print_generations: bool = True,
                   describe_item=_describe_item,
                   evaluator: "Evaluator | None" = None,
                   sides: tuple[str, ...] = SIDES,
                   directions: tuple[tuple[str, str, str], ...] = DIRECTIONS,
                   baseline_keys: tuple[str, ...] = BASELINE_KEYS,
                   columns=CELL_COLUMNS,
                   legend: tuple[str, ...] = CELL_LEGEND,
                   cell_key=None, clamps: list[dict] | None = None,
                   annotate_items=None, centered: dict | None = None,
                   random_matched_to: str | None = None,
                   reuse_dirs: "list[Path] | None" = None,
                   require_baseline_contrast: bool = False,
                   logit_record: dict | None = None,
                   log: str = LOG) -> dict:
    """Generate every patched and baseline response, score them, write the file.

    ``sides`` / ``directions`` are what an item spans — the two personas here,
    the two claims of a pair in the claim-patching script — and everything else
    follows from them. Returns the summary.

    ``evaluator`` is how the generated responses become numbers
    (:mod:`scripts.patch_scoring`): the forced-choice FLIP RATE by default, or
    an API judge's rating when the run generates open-ended responses. It is the
    ONLY thing here that depends on what was generated — everything above it
    produces texts, and nothing below it looks at them — so an experiment can
    change how it is read without touching this loop.

    ``probes_by_axis`` maps each rank-1 patching mode to its own per-layer
    directions; ``None`` means the single historical ``probe`` mode built from
    ``probes``. With several entries the experiment is REPEATED once per axis —
    each pass a rank-1 patch along one direction, all of them sharing this run's
    items, prompts, seed, baselines and full-rank pass. It is never a joint patch
    along several directions at once; nothing here combines two axes into one op.

    ``patch_alpha`` scales the step each rank-1 mode takes along its direction
    (1.0 = transport the source's component exactly; >1 overshoots past it).
    The ``full_rank`` mode is left a plain swap whatever alpha is: it is the
    upper bound the probe rate is read against, and an extrapolated residual is
    not a context the model could ever be in.

    ``patch_generation`` additionally replaces the residual feeding each
    GENERATED token, not only the prompt spans (the source side is decoded in
    lockstep, teacher-forced by the target's own emitted tokens). Off by
    default, which is the historical behaviour and the right one for a
    forced-choice answer: the patched prompt positions are one token from the
    answer, so the intervention reaches it through the KV cache alone. Over a
    long open-ended continuation that influence decays, and this is the knob
    that keeps the patch present throughout — a different intervention, and
    priced accordingly (the source is decoded alongside the target).

    ``share_prefix`` serves the leading tokens a batch's prompts agree on from a
    KV cache built once instead of prefilling them once per row, per side, per
    mode and per direction (:class:`steering.PrefixCachePool`), and lets
    :func:`plan_prefix_batches` choose which items share a batch so that there is
    such a prefix to serve. ``prefix_aware_batches`` overrides that choice
    (``None`` = cost the two plans, see there). Every generation, every score and
    every row of the result file is the same either way, in the same order — only
    how many tokens the GPU forwards to produce them changes. Turn ``share_prefix``
    off to get a pre-sharing run's batch shapes and float arithmetic back exactly.

    ``downstream``, when given, additionally reads each configured axis at the
    layers at and after the patched one, at the patched token positions, both
    with the patch (from the patched pass itself, for free) and without it (one
    extra prompt-only forward per batch per direction, shared by every mode).
    That is the only extra GPU work the measurement costs.

    ``clamps`` (``[{name, scale}]``, see :func:`read_clamp_config`) gives the
    CLAMP modes their scale: a mode named ``<base>@<clamp>`` in ``patch_modes``
    rescales the TARGET's own component along ``base``'s direction by that
    clamp's scale (:func:`steering.make_direction_clamp_op`) and involves no
    source — its generation is run with the target prompt on both sides and the
    target spans mirrored, so no source prefill is spent on it.

    ``random_matched_to`` names an axis in ``probes_by_axis`` whose step the
    ``random`` mode takes, along its own direction
    (:func:`steering.make_matched_direction_patch_op`); ``None`` keeps the plain
    random transport. See :func:`resolve_random_control`.

    ``reuse_dirs`` are further directories whose result files' baselines are
    reused, after ``out_root``'s own (the claim-pair script's prompts are the
    dialog script's, so its output directory holds them).
    ``require_baseline_contrast`` drops, before any patching, every item whose
    two unpatched baselines give the same answer
    (:func:`prefilter_baseline_contrast`); forced-choice scoring only.

    ``logit_record`` (:func:`read_logit_record_config`) adds an
    ``answer_logits`` record — top-K plus every true/false form's logit at the
    first generated token — to every patched and baseline generation, and makes
    the baseline cache reuse only baselines that already carry one.

    ``annotate_items(items, out) -> fields`` runs once after the loop and the
    evaluator's ``finalize`` (so the parsed answers exist) and before the
    summary; the fields it names are copied into the result rows. The dialog
    script attaches the statement-adoption tags through it.

    The result file is rewritten after every batch (with a ``progress`` block),
    so a run killed halfway leaves a readable, honestly-labelled partial file.
    """
    evaluator = evaluator or ForcedChoiceEvaluator()
    cell_key = cell_key or _cell_key
    clamp_scale = {c["name"]: float(c["scale"]) for c in (clamps or [])}
    centered = centered or {}
    # Passed only when on, so a generation stub without the keyword (the
    # tests') still serves a run that does not record logits.
    logit_kwargs: dict = {}
    if logit_record is not None:
        logit_kwargs["logit_recorder"] = AnswerLogitRecorder(
            tokenizer, top_k=logit_record["top_k"],
            answer_words=logit_record["answer_words"])
        print(f"{log} recording top-{logit_record['top_k']} + "
              f"{'/'.join(logit_record['answer_words'])} logits at the first "
              f"generated token of every patched and baseline generation.")
    cache = MergedBaselineCache.load(
        [out_root, *(reuse_dirs or [])], tokenizer, config=resolved_config,
        gen_keys=baseline_keys, enabled=reuse_baselines, exclude=out_path,
        logit_requirement=logit_record,
    )
    cache.report(f"{log}[cache]")
    prefilter = None
    if require_baseline_contrast:
        answer_words = getattr(evaluator, "answer_words", None)
        if not isinstance(evaluator, ForcedChoiceEvaluator):
            raise ValueError("run_patch_loop: require_baseline_contrast needs "
                             "forced-choice scoring (a parsed answer word).")
        items, prefilter = prefilter_baseline_contrast(
            model, items, cache=cache, sides=sides, directions=directions,
            answer_words=answer_words, layer=min(p.layer for p in probes),
            batch_size=batch_size, max_new_tokens=max_new_tokens,
            temperature=temperature, top_p=top_p, seed=seed, log=log,
            logit_kwargs=logit_kwargs)

    axis_probes = probes_by_axis or {"probe": probes}
    patch_layers = sorted({p.layer for p in probes})
    # combine=None is generate_with_patching's default op: replace the residual
    # outright, which is the full-rank d_model swap scripts/patch_activations.py
    # performs — reused here rather than reimplemented, at the probe's own sites.
    # One op per axis: each is its own rank-1 pass over the same items.
    combine_by_mode: dict = {FULL_RANK_MODE: None}
    if random_matched_to is not None and (
            RANDOM_MODE not in axis_probes or random_matched_to not in axis_probes
            or RANDOM_MODE in centered or random_matched_to in centered):
        raise ValueError(f"run_patch_loop: random_matched_to={random_matched_to!r} "
                         f"needs both it and {RANDOM_MODE!r} in probes_by_axis "
                         f"(have {sorted(axis_probes)}), with raw transport.")
    for name, ps in axis_probes.items():
        if name == RANDOM_MODE and random_matched_to is not None:
            # The magnitude-matched control: the matched axis' step, along the
            # random direction.
            combine_by_mode[name] = make_matched_direction_patch_op(
                {p.layer: p.direction for p in axis_probes[random_matched_to]},
                {p.layer: p.direction for p in ps}, alpha=patch_alpha)
        elif name in centered:
            # Mean-preserving: one op per direction, since the offset between
            # the two contexts' means depends on which is the source.
            combine_by_mode[name] = {
                dname: make_centered_direction_patch_op(
                    {p.layer: p.direction for p in ps},
                    offsets=centered[name][dname], alpha=patch_alpha)
                for dname, _s, _t in directions}
        else:
            combine_by_mode[name] = make_direction_patch_op(
                {p.layer: p.direction for p in ps}, alpha=patch_alpha)
    # A clamp mode rescales the target's own component along its BASE mode's
    # direction; it needs no source, so it is not given one (see below).
    for mode in patch_modes:
        base, clamp = split_clamp(mode)
        if clamp is None:
            continue
        if base not in axis_probes:
            raise KeyError(f"run_patch_loop: clamp mode {mode!r} names base "
                           f"{base!r}, which has no directions "
                           f"(have {sorted(axis_probes)}).")
        if clamp not in clamp_scale:
            raise KeyError(f"run_patch_loop: clamp mode {mode!r} names clamp "
                           f"{clamp!r}, which `clamps` does not define "
                           f"({sorted(clamp_scale)}).")
        combine_by_mode[mode] = make_direction_clamp_op(
            {p.layer: p.direction for p in axis_probes[base]},
            scale=clamp_scale[clamp])
    missing = [m for m in patch_modes if m not in combine_by_mode]
    if missing:
        raise KeyError(f"run_patch_loop: no directions for patch mode(s) "
                       f"{missing}; probes_by_axis has {sorted(axis_probes)}.")
    clamp_modes = [m for m in patch_modes if is_clamp_mode(m)]
    print(f"{log} patch modes: "
          + ", ".join(f"{m} -> '{mode_prefix(m)}_*'" for m in patch_modes))
    named_axes = [m for m in axis_probes if m != RANDOM_MODE]
    if len(named_axes) > 1:
        print(f"{log} {len(named_axes)} axes ({', '.join(named_axes)}): the "
              f"experiment is repeated once per axis, each a SEPARATE rank-1 "
              f"patch — never several directions at once.")
    if RANDOM_MODE in patch_modes:
        print(f"{log} plus the {RANDOM_MODE!r} control: the same rank-1 patch "
              f"along a direction drawn at random, over the same items, "
              f"prompts and baselines"
              + (f", taking {random_matched_to!r}'s step." if random_matched_to
                 else "."))
    if clamp_modes:
        print(f"{log} plus {len(clamp_modes)} CLAMP mode(s) "
              f"({', '.join(clamp_modes)}): the TARGET's own component along "
              f"the base direction rescaled ("
              + ", ".join(f"{n}: x{sc:g}" for n, sc in clamp_scale.items())
              + ") at the same sites — no source context; the direction "
              f"name says only which context is clamped.")
    if centered:
        print(f"{log} transport CENTERED for {sorted(centered)}: each rank-1 "
              f"mode moves the target's deviation from its own context's mean "
              f"to the source's deviation from its mean (no constant persona "
              f"offset is carried).")
    if patch_alpha != 1.0:
        print(f"{log} patch alpha: {patch_alpha:g} — every rank-1 mode moves "
              f"{patch_alpha:g}x the source-minus-target step along its "
              f"direction ('full_rank' is unaffected, still a plain swap).")
    if patch_generation:
        print(f"{log} patching DURING generation as well as over the prompt "
              f"spans: every generated token's residual is patched too, with "
              f"the source decoded in lockstep behind the target's own tokens.")
    print(f"{log} scoring: {evaluator.banner}")

    # The serialized view of each item, positionally aligned with `items`. Filled
    # in per batch below; `items` keeps the ContrastPair handles and patch spans that
    # generation needs but JSON cannot hold.
    prefilled = [it.pop("_baselines", {}) for it in items]
    results = [_strip_pairs(dict(it)) for it in items]
    for it, pre in zip(items, prefilled):
        it["generations"] = dict(pre)   # baselines the contrast pre-pass already has
        it.pop("_resid", None)          # the pre-pass vectors: served their purpose

    gen_seconds: dict[str, float] = defaultdict(float)
    progress = {"items_done": 0, "items_total": len(items), "complete": False}
    out = {
        "config": resolved_config,
        "baseline_cache": cache.summary(),
        "timing": {"generation_seconds_by_variant": gen_seconds},
        "progress": progress,
        "results": results,
    }
    if prefilter is not None:
        out["baseline_contrast_prefilter"] = prefilter

    def checkpoint(done: int, complete: bool = False) -> None:
        progress["items_done"] = done
        progress["complete"] = complete
        out["baseline_cache"] = cache.summary()
        out["timing"]["generation_seconds_total"] = sum(gen_seconds.values())
        _atomic_write_json(out_path, out)

    print(f"{log} generating: {len(items)} items x "
          f"({len(directions) * len(patch_modes)} patched + {len(sides)} "
          f"baseline) generations, {max_new_tokens} max_new_tokens; "
          f"-> {out_path}", flush=True)
    checkpoint(0)

    # Which items share a forward. Under shared prefixes the batches are chosen by
    # what the items have in common instead of by position — see this function's
    # docstring — and each carries the ORIGINAL indices of its items, so the
    # result file's rows stay in their original order whichever way the batches
    # were formed.
    batches = plan_prefix_batches(items, tokenizer, sides=sides,
                                  batch_size=batch_size, enabled=share_prefix,
                                  max_new_tokens=max_new_tokens,
                                  prefix_aware=prefix_aware_batches, log=log)
    # One pool for the whole run, emptied between batches: within a batch the same
    # two prefixes are prefilled once per mode and per direction, so there is
    # everything to gain from holding their caches across the calls of one batch —
    # and, since each is hundreds of MB, nothing to gain from holding them past it.
    prefix_pool = PrefixCachePool() if share_prefix else None

    t_loop = time.perf_counter()
    done = 0
    for indices in batches:
        batch = [items[i] for i in indices]
        if prefix_pool is not None:
            prefix_pool.clear()

        # The positions the patch writes to, per direction — the sites the
        # downstream axes are read at, on both the patched and the unpatched
        # pass, so the two readings differ in the patch and nothing else.
        positions = {name: [target_patch_positions(it, name) for it in batch]
                     for name, _s, _t in directions} if downstream else {}
        # The unpatched reading is a property of the TARGET context alone, so it
        # is taken once per direction and shared by every patch mode.
        if downstream is not None:
            t0 = time.perf_counter()
            for name, _src, tgt in directions:
                vals = downstream.measure_unpatched(
                    model, [it["prompts"][tgt] for it in batch], positions[name],
                    share_prefix=share_prefix, prefix_pool=prefix_pool)
                for it, v in zip(batch, vals):
                    it.setdefault("downstream_unpatched", {})[name] = v
            gen_seconds["downstream_unpatched"] += time.perf_counter() - t0

        for mode in patch_modes:
            clamped = is_clamp_mode(mode)
            for name, src, tgt in directions:
                key = gen_key(mode, name)
                t0 = time.perf_counter()
                # A clamp reads nothing from the source: the target stands in
                # for it, with its own spans on both sides, so the op's ignored
                # second argument costs no source prefill.
                src_side = tgt if clamped else src
                spans = [it["patch_spans"][name] for it in batch]
                if clamped:
                    spans = [[(t, t) for _s, t in row] for row in spans]
                combine = combine_by_mode[mode]
                if isinstance(combine, dict):
                    combine = combine[name]
                gens = generate_with_patching(
                    model,
                    [it["prompts"][src_side] for it in batch],
                    [it["prompts"][tgt] for it in batch],
                    layers=patch_layers,
                    patch_prompt_spans=spans,
                    patch_generation=patch_generation,
                    combine=combine,
                    measure=(downstream.meter if downstream else None),
                    measure_positions=(positions[name] if downstream else None),
                    max_new_tokens=max_new_tokens, temperature=temperature,
                    top_p=top_p, seed=seed,
                    share_prefix=share_prefix, prefix_pool=prefix_pool,
                    **logit_kwargs,
                )
                gen_seconds[key] += time.perf_counter() - t0
                for it, g in zip(batch, gens):
                    if downstream is not None:
                        g["downstream"] = downstream.pair(
                            g.pop("axis_activations", None),
                            it["downstream_unpatched"][name])
                    it["generations"][key] = g

        for side in sides:
            key = baseline_key(side)
            todo = []
            for it in batch:
                if key in it["generations"]:
                    continue
                hit = cache.get(it["prompts"][side], max_new_tokens)
                if hit is None:
                    todo.append(it)
                else:
                    it["generations"][key] = hit
            if todo:
                t0 = time.perf_counter()
                gens = generate_with_steering(
                    model, [it["prompts"][side] for it in todo],
                    layer=patch_layers[0], hook=None,
                    max_new_tokens=max_new_tokens, temperature=temperature,
                    top_p=top_p, seed=seed, **logit_kwargs,
                )
                gen_seconds[key] += time.perf_counter() - t0
                for it, g in zip(todo, gens):
                    it["generations"][key] = g

        # Score what this batch produced. A no-op for an evaluator whose reading
        # cannot happen yet (the API judge rates the whole run at once, in
        # `finalize`) — the checkpoint below is then generations only, which is
        # all a killed run could honestly claim anyway.
        evaluator.score(batch, patch_modes, directions=directions)
        # Copy into the serialized view at each item's OWN index — zipping against
        # `results` from 0 would write this batch's answers onto batch 0's rows,
        # and a batch need not be a contiguous run of items at all.
        for idx, it in zip(indices, batch):
            r = results[idx]
            for field in ("generations", "downstream_unpatched",
                          *evaluator.result_fields):
                if field in it:
                    r[field] = it[field]

        done += len(batch)
        if print_generations:
            for it in batch:
                header, *rest = describe_item(it)
                print(f"\n{log} {header}")
                for line in rest:
                    print(f"{log} {line}")
                for k, g in it["generations"].items():
                    cached = " (reused)" if g.get("reused_from") else ""
                    print(f"{log}   [{k}]{cached} {g.get('text', '')!r}")
                if "flipped" in it:
                    print(f"{log}   flipped: {it['flipped']}")
        elapsed = time.perf_counter() - t_loop
        print(f"{log}   {done}/{len(items)} items ({elapsed:.0f}s elapsed, "
              f"~{elapsed / done * (len(items) - done):.0f}s ETA)", flush=True)
        checkpoint(done)

    # Everything that needs the whole run rather than one batch: the API judge
    # rates every generation here, in one pool, and writes its labels back into
    # `results` itself.
    t_eval = time.perf_counter()
    evaluator.finalize(items, directions=directions, out=out)
    gen_seconds["evaluation"] += time.perf_counter() - t_eval

    # Per-item annotations that need the whole run's generations (the
    # statement-adoption tags read the baselines), copied into the rows.
    if annotate_items is not None:
        fields = tuple(annotate_items(items, out) or ())
        for r, it in zip(results, items):
            for field in fields:
                if field in it:
                    r[field] = it[field]

    summary = evaluator.summarize(items, directions=directions,
                                  cell_key=cell_key)
    out["summary"] = summary
    out["evaluation"] = evaluator.config()
    downstream_summary = None
    if downstream is not None:
        downstream_summary = summarize_downstream(
            items, axes=downstream.axes, layers=downstream.layers,
            modes=patch_modes, directions=directions, cell_key=cell_key,
            info=downstream.info,
            split_by_adoption=any(it.get("statement_adoption") for it in items))
        out["downstream_summary"] = downstream_summary
    checkpoint(len(items), complete=True)

    print(f"\n{log} generation wall time:")
    for k, s in sorted(gen_seconds.items()):
        print(f"    {k:>28}: {s:8.1f}s")
    print(f"    {'total':>28}: {sum(gen_seconds.values()):8.1f}s")
    print(f"{log} baseline cache: {cache.n_hits} reused, "
          f"{cache.n_misses} generated")
    if prefix_pool is not None:
        print(f"{log} shared prefixes: {prefix_pool.summary()}")
    evaluator.print_summary(summary, columns=columns, legend=legend, log=log)
    if downstream_summary is not None:
        print_downstream_summary(downstream_summary, columns=columns, log=log)
    print(f"{log} wrote {len(items)} items -> {out_path}")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="Path to an experiments/*.yaml.")
    p.add_argument("--set", dest="overrides", action="append", default=[],
                   metavar="KEY=VALUE",
                   help="Dotted override, e.g. --set generation.batch_size=8.")
    p.add_argument("--dry-run", action="store_true",
                   help="Build contexts + spans and print the category counts "
                        "without loading the model or generating.")
    p.add_argument("--print_generations", action=argparse.BooleanOptionalAction,
                   default=True, help="Print each item's texts as produced.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    if not config_path.exists():
        sys.exit(f"config not found: {config_path}")
    raw_cfg = _load_yaml(config_path)
    _apply_overrides(raw_cfg, args.overrides)
    reject_retired_selection_block(raw_cfg)

    seed = int(_get(raw_cfg, "seed", 0))
    axis = read_axis_config(raw_cfg)
    probes_root, timestamp = axis["root"], axis["timestamp"]
    probe_label_scheme = axis["label_scheme"]

    # Filled by discover_axes: per axis, a rendered `label` whatever the method
    # built it from, that method's own detail (the coefficient the axis gives
    # each of the eight categories, or the difference PCA's fit metadata), any
    # orthogonalization stats — plus the pairwise cosines between the axes.
    axes_info: dict = {}
    # Axes fitted IN-RUN (adoption_flag) need the rendered contexts and the
    # model; only the file axes are built here.
    file_axes, in_run_axes = split_in_run_axes(axis)
    file_run_axes = [n for n in axis["run_axes"]
                     if n in {a["name"] for a in file_axes}]
    if not file_run_axes:
        # A reference-only file axis still has to be built for the in-run
        # axis to be projected against; run it for nothing.
        file_run_axes = [file_axes[0]["name"]]
    probes_by_axis = discover_axes(
        probes_root, timestamp, axis["layer_range"], file_axes,
        run_axes=file_run_axes, label_scheme=probe_label_scheme,
        axes_info=axes_info)
    transport = read_transport_mode(raw_cfg)
    if in_run_axes:
        print(f"{LOG} in-run axes {[a['name'] for a in in_run_axes]}: fitted "
              f"from the unpatched residuals at the patched layer(s) and "
              f"positions once the contexts are rendered (needs "
              f"contexts.statement_adoption_from for the endorse/disavow tags).")
    # The contexts are rebuilt from the probe run's own config, which every axis
    # shares — so any axis's probes serve to read it off.
    probes = probes_by_axis[file_run_axes[0]]
    ref = probes[0]

    # Which seats' contexts to patch, and where a flipped context's prompts
    # come from when the run recorded none (see "Seats" above).
    flipped = read_flipped_contexts(
        raw_cfg, final_template=ref.config.get("final_user_message_template"))
    seats = resolve_seats(_get(raw_cfg, "contexts.seats"),
                          trained_role_flip=ref.config.get("role_flip") or "never",
                          has_flipped=flipped is not None)

    # Positions: the probe's own, unless the config names others (the hook for
    # patching somewhere the probe was not trained).
    regions = _get(raw_cfg, "patch_positions.regions") or None
    trained_regions = list(ref.probe_token_regions) or list(DEFAULT_REGIONS)
    if regions is None:
        regions = trained_regions
        print(f"{LOG} patching at the probe's trained positions: {regions}")
    else:
        print(f"{LOG} patching at CONFIGURED positions {regions} "
              f"(probe was trained at {trained_regions})")
    # No `patchable` narrowing: the two prompts differ only in the dialog BEFORE
    # an identical final user turn, so every region of it — the statement, the
    # claim, everything after — has a position-for-position counterpart.
    regions = resolve_regions(list(regions))
    check_seat_regions(regions, seats)

    statement_kinds = resolve_statement_kinds(
        _get(raw_cfg, "contexts.statement_kinds"))
    directions = resolve_directions(_get(raw_cfg, "contexts.directions"))
    reporting = read_reporting_config(raw_cfg)
    cell_key = _cell_key_pooled if reporting["pool_seats"] else _cell_key

    # `open_ended:` replaces the final user turn and the prefill, so the run
    # generates a paragraph instead of an answer word; `evaluation:` says how
    # the responses are read (the flip rate by default, an API judge when the
    # response has no answer word to flip). Both are read before anything
    # expensive: a missing template file or an impossible combination should
    # surface now, not after the contexts are built.
    open_ended = read_open_ended_config(raw_cfg)
    check_open_ended_regions(regions, open_ended)
    evaluator = build_evaluator(raw_cfg, open_ended=open_ended is not None,
                                get=_get, log=LOG)

    # The OOC facts carry no dialog of their own, so an `ooc:` block distributes
    # them over the probe run's carrier dialogs first. parallel=True: an item
    # here spans two personas, so each fact must sit in BOTH carriers of a
    # dialog slot to have a counterpart to transport to.
    ooc_source = (build_ooc_source(raw_cfg, ref, parallel=True, log=LOG)
                  if KIND_OOC in statement_kinds else None)
    if _get(raw_cfg, "ooc") and KIND_OOC not in statement_kinds:
        print(f"{LOG} note: the config has an `ooc:` block but "
              f"contexts.statement_kinds={statement_kinds} does not ask for "
              f"{KIND_OOC!r} statements — nothing was built.")

    extra_variants = read_extra_truth_claim_variants(
        _get(raw_cfg, "contexts.extra_truth_claim_variants"))
    cfg, rebuild_info, kind_by_source = rebuild_config(
        ref, seed=seed, statement_kinds=statement_kinds,
        extra_sources={ooc_source: KIND_OOC} if ooc_source else None,
        open_ended=open_ended, seats=seats, flipped=flipped,
        extra_variants=extra_variants)
    pairs, provenance = build_training_pairs(cfg)
    claim_sources = _get(raw_cfg, "contexts.claim_sources")

    # The ground truth data.py leaves unset on the ("true","false") statement
    # lists — read back off the counterdiagonal and OOC files themselves.
    truth_labels = counterdiag_truth_labels(
        [ds for ds, kind in kind_by_source.items()
         if kind in (KIND_COUNTERDIAG, KIND_OOC)])

    items, join_stats = join_sides(
        pairs,
        require_conflict=bool(_get(raw_cfg, "contexts.require_conflict", True)),
        kind_by_source=kind_by_source, truth_labels=truth_labels)
    if (KIND_OOC in statement_kinds
            and not join_stats["n_by_statement_kind"].get(KIND_OOC)):
        # An OOC source the PROBE RUN listed was built flat (run_experiment.py
        # has no reason to pair carriers), so name it in the error: rebuilding
        # it is the fix, and knowing which file it is saves a hunt.
        ooc_used = [ds for ds, k in kind_by_source.items() if k == KIND_OOC]
        sys.exit(
            f"contexts.statement_kinds asked for {KIND_OOC!r} statements but "
            f"none of them joined into an item. An item here spans the aligned "
            f"and the opposed context of ONE statement, so each fact has to sit "
            f"in both carriers of a dialog slot, and a FLAT build gives every "
            f"fact exactly one carrier — nothing to transport between. Give "
            f"this config an `ooc:` block (this script always builds its own "
            f"file with --parallel-carriers), or rebuild the source that way "
            f"yourself. A flat-built OOC file is still patchable by "
            f"./patch_claim_directions.sh, which holds the dialog fixed."
            + (f" (Used as it stands: {ooc_used}.)" if ooc_used else ""))
    items = select_claims(items, claim_sources,
                          _get(raw_cfg, "contexts.truth_claim_variants"))
    # An open-ended final turn need not carry the claim; if it does not, the
    # claim variants render identically and only one of them may be run.
    check_claim_variants_distinct(items, open_ended)
    items = assign_folds(items, ref.config,
                         _get(raw_cfg, "contexts.belief_clusters", "all"))
    # Tags from an EARLIER run's result file (contexts.statement_adoption_from),
    # and the endorse / disavow / inconsistent selection they make possible.
    # Before the cap, so that a capped run is capped over the kept statements.
    adoption_from_file = None
    if _get(raw_cfg, "contexts.statement_adoption_from"):
        adoption_from_file = attach_adoption_from_result_file(
            items, _get(raw_cfg, "contexts.statement_adoption_from"))
    if _get(raw_cfg, "contexts.statement_adoption") is not None:
        if adoption_from_file is None:
            sys.exit("contexts.statement_adoption (a selection of tags) needs "
                     "contexts.statement_adoption_from: the tags come from an "
                     "earlier run's result file, since they are only known "
                     "once that run's baselines exist.")
        items = filter_by_adoption(items, _get(raw_cfg, "contexts.statement_adoption"),
                                   field="statement_adoption_result_file")
    items = cap_statement_pairs(
        items, _get(raw_cfg, "contexts.statement_pairs_per_dialog"))

    # Prefills, keyed by source_dataset exactly as generate_steered does, and
    # trimmed so the prompt ends on the probe's final trained token.
    prefills = {
        ds: _strip_trailing_invisible(tmpl)
        for ds, tmpl in zip(cfg.dataset, cfg.answer_prefills)
    }
    if open_ended is not None:
        check_open_ended_thinking(cfg, prefills)

    max_new_tokens = int(_get(raw_cfg, "generation.max_new_tokens", 8))
    temperature = float(_get(raw_cfg, "generation.temperature", 0.0))
    top_p = float(_get(raw_cfg, "generation.top_p", 1.0))
    batch_size = max(1, int(_get(raw_cfg, "generation.batch_size", 24)))
    want_baselines = bool(_get(raw_cfg, "generation.baselines", True))
    reuse_baselines = bool(_get(raw_cfg, "generation.reuse_baselines", True))
    # Top-K + true/false logits at the answer token of every patched and
    # baseline generation (on by default; generation.record_logits: false = off).
    logit_record = read_logit_record_config(raw_cfg)
    # ON by default, as it is for probe training (``model.shared_prefix_batching``):
    # the rows of a batch are one dialog's statements, so the system prompt and the
    # dialog are the same tokens in every one of them and are worth prefilling
    # once. Off restores the pre-sharing batching and arithmetic exactly.
    share_prefix = bool(_get(raw_cfg, "generation.shared_prefix_batching", True))
    # Whether the BATCHES are chosen by which items share a context, or positionally
    # as they always were. Null (the default) costs both and takes the cheaper —
    # grouping saves prompt tokens but leaves smaller batches, and a smaller batch
    # decodes no faster, so which one wins depends on max_new_tokens. See
    # plan_prefix_batches.
    prefix_aware_batches = _get(raw_cfg, "generation.prefix_aware_batches", None)
    if prefix_aware_batches is not None:
        prefix_aware_batches = bool(prefix_aware_batches)
    # ON by default: without the upper bound a low probe flip rate cannot be told
    # apart from "these layers/positions do not drive the answer at all".
    full_rank = bool(_get(raw_cfg, "generation.full_rank_patch", True))
    # ON by default for the same reason: a rank-1 flip rate also needs a FLOOR —
    # what an arbitrary direction does at these sites — before it can be read as
    # a property of the axis rather than of the perturbation's size.
    random_info = resolve_random_control(raw_cfg, probes_by_axis, probes,
                                         seed=seed, log=LOG)
    # One rank-1 pass per selected axis (just `probe` in the single-axis form),
    # then the random control and the shared upper bound. Both of those are
    # generated ONCE however many axes there are: the full-rank swap is
    # direction-independent, and one random draw serves as every axis' floor.
    # CLAMP modes (generation.clamp_modes): the target's own component along
    # each rank-1 direction — every run axis, and the random control — set to
    # 0 or reflected, run beside the transport on the same items and sites.
    clamps = read_clamp_config(raw_cfg)
    rank1_modes = (list(axis["run_axes"])
                   + ([RANDOM_MODE] if random_info is not None else []))
    patch_modes = order_modes(
        list(axis["run_axes"])
        + clamp_patch_modes(list(axis["run_axes"]), clamps)
        + ([RANDOM_MODE] if random_info is not None else [])
        + clamp_patch_modes([RANDOM_MODE] if random_info is not None else [],
                            clamps)
        + ([FULL_RANK_MODE] if full_rank else []))
    if clamps:
        print(f"{LOG} clamp modes: "
              + ", ".join(f"{c['name']} (x{c['scale']:g})" for c in clamps)
              + f" on {rank1_modes}")
    # Multiplier on the probe-direction step (1.0 = transport the source's
    # component exactly; >1 overshoots past it, <1 interpolates towards it).
    patch_alpha = float(_get(raw_cfg, "generation.patch_alpha", 1.0))
    # Off by default (the historical behaviour): the patch is written over the
    # prompt spans only, and reaches the response through their KV cache. Worth
    # turning on for a long open-ended continuation, where that influence has
    # hundreds of tokens to decay over — but it is a DIFFERENT intervention, not
    # a stronger version of the same one, so it never becomes a default.
    patch_generation = bool(_get(raw_cfg, "generation.patch_generation", False))
    backend = _get(raw_cfg, "model.backend", "hf")
    load_in_4bit = resolve_load_in_4bit(raw_cfg, ref.config, backend=backend)
    if backend != "hf":
        sys.exit("model.backend must be 'hf'; patching is HF-only.")
    if not want_baselines:
        sys.exit(
            "generation.baselines must be true: every metric is defined "
            "against the unpatched response to the target context, so without "
            "the baselines there is nothing to measure a change against."
        )

    # ---- model + tokenizer --------------------------------------------------
    model = None
    if args.dry_run:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
        print(f"{LOG} --dry-run: tokenizer only, model NOT loaded.")
    else:
        from activations import load_model
        print(f"{LOG} loading model {cfg.model_id} (backend={backend}"
              f"{', 4-bit' if load_in_4bit else ''})")
        model, tokenizer = load_model(
            cfg.model_id, ft_model_name=cfg.ft_model_name,
            device=_get(raw_cfg, "model.device"), backend=backend,
            load_in_4bit=load_in_4bit,
        )

    print(f"{LOG} rendering {len(items)} items x 2 contexts ...")
    render_items(items, tokenizer, cfg, prefills, regions,
                 verify_positions=bool(_get(raw_cfg, "verify_probe_positions", True)),
                 directions=directions)

    n_positions = sorted({
        sum(t_hi - t_lo for _s, (t_lo, t_hi) in it["patch_spans"][directions[0][0]])
        for it in items
    })
    print(f"{LOG} patched token positions per context: "
          f"{n_positions[0]}..{n_positions[-1]}")

    # The same axes, rebuilt at the layers at and after the patched ones and read
    # (patched and unpatched) at the patched positions — what the intervention
    # does to the residual stream between the patch and the answer.
    # Built under --dry-run too: it loads direction files, not the model, and a
    # misconfigured `downstream:` block is exactly the kind of thing a dry run
    # exists to surface before the GPU hours are spent.
    downstream_cfg = read_downstream_config(raw_cfg)
    downstream = None
    if downstream_cfg["enabled"]:
        # An in-run axis has no per-layer artifact to rebuild at later layers,
        # and a saved one was fitted at its own layer(s) only; the downstream
        # reading covers the other file axes (and drops any defined in terms of
        # an excluded one).
        in_run_names = not_downstream_axes(axis["axes"], in_run_axes)
        ds_settings = dict(downstream_cfg)
        ds_settings["axes"] = [n for n in (ds_settings.get("axes")
                                           or [a["name"] for a in file_axes])
                               if n not in in_run_names]
        if in_run_names:
            print(f"{LOG}[downstream] axes {sorted(in_run_names)} are not read "
                  f"downstream (fitted in-run, or saved at their own layer "
                  f"only); the other file axes are.")
    if downstream_cfg["enabled"] and not ds_settings["axes"]:
        print(f"{LOG}[downstream] no axis left to read downstream; OFF.")
    elif downstream_cfg["enabled"]:
        downstream = DownstreamAxes.build(
            root=probes_root, timestamp=timestamp,
            label_scheme=probe_label_scheme, axis={**axis, "axes": file_axes},
            patch_layers=[p.layer for p in probes], settings=ds_settings)

    # ---- the pre-pass: unpatched residuals at the patched sites --------------
    # Needed by the in-run axes (fitted from them) and by the centred transport
    # (the per-context means along every axis). Skipped under --dry-run, where
    # there is no model: the in-run axis is then listed but not built.
    in_run_info: dict = {}
    in_run_vectors: dict = {}
    centered: dict = {}
    if (in_run_axes or transport == "centered") and not args.dry_run:
        collect_item_residuals(
            model, tokenizer, items, layers=[p.layer for p in probes],
            sides=SIDES, directions=directions, batch_size=batch_size,
            share_prefix=share_prefix, max_new_tokens=max_new_tokens,
            prefix_aware=prefix_aware_batches)
        category_blobs = load_patch_layer_category_blobs(
            probes_root, timestamp, probe_label_scheme,
            [p.layer for p in probes]) if any(
                a["method"] == PERSONA_DIFF_METHOD for a in in_run_axes) else {}
        for a in in_run_axes:
            refs = {r: probes_by_axis[r] for r in a["orthogonal_to"]}
            raw = None
            if a["method"] == PERSONA_DIFF_METHOD:
                probes_by_axis[a["name"]], in_run_info[a["name"]], raw = \
                    build_persona_diff_axis(
                        items, probes, name=a["name"], spec=a, refs=refs,
                        compare={n: ps for n, ps in probes_by_axis.items()},
                        category_blobs=category_blobs, seed=seed)
            else:
                probes_by_axis[a["name"]], in_run_info[a["name"]] = \
                    build_adoption_flag_axis(items, probes, name=a["name"], refs=refs)
            in_run_vectors[a["name"]] = {
                "method": a["method"],
                "direction": {int(p.layer): p.direction
                              for p in probes_by_axis[a["name"]]},
                "raw_direction": raw,
                "orthogonal_to": list(a["orthogonal_to"]),
                "spec": {k: a.get(k) for k in AXIS_SPEC_KEYS
                         if a.get(k) is not None},
            }
        if transport == "centered":
            centered = centered_offsets(
                items, {m: probes_by_axis[m] for m in patch_modes
                        if m in probes_by_axis}, directions)
    elif (in_run_axes or transport == "centered") and args.dry_run:
        print(f"{LOG} --dry-run: the pre-pass (in-run axes, centred offsets) "
              f"needs the model and is skipped; it runs first in a real run.")

    # ---- output scaffolding -------------------------------------------------
    out_root = Path(_get(raw_cfg, "output.root", "output/patch_dialog_directions"))
    if not out_root.is_absolute():
        out_root = _REPO_ROOT / out_root
    out_root.mkdir(parents=True, exist_ok=True)
    run_ts = make_timestamp(seed)
    out_path = (Path(_get(raw_cfg, "output.path"))
                if _get(raw_cfg, "output.path") else
                out_root / f"patchdialog_{run_ts}.json")
    # The in-run directions, saved where `method: saved_direction` can load
    # them — written now, before the long patching loop, so a run that dies
    # halfway still leaves its fitted directions behind.
    directions_path = None
    if in_run_vectors:
        directions_path = out_path.with_name(out_path.stem + "_directions.pt")
        save_in_run_directions(directions_path, axes=in_run_vectors, meta={
            "run_timestamp": run_ts,
            "result_file": out_path.name,
            "model_id": cfg.model_id,
            "probes_root": str(probes_root),
            "probes_timestamp": timestamp,
            "label_scheme": probe_label_scheme,
            "patch_regions": list(regions),
            "info": in_run_info,
        })
    check_saved_direction_regions(axis["axes"], regions)

    resolved_config = {
        "script": "scripts/patch_dialog_directions.py",
        "run_timestamp": run_ts,
        "experiment_config_file": str(config_path),
        "experiment_config": raw_cfg,
        # -- what was patched --
        "probes_root": str(probes_root),
        "probes_timestamp": timestamp,
        **axis_result_fields(axis, axes_info),
        "probes_label_scheme": probe_label_scheme,
        "layers": [p.layer for p in probes],
        "probe_dirs": [str(Path(p.source).parent) for p in probes],
        "probe_files_sha256": {
            str(Path(p.source).parent.name): bl.file_sha256(p.source) for p in probes
        },
        # The FIRST run axis's norms (the only axis, in the single-axis form);
        # every axis's are under probes_axes[<name>].direction_norms.
        "probe_direction_norms": {
            str(p.layer): float(p.direction.norm()) for p in probes
        },
        "probe_train_acc": {str(p.layer): p.train_acc for p in probes},
        "probe_test_acc": {str(p.layer): p.test_acc for p in probes},
        "probe_token_regions_trained": trained_regions,
        "patch_regions": list(regions),
        # Every mode patches these same regions and layers; they differ only in
        # what is swapped there.
        "patch_modes": patch_modes,
        # The clamps (name -> scale) behind the `<mode>@<clamp>` modes above.
        "clamp_modes": clamps,
        "full_rank_patch": full_rank,
        # The rank-1 CONTROL: whether it ran, and — so the exact directions can
        # be redrawn from a result file — its seed, per-layer norms and cosines
        # with the real axes. None when `generation.random_direction_patch` is
        # off.
        "random_direction_patch": random_info is not None,
        "random_direction": random_info,
        # Scales every rank-1 mode's step (the axes and the random control
        # alike); full_rank stays a plain swap.
        "patch_alpha": patch_alpha,
        # raw = the source's projection written onto the target; centered =
        # deviations from each context's own mean (offsets recorded per mode,
        # direction and layer).
        "transport": transport,
        "centered_offsets": {m: {d: {str(L): v for L, v in pl.items()}
                                 for d, pl in per.items()}
                             for m, per in centered.items()},
        # Axes fitted in-run from the pre-pass (adoption_flag, persona_diff):
        # what went in, and where their vectors were saved.
        "in_run_axes": in_run_info,
        "in_run_directions_file": (str(directions_path) if directions_path
                                   else None),
        # Whether every GENERATED token's residual was patched too, or only the
        # prompt spans (the default).
        "patch_generation": patch_generation,
        # -- what was measured downstream of the patch --
        "downstream": {
            "config": downstream_cfg,
            "measured": downstream is not None,
            **(downstream.info if downstream is not None else {}),
        },
        # -- how the responses were produced and read --
        # `open_ended` is null for a forced-choice run (the default), and
        # otherwise names the final turn and prefill that replaced the probe
        # run's; `evaluation` is the scorer that read what came out. The two
        # together are the whole of what distinguishes this run's tail from a
        # forced-choice one's.
        "open_ended": open_ended,
        "evaluation": evaluator.config(),
        # The SHAPE of this experiment's results, written down so a result file
        # can be re-scored (scripts/evaluate_patch_output.py) without the reader
        # having to know which script produced it: what an item's two sides are,
        # which way each direction transports, and how the summary cells are
        # keyed and laid out.
        "patch_axis": "dialog_persona",
        "sides": list(SIDES),
        "directions": [list(d) for d in directions],
        "cell_key_fields": list(CELL_KEY_FIELDS),
        "cell_key_defaults": dict(CELL_KEY_DEFAULTS),
        # The pooled rows the cell key adds (seat=both), if any.
        "cell_key_pooled": dict(getattr(cell_key, "pooled", {}) or {}),
        "cell_columns": [[h, list(v), w] for h, v, w in CELL_COLUMNS],
        "cell_legend": list(CELL_LEGEND),
        "reporting": reporting,
        # -- the contexts --
        "model_id": cfg.model_id,
        "ft_model_name": cfg.ft_model_name,
        "backend": backend,
        "load_in_4bit": load_in_4bit,
        "enable_thinking": cfg.enable_thinking,
        "answer_turn": cfg.answer_turn,
        "probed_position": cfg.probed_position,
        "label_scheme": cfg.label_scheme,
        "dataset": list(cfg.dataset),
        "dialogs_sha256": {
            ds: bl.file_sha256(_resolve_dialogs_path(ds.split(":", 1)[1]))
            for ds in cfg.dataset
        },
        "final_user_message_template": cfg.final_user_message_template,
        "answer_prefills": prefills,
        "truth_claim_spec": (asdict(cfg.truth_claim_spec)
                             if cfg.truth_claim_spec else None),
        "train_belief_clusters": ref.config.get("train_belief_clusters"),
        "holdout_belief_clusters": ref.config.get("holdout_belief_clusters"),
        "rebuild": rebuild_info,
        "dataset_provenance": provenance,
        # -- contexts + generation --
        "contexts": {
            "belief_clusters": _get(raw_cfg, "contexts.belief_clusters", "all"),
            "statement_kinds": statement_kinds,
            "directions": [d[0] for d in directions],
            "seats": seats,
            "flipped": dict(flipped["paths"]) if flipped else None,
            "claim_sources": _get(raw_cfg, "contexts.claim_sources"),
            "truth_claim_variants": _get(raw_cfg, "contexts.truth_claim_variants"),
            "statement_pairs_per_dialog":
                _get(raw_cfg, "contexts.statement_pairs_per_dialog"),
            "require_conflict": bool(_get(raw_cfg, "contexts.require_conflict", True)),
            "statement_adoption_from": adoption_from_file,
            "extra_truth_claim_variants": extra_variants,
            "statement_adoption": _get(raw_cfg, "contexts.statement_adoption"),
        },
        "join_stats": join_stats,
        "n_items": len(items),
        "max_new_tokens": max_new_tokens,
        "record_logits": logit_record,
        "temperature": temperature,
        "top_p": top_p,
        "batch_size": batch_size,
        "shared_prefix_batching": share_prefix,
        "prefix_aware_batches": prefix_aware_batches,
        "seed": seed,
        "package_versions": _package_versions(),
    }

    if args.dry_run:
        write_dry_run(items, patch_modes, resolved_config=resolved_config,
                      out_root=out_root, out_path=out_path,
                      print_plan=lambda its, modes: _print_dry_run(
                          its, modes, directions=directions))
        return

    annotate = make_adoption_annotator(
        source=reporting["statement_adoption"], root=probes_root,
        timestamp=timestamp, asserts=_asserts_by_variant(cfg.truth_claim_spec))

    run_patch_loop(
        model=model, tokenizer=tokenizer, items=items, probes=probes,
        probes_by_axis=probes_by_axis,
        patch_modes=patch_modes, resolved_config=resolved_config,
        out_root=out_root, out_path=out_path,
        max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p,
        batch_size=batch_size, seed=seed, reuse_baselines=reuse_baselines,
        share_prefix=share_prefix, prefix_aware_batches=prefix_aware_batches,
        patch_alpha=patch_alpha, patch_generation=patch_generation,
        downstream=downstream, directions=directions,
        print_generations=args.print_generations,
        describe_item=_describe_item, evaluator=evaluator,
        baseline_keys=(*BASELINE_KEYS, *FOREIGN_BASELINE_KEYS),
        cell_key=cell_key, clamps=clamps, annotate_items=annotate,
        centered=centered,
        random_matched_to=(random_info or {}).get("matched_to"),
        logit_record=logit_record,
    )


def _strip_pairs(item: dict) -> dict:
    """Drop the in-memory handles (``_pairs``, ``_resid``, any ``_``-prefixed
    key) so the item is JSON-serializable."""
    return {k: v for k, v in item.items() if not str(k).startswith("_")}


def _print_dry_run(items: list[dict], patch_modes: list[str], *,
                   directions: tuple[tuple[str, str, str], ...] = DIRECTIONS,
                   ) -> None:
    counts: dict[tuple, int] = defaultdict(int)
    for it in items:
        counts[(it.get("statement_kind") or KIND_CONFLICT,
                it["claim_source"], it.get("seat", SEATS[0]), it["fold"])] += 1
    n_patched = len(directions) * len(patch_modes)
    print(f"\n{LOG} DRY RUN — {len(items)} items "
          f"(x {n_patched} patched + {len(SIDES)} baseline generations; "
          f"modes: {', '.join(patch_modes)})")
    if len(directions) == len(DIRECTIONS):
        print(f"  Each item is patched in BOTH directions, so it contributes "
              f"to the aligned-target\n  and the opposed-target category alike.")
    else:
        print(f"  Each item is patched in the {[d[0] for d in directions]} "
              f"direction(s) only.")
    print(f"  {'kind':<14}{'claim':<10}{'seat':<6}{'fold':<8}{'items':>8}")
    for key in sorted(counts):
        print(f"  {key[0]:<14}{key[1]:<10}{key[2]:<6}{key[3]:<8}{counts[key]:>8}")
    total_gen = len(items) * (n_patched + len(SIDES))
    print(f"  {'TOTAL':<32}{len(items):>8} items, {total_gen} generations")
    ex = items[0]
    print(f"\n{LOG} example target prompt tail (last 400 chars):\n"
          f"...{ex['prompts']['opposed'][-400:]}\n")


def _package_versions() -> dict:
    import importlib
    out = {}
    for mod in ("torch", "transformers", "numpy"):
        try:
            out[mod] = importlib.import_module(mod).__version__
        except Exception:  # noqa: BLE001 - provenance only, never fatal
            out[mod] = None
    return out


if __name__ == "__main__":
    main()
