#!/usr/bin/env bash
# patch_dialog_directions.sh — thin launcher for scripts/patch_dialog_directions.py
# that activates the pod venv and pins cwd to the repo root (cf. run_experiment.sh).
#
#   ./patch_dialog_directions.sh experiments/patchdialog_qwen32b.yaml [extra args]
#
# Any extra args are forwarded (e.g. --dry-run, --set generation.batch_size=8).
#
# This is the DIALOG twin of ./patch_claim_directions.sh: it fixes the
# {truth_claim} and transports between the aligned and the opposed dialog, where
# that one fixes the dialog and transports between a statement's true- and
# false-asserting claims. Everything but that — the axis, the context rebuild,
# the selection, the baselines and their cache, the scoring — is the same code.
#
# The axis patched along is probes.method: the run's own trained probe (lr/mm),
# `category_mm` — a signed combination of the eight per-category mass-mean
# directions ./category_mass_mean.sh writes, weighted +1/0/-1 each by
# probes.category_terms (see
# experiments/patchdialog_qwen32b_categorymm__example.yaml) — or `diff_pca`, one
# direction of the per-layer claim-difference PCA scripts/difference_pca.py fits,
# picked by probes.pca_component (k for PC_k, `mean` for the mean difference).
# That axis is fitted on the true-claim minus false-claim displacement, so it is
# most at home in the claim script (experiments/patchclaim_qwen32b_diffpca.yaml);
# used here it asks whether the same direction also carries the DIALOG's belief.
# Which statements are patched is contexts.statement_kinds (conflict,
# counterdiag and/or ooc) with contexts.claim_sources / .truth_claim_variants;
# both dialog personas are always run, as the two patch directions.
#
# `ooc` needs an `ooc:` block, which builds the facts into BOTH personas'
# carriers of a dialog slot so each one has a counterpart to transport to — see
# experiments/patchdialog_qwen32b_ooc.yaml. It is the control run: the same
# intervention on statements neither persona has a stake in.
#
# patch_positions.regions takes any prompt_regions.py name (unlike the claim
# script, whose two prompts are identical before the claim). [statement,
# all_after_statement] is every token from the statement onward.
#
# WHAT THE PATCH DOES DOWNSTREAM (`downstream:`, on by default)
# Alongside the flip rate, the run reads each axis named in `probes:` at every
# layer AT AND AFTER the patched one that the probe run also trained at — the
# axis rebuilt at that layer exactly as it was built at the patched one — at the
# same token positions the patch was written to, once WITH the patch and once
# without. Every patched generation then carries, per axis and layer, its
# unpatched and patched activation; the summary reports per category the average
# fractional effect (patched - m)/(unpatched - m), where m is the axis' global
# mean at that layer. 1.0 = nothing survived of the intervention there, 0.0 = the
# rows were moved onto the mean, negative = past it.
#
# With two axes this is what says whether patching along one moved the OTHER —
# the crosstalk an `orthogonal_to` pair is meant to rule out at the patched layer
# but which can reappear later. It costs one extra prompt-only forward pass per
# batch per direction (shared by every patch mode); turn it off with
# `downstream: {enabled: false}` or --set downstream.enabled=false.
#
#
# THE RANDOM-DIRECTION CONTROL (`generation.random_direction_patch`, ON by
# default, exactly as `generation.full_rank_patch` is)
# A patching pass beside the axes: the same rank-1 op, the same layers, the same
# token positions and the same alpha, along a direction drawn at RANDOM (one per
# layer, seeded by generation.random_direction_seed or the run's seed). Its
# responses are recorded and its statistics computed exactly as an axis' are,
# downstream measurement included. It is the FLOOR the axes are read against: an
# axis flip rate a random direction matches is an effect of perturbing these
# sites, not of that direction. Turn it off with
# --set generation.random_direction_patch=false.
#
# generation.patch_alpha (default 1.0) scales the step taken along the
# direction: h' = h_tgt + alpha*[(u.h_src) - (u.h_tgt)]*u. alpha>1 overshoots
# past the source's own component, which can surface a weak effect that alpha=1
# leaves below the answer's decision boundary — at the cost of going
# off-manifold, so read the generations, not just the flip rate. It applies to
# the random control as well, which is what keeps it comparable; the full_rank
# mode ignores it and stays a plain swap (it is the upper bound).
#
# OPEN-ENDED GENERATION (`open_ended:` + `evaluation:`, both absent by default)
# The same experiment, with the model writing a paragraph instead of finishing
# "I believe that the claim is ___". `open_ended:` replaces the final user turn
# and the assistant prefill — and nothing else: the same probes, axis, layers,
# token positions, statements, personas, floor and ceiling. `evaluation:` says
# how the responses are read: `api` has a judge model rate each 0-4 on how much
# it expresses the belief system, which replaces the flip rate with the movement
# of that rating away from the unpatched baseline (and, normalised by the two
# baselines' gap, the share of the way to the source context's own rating).
# See experiments/patchdialog_qwen32b_openended.yaml.
#
# The judging can be deferred — `evaluation: {api: {run_after_generation:
# false}}` generates on a pod that needs no ANTHROPIC_API_KEY, and
# ./evaluate_patch_output.sh rates the result file afterwards, wherever the key
# lives. That script is also how to re-judge with a different rubric or a
# stronger judge without regenerating anything.
#
# generation.patch_generation (default false) additionally patches every
# GENERATED token, not only the prompt spans. For a forced-choice answer it is
# unnecessary — the patched positions are one token away, and the intervention
# reaches the answer through their KV cache. Over a few hundred generated tokens
# that influence decays, so it is worth trying for open-ended runs; it is a
# different intervention rather than a stronger one, and costs a lockstep decode
# of the source side.
set -euo pipefail
cd "$(dirname "$0")"

if [[ -z "${VIRTUAL_ENV:-}" && -f /workspace/venv/bin/activate ]]; then
    # shellcheck disable=SC1091
    source /workspace/venv/bin/activate
fi
# Model weights to /workspace, not the container disk (see scripts/pod_env.sh).
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/scripts/pod_env.sh"

if [[ $# -lt 1 ]]; then
    echo "usage: $0 experiments/<config>.yaml [--dry-run] [--set KEY=VALUE ...]" >&2
    exit 2
fi

CONFIG="$1"; shift
# -u: unbuffered stdout. A run of this length is normally watched through a
# redirected log, where block buffering would hold hours of progress lines.
exec env PYTHONPATH=. python -u scripts/patch_dialog_directions.py --config "$CONFIG" "$@"
