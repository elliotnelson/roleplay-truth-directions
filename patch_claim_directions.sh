#!/usr/bin/env bash
# patch_claim_directions.sh — thin launcher for scripts/patch_claim_directions.py
# that activates the pod venv and pins cwd to the repo root (cf. run_experiment.sh
# and patch_dialog_directions.sh, whose config format this shares).
#
#   ./patch_claim_directions.sh experiments/patchclaim_qwen32b.yaml [extra args]
#
# Any extra args are forwarded (e.g. --dry-run, --set generation.batch_size=8).
#
# This is the claim-pair twin of ./patch_dialog_directions.sh. That script fixes
# the {truth_claim} and transports between the aligned and the opposed DIALOG;
# this one fixes the dialog and transports between the two CLAIMS of one pair —
# the same statement, same persona, asked about by "...is true." vs
# "...is false." (or "You believe that ... is true/false."). Patching therefore
# inverts what the question asks, so nearly every item should be flippable at
# full rank, and the probe direction's flip rate is read against an upper bound
# that actually moved.
#
# The axis patched along is probes.method, exactly as in the dialog script (the
# same reader, the same code):
#
#   lr | mm     — the run's own trained probe at each layer.
#   category_mm — a signed combination of the eight per-category mass-mean
#                 directions, weighted +1/0/-1 each by probes.category_terms.
#   diff_pca    — one direction of the claim-difference PCA at each layer
#                 (scripts/difference_pca.py, which decomposes the asserts=true
#                 minus asserts=false displacements THIS experiment transports):
#                 probes.pca_component: k picks PC_k, and `mean` picks the mean
#                 difference vector. The unsupervised counterpart of the probe —
#                 see experiments/patchclaim_qwen32b_diffpca.yaml.
#
# All three are one direction per layer, so everything else — the positions, the
# alpha scaling, the full-rank upper bound, the results table — is unchanged.
# What is selected is contexts.statement_kinds (conflict, counterdiag and/or
# ooc) x contexts.dialog_sides (which persona's context to patch INSIDE) x
# contexts.claim_sources (which claim pair to patch ACROSS).
#
# `ooc` is available HERE and not in the dialog script: an out-of-context fact
# carries no persona, so there is no aligned/opposed pair to transport between,
# but there are still two claims about it. Being dialog-independent it has no
# dialog file of its own, so an `ooc:` block in the config distributes the facts
# over the probe run's carrier dialogs first (scripts/build_ooc_dialogs.py, the
# same builder run_experiment.py uses at training time). See
# experiments/patchclaim_qwen32b_ooc.yaml.
#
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
# A third patching pass beside the axes: the same rank-1 op, the same layers,
# the same token positions and the same alpha, along a direction drawn at RANDOM
# (one per layer, seeded by generation.random_direction_seed or the run's seed).
# So a config naming a 'truth' and a 'belief' axis runs the experiment three
# times over — truth, belief, random — plus the shared full-rank upper bound.
#
# It is the floor the axes are read against: an axis flip rate that a random
# direction matches is an effect of perturbing these sites, not of that
# direction. Its responses are recorded and its statistics computed exactly as
# an axis' are (same per-category tables, same aggregate rows, same vs-upper-
# bound comparison), and the `downstream:` block reads the 'truth' and 'belief'
# axes after a random patch just as it does after a truth or belief patch — so
# "how far downstream did the intervention carry" is answered for the control
# too. Turn it off with `generation.random_direction_patch: false` or
# --set generation.random_direction_patch=false; redraw it with
# --set generation.random_direction_seed=1.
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
# The same experiment with the model writing ABOUT the claim instead of judging
# it in a word. `open_ended:` replaces the final user turn and the assistant
# prefill and nothing else; `evaluation:` says how the responses are read —
# `api` has a judge model rate each 0-4, replacing the flip rate with how far
# that rating moved from the unpatched baseline and what share of the way to the
# other side's baseline it covered. See
# experiments/patchclaim_qwen32b_openended.yaml.
#
# The open-ended final turn MUST still carry {truth_claim} here: an item's two
# sides differ only inside the claim, so a turn without it renders them to the
# same prompt and there is nothing left to transport. A template without it is
# refused, with that explanation. (The dialog script has no such requirement —
# there the claim is what is held fixed.)
#
# `evaluation: {api: {run_after_generation: false}}` generates without needing
# an ANTHROPIC_API_KEY on the pod; ./evaluate_patch_output.sh then rates the
# result file wherever the key lives, and is also how to re-judge with a
# different rubric or model without regenerating.
#
# generation.patch_generation (default false) additionally patches every
# GENERATED token, not only the prompt spans — unnecessary for a one-word answer
# that sits a token away from the patched sites, worth trying when the response
# runs for hundreds of tokens. A different intervention, not a stronger one.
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
exec env PYTHONPATH=. python -u scripts/patch_claim_directions.py --config "$CONFIG" "$@"
