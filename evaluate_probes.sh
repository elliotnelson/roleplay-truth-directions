#!/usr/bin/env bash
# evaluate_probes.sh — thin launcher for scripts/evaluate_probes.py that
# activates the pod venv and pins cwd to the repo root (cf. run_experiment.sh,
# whose config shape this one takes).
#
#   ./evaluate_probes.sh experiments/evalprobes_qwen32b.yaml [extra args]
#
# Any extra args are forwarded (e.g. --dry-run, --set model.batch_size=8).
#
# THE CONFIG IS A TRAINING CONFIG, minus the fitting keys and plus a `probes:`
# block. It carries the same model / folds / dialogs / prompts / label_scheme /
# ooc / counterdiagonal / truth_claim blocks ./run_experiment.sh takes — read by
# the same code, so the prompts are BUILT rather than reconstructed — and names
# an existing training run by timestamp. Nothing is fitted: every one of that
# run's layer probes is loaded and scored on these prompts.
#
# The point of the split is that the prompts need not be the ones the probe was
# trained on. These axes go out of distribution independently and cross:
#   truth_claim.variants_file      — claim wordings the probe never saw
#                                    (prompts/truth_claim_variants_test.json)
#   selection.belief_clusters      — the probe's train fold, its held-out test
#                                    fold, or both
#   probe_positions.regions        — token positions the probe was never read
#                                    at (prompt_regions.py names; null = where
#                                    it was fitted). Multi-position reads add a
#                                    per-position accuracy table.
#   prompts.role_flip              — both seats: the dialogs as trained and
#                                    role-reversed (persona in the user seat,
#                                    assistant asking). See
#                                    experiments/evalprobes_qwen32b_roleflip_askerturn.yaml
# Results are reported per layer, split by belief-cluster fold x statement kind
# x dialog persona x seat x claim variant, with per-axis marginals.
#
# On a held-out claim, "accuracy" is agreement with the label the trained
# "You believe that ..." claim carries (the model's own expressed belief) — not
# correctness about what the new claim literally asserts. The companion "agree"
# column is agreement with the probe's own PREDICTION on that reference claim.
#
# Like a training run, this WRITES the datasets its config asks for (the
# counterdiagonal and OOC dialog files) — including under --dry-run, since those
# contexts are what there would be to dry-run. Both builds are deterministic in
# the config's seed, so they reproduce byte-identical files.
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
# -u: unbuffered stdout, so a run watched through a redirected log shows
# progress instead of block-buffering it.
exec env PYTHONPATH=. python -u scripts/evaluate_probes.py --config "$CONFIG" "$@"
