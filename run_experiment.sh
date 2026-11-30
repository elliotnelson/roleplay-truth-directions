#!/usr/bin/env bash
# run_experiment.sh — thin launcher for run_experiment.py that activates the
# pod venv (as train_probes.sh did) and pins cwd to the repo root.
#
#   ./run_experiment.sh experiments/truthclaim_qwen32b.yaml [extra run_experiment.py args]
#
# Any extra args are forwarded (e.g. --dry-run, --set model.batch_size=8).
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
exec python run_experiment.py --config "$CONFIG" "$@"
