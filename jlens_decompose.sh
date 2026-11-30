#!/usr/bin/env bash
# jlens_decompose.sh — which output tokens a residual-stream direction promotes
# and suppresses through the Jacobian lens. Thin wrapper around
# jlens_decompose.py (activates the venv, pins cwd); every argument is passed on.
#
#   One trained probe (lr.pt / mm.pt of a layer dir):
#     ./jlens_decompose.sh --probe output/Qwen_Qwen3-32B_20260909_774638/L50_20260909_774638 --topk 40
#   Per-category mass-mean directions / mixtures, named as the patching configs
#   name them (a `probes:` block, flat or `axes:` + orthogonal_to):
#     ./jlens_decompose.sh --config experiments/jlensdecomp_qwen32b_mm-orthogonal.yaml
#     ./jlens_decompose.sh --config experiments/patchdialog_qwen32b_mm-orthogonal.yaml \
#                          --layer_range 35 55 --random_control
#   A bare direction file:
#     ./jlens_decompose.sh --direction_pt dir.pt --model_id Qwen/Qwen3-32B --layer 50
#
# See `python jlens_decompose.py -h` and the module docstring.
set -euo pipefail
cd "$(dirname "$0")"

if [[ -z "${VIRTUAL_ENV:-}" ]]; then
    if [[ -f /workspace/venv/bin/activate ]]; then
        # shellcheck disable=SC1091
        source /workspace/venv/bin/activate
    fi
fi
# Model weights to /workspace, not the container disk (see scripts/pod_env.sh).
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/scripts/pod_env.sh"

PYTHONPATH=. python jlens_decompose.py "$@"
