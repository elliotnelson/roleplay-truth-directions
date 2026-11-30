#!/usr/bin/env bash
# One phase x one seat of the truth-only suite with the u4/vED axes
# (experiments/truthonly_seat/axes_u4_ved/), on the existing DiM run
# 20261106_138596 (per-cell directions at L32-L56). Every call writes into the
# same run folder, so the four calls can be made in any order, one at a time:
#
#   ./run_axes_u4_ved.sh patchdialog asst
#   ./run_axes_u4_ved.sh patchclaim  asst     # reuses asst patchdialog baselines if present
#   ./run_axes_u4_ved.sh patchdialog user
#   ./run_axes_u4_ved.sh patchclaim  user
#   ./run_axes_u4_ved.sh jlens       asst     # optional (no dialogs; J-lens readouts)
#
# Extra arguments go to scripts/run_truthonly_seat.py (e.g. --dry-run).
# Environment overrides:
#   RUN_DIR  run folder        (default output/truthonly_seat/qwen32b_u4ved_138596)
#   LAYERS   patched layers    (default 42 44 46 48 50 52)
#   DIM_ROOT / DIM_TS          (default output/Qwen_Qwen3-32B / 20261106_138596)
# Do not run two calls at once: they share the GPU and the run's manifest.
set -euo pipefail
cd "$(dirname "$0")"

if [[ $# -lt 2 ]]; then
    sed -n '2,20p' "$0"; exit 2
fi
phase=$1; seat=$2; shift 2
case $phase in patchdialog|patchclaim|jlens) ;; *) echo "phase: patchdialog|patchclaim|jlens"; exit 2;; esac
case $seat in asst|user) ;; *) echo "seat: asst|user"; exit 2;; esac

V=experiments/truthonly_seat/axes_u4_ved
RUN_DIR=${RUN_DIR:-output/truthonly_seat/qwen32b_u4ved_138596}
LAYERS=${LAYERS:-42 44 46 48 50 52}
DIM_ROOT=${DIM_ROOT:-output/Qwen_Qwen3-32B}
DIM_TS=${DIM_TS:-20261106_138596}

layer_args=()
if [[ $phase != jlens ]]; then
    # shellcheck disable=SC2206
    layer_args=(--${phase}_layers $LAYERS)
fi

exec ./run_truthonly_seat.sh --model qwen32b --phases "$phase" --seats "$seat" \
    --dim_root "$DIM_ROOT" --dim_timestamp "$DIM_TS" \
    --patchdialog_yaml $V/patchdialog_qwen32b.yaml \
    --patchclaim_yaml  $V/patchclaim_qwen32b.yaml \
    --jlens_yaml       $V/jlensdecomp_qwen32b.yaml \
    --run_dir "$RUN_DIR" ${layer_args[@]+"${layer_args[@]}"} "$@"
