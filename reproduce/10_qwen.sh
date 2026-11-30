#!/usr/bin/env bash
# Step 1 (GPU: one 80 GB card; roughly 6-10 h in total): Qwen3-32B.
#   a. DiM extraction: per-cell difference-in-means directions, truth claims only,
#      six belief systems, both seats (the paper uses the assistant seat),
#      every other layer L32-L56.                 (experiments/truthonly_seat/dim_qwen32b.yaml)
#   b. Cross-polarity ("claim") patching along u, v, w, a random direction
#      matched to v, and full rank, assistant seat, layers 42-52.
#   c. Cross-dialog patching, same axes and layers.
#   d. Jacobian-lens readouts of u, v, w (+ random control), L32-L56.
# Axes u, v, w are the paper's Eqs. (u4/vED; experiments/truthonly_seat/axes_u4_ved/).
#
#   bash reproduce/10_qwen.sh                  # everything
#   STEPS="b c" bash reproduce/10_qwen.sh      # resume: a later step only
#
# Each step can be resumed: completed sub-steps are skipped.
# Records QWEN_DIM_ROOT, QWEN_DIM_TS, QWEN_SUITE_DIR, QWEN_JLENS_DIR in reproduce/runs.env.
source "$(dirname "$0")/lib.sh"
STEPS=${STEPS:-a b c d}
DIM_DIR=output/truthonly_seat/qwen32b_dim
SUITE_DIR=${QWEN_SUITE_DIR:-output/truthonly_seat/qwen32b_u4ved}
JLENS_DIR=${QWEN_JLENS_DIR:-output/truthonly_seat/qwen32b_u4ved_jlens}

if [[ " $STEPS " == *" a "* ]]; then
    ./run_truthonly_seat.sh --model qwen32b --phases dim --run_dir "$DIM_DIR"
fi
DIM_ROOT=$(manifest_dim "$DIM_DIR" root)
DIM_TS=$(manifest_dim "$DIM_DIR" timestamp)
record QWEN_DIM_ROOT "$DIM_ROOT"
record QWEN_DIM_TS "$DIM_TS"
record QWEN_SUITE_DIR "$SUITE_DIR"
record QWEN_JLENS_DIR "$JLENS_DIR"

export DIM_ROOT DIM_TS LAYERS="42 44 46 48 50 52"
# The paper ran claim patching first; it reuses the dialog-patching baselines
# when they exist, so the order does not change any number.
[[ " $STEPS " == *" b "* ]] && RUN_DIR=$SUITE_DIR ./run_axes_u4_ved.sh patchclaim asst
[[ " $STEPS " == *" c "* ]] && RUN_DIR=$SUITE_DIR ./run_axes_u4_ved.sh patchdialog asst
# The J-lens step reads only the final norm and unembedding: it runs on CPU.
[[ " $STEPS " == *" d "* ]] && RUN_DIR=$JLENS_DIR ./run_axes_u4_ved.sh jlens asst --patch_set jlens.device=cpu
echo "[reproduce] Qwen done."
