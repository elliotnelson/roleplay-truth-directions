#!/usr/bin/env bash
# Step 2 (GPU: one ~141 GB card for bf16, e.g. H200/B200): Llama-3.3-70B-Instruct.
# Same suite as reproduce/10_qwen.sh, assistant seat only, bf16:
#   a. DiM extraction (every other layer L20-L70) + cross-polarity patching
#   b. cross-dialog patching
#   c. Jacobian-lens readouts (lens on CPU)
# Patched layers 26, 30, 34, 38.
#
#   bash reproduce/20_llama.sh
#   STEPS="b c" bash reproduce/20_llama.sh
#
# Records LLAMA_DIM_ROOT, LLAMA_DIM_TS, LLAMA_SUITE_DIR, LLAMA_JLENS_DIR in reproduce/runs.env.
source "$(dirname "$0")/lib.sh"
STEPS=${STEPS:-a b c}
SUITE_DIR=${LLAMA_SUITE_DIR:-output/truthonly_seat/llama70b_u4ved_bf16_asst}
JLENS_DIR=${LLAMA_JLENS_DIR:-output/truthonly_seat/llama70b_u4ved_bf16_asst_jlens}
LAYERS=26,30,34,38

[[ " $STEPS " == *" a "* ]] && RUN_DIR=$SUITE_DIR ./run_axes_u4_ved_llama70b.sh dim,patchclaim asst --layers $LAYERS
DIM_ROOT=$(manifest_dim "$SUITE_DIR" root)
DIM_TS=$(manifest_dim "$SUITE_DIR" timestamp)
record LLAMA_DIM_ROOT "$DIM_ROOT"
record LLAMA_DIM_TS "$DIM_TS"
record LLAMA_SUITE_DIR "$SUITE_DIR"
record LLAMA_JLENS_DIR "$JLENS_DIR"

[[ " $STEPS " == *" b "* ]] && RUN_DIR=$SUITE_DIR ./run_axes_u4_ved_llama70b.sh patchdialog asst --layers $LAYERS
[[ " $STEPS " == *" c "* ]] && RUN_DIR=$JLENS_DIR ./run_axes_u4_ved_llama70b.sh jlens asst \
    --dim_root "$DIM_ROOT" --dim_timestamp "$DIM_TS" --patch_set jlens.device=cpu
echo "[reproduce] Llama done."
