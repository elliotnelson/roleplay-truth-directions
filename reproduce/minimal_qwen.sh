#!/usr/bin/env bash
# Minimal GPU check that the core Qwen3-32B results reproduce (~1 h on one 80 GB GPU):
#   1. DiM extraction (the paper's directions)            = step 1a of 10_qwen.sh
#   2. cross-polarity patching at layers 46 and 48, assistant seat, axes u, v, w,
#      random (matched to v) and full rank                 = step 1b, two layers
#   3. print the flip counts, adoption counts and Table vpatch-downstream-u next
#      to the paper's values
#
#   bash reproduce/minimal_qwen.sh 2>&1 | tee minimal_qwen.log
#
# Resumable: rerunning skips completed steps. LAYERS="48" for one layer only.
source "$(dirname "$0")/lib.sh"
DIM_DIR=output/truthonly_seat/qwen32b_dim
SUITE_DIR=output/truthonly_seat/qwen32b_u4ved_minimal
LAYERS=${LAYERS:-46 48}

./run_truthonly_seat.sh --model qwen32b --phases dim --run_dir "$DIM_DIR"
DIM_ROOT=$(manifest_dim "$DIM_DIR" root)
DIM_TS=$(manifest_dim "$DIM_DIR" timestamp)
record QWEN_DIM_ROOT "$DIM_ROOT"
record QWEN_DIM_TS "$DIM_TS"

RUN_DIR=$SUITE_DIR DIM_ROOT=$DIM_ROOT DIM_TS=$DIM_TS LAYERS=$LAYERS ./run_axes_u4_ved.sh patchclaim asst

FILES=("$SUITE_DIR"/asst/patch_claim_directions/patchclaim_*.json)
echo; echo "######## flip counts (paper values below each layer)"
python scripts/paper/check_minimal_qwen.py "${FILES[@]}"
echo; echo "######## adoption (paper: endorse 275, disavow 73, inconsistent 165)"
python scripts/statement_adoption_breakdown.py "$DIM_ROOT" /tmp/adoption_labels.json --ts "$DIM_TS" | grep -E "n statements|^[A-Z]"
if L48=$(python scripts/paper/pick_layer.py 48 "${FILES[@]}" 2>/dev/null); then
    echo; echo "######## Table vpatch-downstream-u (paper, endorse n=536: -0.11 -0.13 -0.09 -0.09; disavow n=148: +0.05 +0.05 +0.04 +0.04)"
    python scripts/paper/downstream_table_u4ved.py "$DIM_ROOT" "$DIM_TS" "$L48"
fi
echo; echo "Done. To compare the directions with the paper's run, copy $DIM_ROOT/L*_$DIM_TS/category_mm_$DIM_TS.pt"
echo "back and run check_minimal_qwen.py with --dim_root/--dim_ts/--paper_dim_root."
