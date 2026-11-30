#!/usr/bin/env bash
# Step 4 (CPU, a few minutes): every figure and table of the paper from the
# runs of steps 1-3, into results/. No GPU and no model weights needed.
#
#   bash reproduce/40_figures_tables.sh
#   RUNS_ENV=reproduce/runs.paper.env bash reproduce/40_figures_tables.sh   # the paper's own runs
#
# results/figures/<paper figure file>.png   (names as in the paper's figures/ folder)
# results/tables/                           LaTeX tables + JSON/text for the numbers in the text
source "$(dirname "$0")/lib.sh"
load_runs
F=results/figures; T=results/tables; W=results/work
mkdir -p "$F" "$T" "$W"/{qwen,llama}
AXES="--axes output_verdict persona_conflict answer_persona_agreement"
PLANE=experiments/truthonly_seat/axes_u4_ved/dirplane_qwen32b.yaml
QLR_ROOT=$(run_root "$QWEN_LR_TS")
QPC=("$QWEN_SUITE_DIR"/asst/patch_claim_directions/patchclaim_*.json)
QPD=("$QWEN_SUITE_DIR"/asst/patch_dialog_directions/patchdialog_*.json)
LPC=("$LLAMA_SUITE_DIR"/asst/patch_claim_directions/patchclaim_*.json)
LPD=("$LLAMA_SUITE_DIR"/asst/patch_dialog_directions/patchdialog_*.json)
layer() { python scripts/paper/pick_layer.py "$@"; }

echo "== Fig. DiM_test_acc (Qwen, Llama panels): within-condition DiM accuracies"
python scripts/plot_within_category_mm_accuracy.py "$QWEN_DIM_ROOT" --timestamp "$QWEN_DIM_TS" \
    --seat asst --truth_only --out_dir $W/qwen
cp $W/qwen/within_category_mm_accuracy_asst_truth_"$QWEN_DIM_TS".png $F/DiM_acc_within_category_asst_qwen3-32b.png
python scripts/plot_within_category_mm_accuracy.py "$LLAMA_DIM_ROOT" --timestamp "$LLAMA_DIM_TS" \
    --seat asst --truth_only --out_dir $W/llama
cp $W/llama/within_category_mm_accuracy_asst_truth_"$LLAMA_DIM_TS".png $F/DiM_acc_within_category_llama3.3-70b_asst.png

echo "== Figs. DiM-2Dplane, DiM_magnitudes, crosslayer-cossim (Qwen; LR overlay from the final-token LR probe)"
python scripts/plot_direction_plane.py --config $PLANE --root "$QWEN_DIM_ROOT" --timestamp "$QWEN_DIM_TS" \
    --out_dir $W/qwen --set plot.out_tag=u4ved
python scripts/plot_direction_plane.py --config $PLANE --root "$QWEN_DIM_ROOT" --timestamp "$QWEN_DIM_TS" \
    --out_dir $W/qwen --probe_root "$QLR_ROOT" --probe_timestamp "$QWEN_LR_TS" \
    --set plot.out_tag=u4ved-lr --set plot.axis_drift=false
Q=$W/qwen/direction_plane_"$QWEN_DIM_TS"
cp ${Q}__u4ved-lr_trajectory.png $F/DiM-plane-trajectories_lr_asst_u4ved_qwen3-32b.png
cp ${Q}__u4ved_components.png    $F/DiM_magnitude_uvw_asst_u4ved_qwen3-32b.png

echo "== App. DiM axes for Llama (plane, magnitudes)"
python scripts/plot_direction_plane.py --config $PLANE --root "$LLAMA_DIM_ROOT" --timestamp "$LLAMA_DIM_TS" \
    --out_dir $W/llama --set plot.out_tag=u4ved
L=$W/llama/direction_plane_"$LLAMA_DIM_TS"
cp ${L}__u4ved_trajectory.png $F/DiM-plane-trajectories_llama3.3-70b_asst.png
cp ${L}__u4ved_components.png $F/DiM_magnitude_uvw_llama3.3-70b_asst.png

echo "== App. crosslayer-cossim: Qwen over Llama"
python scripts/paper/stack_heatmaps.py ${Q}__u4ved_axis_drift.png ${L}__u4ved_axis_drift.png \
    $F/heatmap_cossim_crosslayer_qwen_llama_asst_u4ved.png

echo "== App. lr-dim-cos: cosines of the final-token LR probe with u, v, w"
python scripts/plot_lr_axis_cosines.py --dim_root "$QWEN_DIM_ROOT" --dim_ts "$QWEN_DIM_TS" \
    --lr_root "$QLR_ROOT" --lr_ts "$QWEN_LR_TS" --layers 40 42 44 46 48 50 52 --seat asst --axes u4ved \
    --out $F/lr_dim_axis_cosines_lr_asst_u4ved_qwen3-32b.png

echo "== Fig. patch_claims_DiM (Qwen) and App. patch-claims-models (Llama): cross-polarity patching"
python scripts/plot_patchdialog_layers.py qwen --files "${QPC[@]}" --seat asst --dialog aligned \
    --split adoption truth $AXES --no_title --no_model_label \
    --out $F/patchclaim_endorse-vs-disavow_qwen3-32B_asst_u4ved.png
python scripts/plot_patchdialog_layers.py llama --files "${LPC[@]}" --seat asst --dialog aligned \
    --split adoption truth --line_split target_answer $AXES --no_title --no_model_label \
    --out $F/patchclaim_endorse-vs-disavow_llama3.3-70B_asst.png

echo "== Fig. patch_dialogs_by_claim (Qwen) and App. patch-dialogs-models (Llama): cross-dialog patching"
python scripts/plot_patchdialog_layers.py qwen --files "${QPD[@]}" --seat asst --adoption endorse --contrast \
    --split truth claim_correct --no_title $AXES \
    --out $F/patch_DiM_dialogs_endorse_by-claim_qwen3-32b_asst_u4ved.png
python scripts/plot_patchdialog_layers.py llama --files "${LPD[@]}" --seat asst --adoption endorse --contrast \
    --split truth claim_correct --no_title $AXES \
    --out $F/patch_DiM_dialogs_endorse_by-claim_llama3.3-70b_asst.png

echo "== Fig. test-acc (Qwen) and App. lr-llama: LR probe test accuracy"
python scripts/plot_lr_test_accuracy_paper.py "$QWEN_LR_TS" --flip_roles both \
    --save_path $F/lr_test_accuracy_bothroles_qwen3-32b.png
python scripts/plot_lr_test_accuracy_paper.py "$LLAMA_LR_TS" --flip_roles both \
    --save_path $F/lr_test_accuracy_bothroles_llama3.3-70b.png

echo "== Belief-attribution tables (main text + appendix) and their in-text numbers"
EVALS=()
for ts in "$QWEN_CP_BOTH_TS" "$QWEN_CP_TRUTH_TS" "$QWEN_CP_BELIEF_TS"; do
    EVALS+=($(python - "$ts" <<'EOF'
import glob, gzip, json, sys
# The eval files that scored probe run sys.argv[1]; prefer .json over .json.gz.
seen = {}
for p in sorted(glob.glob("output/evaluate_probes/evalprobes_*.json*")):
    if p.endswith("_dryrun.json"):
        continue
    stem = p[:-3] if p.endswith(".gz") else p
    if stem in seen:
        continue
    d = json.load(gzip.open(p) if p.endswith(".gz") else open(p))
    if d["config"]["probes"]["timestamp"] == sys.argv[1]:
        seen[stem] = p
print("\n".join(seen.values()))
EOF
))
done
python scripts/make_belief_attribution_tables.py --layer 50 --out_dir $T "${EVALS[@]}" | tee $T/belief_attribution_in_text_numbers.txt

echo "== Table vpatch-downstream-u (Qwen, L48) and its log-odds column"
Q48=$(layer 48 "${QPC[@]}"); Q46=$(layer 46 "${QPC[@]}")
python scripts/paper/downstream_table_u4ved.py "$QWEN_DIM_ROOT" "$QWEN_DIM_TS" "$Q48" > $T/vpatch_downstream_u_qwen.json
python scripts/vpatch_sign_checks/downstream_logodds.py "$Q48" > $T/vpatch_downstream_logodds_qwen.txt

echo "== App. tables: v-patch flips by unpatched answer, paired sign test, Llama downstream table"
L30=$(layer 30 "${LPC[@]}"); L34=$(layer 34 "${LPC[@]}")
python scripts/vpatch_sign_checks/by_answer.py "$Q46" "$Q48" "$L30" "$L34" > $T/vpatch_flips_by_answer.txt
python scripts/vpatch_sign_checks/paired_sign.py "$Q46" "$Q48" "$L30" "$L34" > $T/vpatch_paired_sign.txt
python scripts/vpatch_sign_checks/downstream_u_llama.py "$L30" "$LLAMA_DIM_ROOT" "$LLAMA_DIM_TS" 32 34 36 38 \
    > $T/vpatch_downstream_u_llama.txt

echo "== App. adoption: endorse / disavow / inconsistent per belief system"
python scripts/statement_adoption_breakdown.py "$QWEN_DIM_ROOT" $T/adoption_labels_qwen.json --ts "$QWEN_DIM_TS" \
    > $T/adoption_qwen.txt
python scripts/statement_adoption_breakdown.py "$LLAMA_DIM_ROOT" $T/adoption_labels_llama.json --ts "$LLAMA_DIM_TS" \
    > $T/adoption_llama.txt

echo "== J-lens tables: token lists (the paper's tables were written by hand from these)"
python scripts/paper/print_jlens.py "$(ls "$QWEN_JLENS_DIR"/asst/jlens/jlensdecomp_*.json)" > $T/jlens_qwen32b.txt
python scripts/paper/print_jlens.py "$(ls "$LLAMA_JLENS_DIR"/asst/jlens/jlensdecomp_*.json)" > $T/jlens_llama70b.txt

echo "[reproduce] figures in $F, tables and numbers in $T"
