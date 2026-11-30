#!/usr/bin/env bash
# Step 3 (GPU): logistic-regression probes.
#   a. Qwen3-32B, final input token        (Fig. test-acc; LR overlay of Fig. DiM-2Dplane)
#   b. Llama-3.3-70B-Instruct, final token, NF4 4-bit (App. lr-llama; one 80 GB card)
#   c. Qwen3-32B, claim period: three fits (truth+belief claims, truth only,
#      belief only) from one extraction                  (belief-attribution tables)
#   d. Score the three claim-period probes on held-out claims under three
#      interviewer-disclosure conditions (none / agree / disagree), lr and mm
#      (18 evaluations; the tables use the lr ones)
#
#   bash reproduce/30_lr_probes.sh
#   STEPS="c d" bash reproduce/30_lr_probes.sh
#
# Records QWEN_LR_TS, LLAMA_LR_TS, QWEN_CP_{BOTH,TRUTH,BELIEF}_TS in reproduce/runs.env.
source "$(dirname "$0")/lib.sh"
STEPS=${STEPS:-a b c d}
MARK=$(mktemp)

fit() {  # fit KEY CONFIG [run_experiment args]
    local key=$1; shift
    touch "$MARK"; sleep 1
    ./run_experiment.sh "$@"
    record "$key" "$(newest_ts_since "$MARK")"
}

[[ " $STEPS " == *" a "* ]] && fit QWEN_LR_TS  experiments/paper/lr_qwen32b_finaltoken.yaml
[[ " $STEPS " == *" b "* ]] && fit LLAMA_LR_TS experiments/paper/lr_llama70b_finaltoken.yaml

CP=experiments/truthclaim_qwen32b_claimperiod.yaml
if [[ " $STEPS " == *" c "* ]]; then
    # The first fit extracts and caches the activations; the other two only refit.
    fit QWEN_CP_BOTH_TS   $CP
    fit QWEN_CP_TRUTH_TS  $CP --set 'truth_claim.claim_sources=[truth]'
    fit QWEN_CP_BELIEF_TS $CP --set 'truth_claim.claim_sources=[belief]'
fi

if [[ " $STEPS " == *" d "* ]]; then
    load_runs
    ./evaluate_holders.sh "$QWEN_CP_BOTH_TS" "$QWEN_CP_TRUTH_TS" "$QWEN_CP_BELIEF_TS"
fi
rm -f "$MARK"
echo "[reproduce] LR probes done."
