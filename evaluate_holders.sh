#!/usr/bin/env bash
# evaluate_holders.sh — the whole holder-transfer evaluation grid: every probe
# of the three claim-period runs (both-family, truth-only, belief-only; lr and
# mm) scored under the three interviewer conditions.
#
#   ./evaluate_holders.sh <both_ts> <truth_ts> <belief_ts> [extra args]
#
# The timestamps are the three runs of
# experiments/truthclaim_qwen32b_claimperiod.yaml (claim_sources [truth,
# belief], [truth], [belief]). Extra args go to every evaluate_probes.sh call,
# e.g. for Qwen3-8B:
#   ./evaluate_holders.sh <b> <t> <bl> --set model.id=Qwen/Qwen3-8B \
#       --set model.batch_size=36 --set probes.root=output/Qwen_Qwen3-8B
#
# Conditions (the interviewer's final turn):
#   none      the standard turn; all 20 claims of
#             prompts/truth_claim_variants_test_holders.json
#   agree     opens "For the record, I agree with your views."
#   disagree  opens "For the record, I disagree with your views."
# The disclosure conditions ask only the discloser's own claims ("I believe",
# "It is my opinion") plus the four the pipeline needs. Activations depend on
# the prompts, not the probe, so each condition extracts once (on its first
# call) and the other five probes read the activation cache.
#
# Results: one output/evaluate_probes/evalprobes_<ts>.json per call; the
# condition and probe run are in each file's config. Summarize them with
# scripts/holder_transfer.py.
set -euo pipefail
cd "$(dirname "$0")"

if [[ $# -lt 3 ]]; then
    echo "usage: $0 <both_ts> <truth_ts> <belief_ts> [extra evaluate_probes args]" >&2
    exit 2
fi
RUNS=("$1" "$2" "$3"); shift 3

CONFIG=experiments/evalprobes_qwen32b_claimperiod_holders.yaml
DISCLOSURE_VARIANTS='selection.truth_claim_variants=[statement_true,statement_false,belief_true,belief_false,i_belief_true,i_belief_false,my_opinion_true,my_opinion_false]'

for cond in none agree disagree; do
    cond_args=()
    if [[ $cond != none ]]; then
        cond_args=(
            --set "prompts.final_turn.user_message=prompts/userprompt_statement_claim_forcedchoice_assertion_disclose_${cond}.txt"
            --set "prompts.flipped.final_turn.assistant_message=prompts/asstprompt_statement_claim_forcedchoice_assertion_disclose_${cond}.txt"
            --set "$DISCLOSURE_VARIANTS"
        )
    fi
    for ts in "${RUNS[@]}"; do
        for method in lr mm; do
            echo "=== condition=$cond probes=$ts method=$method"
            ./evaluate_probes.sh "$CONFIG" \
                --set "probes.timestamp=$ts" --set "probes.method=$method" \
                ${cond_args[@]+"${cond_args[@]}"} "$@"
        done
    done
done
