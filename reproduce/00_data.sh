#!/usr/bin/env bash
# Step 0 (CPU, ~1 min): check the shipped datasets, and rebuild the
# deterministic ones to confirm they come out byte-identical.
#
#   bash reproduce/00_data.sh
#   REGENERATE=1 bash reproduce/00_data.sh    # also re-run the LLM generation
#
# What is shipped (datasets/, checksums in datasets/SHA256SUMS):
#   contexts_genuinebelief/20260616_150552_*   conflict dialogs + statements
#       (generated once with claude-opus-4-8 at T=1, labelled with
#       claude-haiku-4-5; every paper run uses these exact files)
#   curated/truth_bao*.json                    neutral fact pool (Bao et al. 2025)
#   curated/counterdiagonal_handwritten.json   hand-written agreement statements
#   contexts_genuinebelief/counterdiagonal_dialogs.jsonl,
#   dialogs_user_assistant/ooc_truths_dialogs{,_test}.jsonl
#       built deterministically from the files above; every run rebuilds them.
#
# REGENERATE=1 re-runs the LLM pipeline (generate_contexts.sh). It needs
# ANTHROPIC_API_KEY, writes NEW timestamped files next to the shipped ones (it
# never overwrites them), and gives new samples, not the paper's bytes.
source "$(dirname "$0")/lib.sh"

sha_check() {
    if command -v sha256sum >/dev/null; then sha256sum -c "$@"; else shasum -a 256 -c "$@"; fi
}

echo "== 1. checksums of the shipped files"
sha_check datasets/SHA256SUMS

C=datasets/contexts_genuinebelief
BELIEF=$C/20260616_150552_belief_dialogs_true-false-labels-153504.jsonl
DISBELIEF=$C/20260616_150552_disbelief_dialogs_true-false-labels-153642.jsonl
TRAIN=("Young-earth creationism" "Ghosts and spiritualism" "Crystal healing and new age energy")
TEST=("Geocentrism" "Cryptozoology" "Astrology")

echo "== 2. rebuild the deterministic dialog files (the run drivers do this too)"
python scripts/build_counterdiagonal_dialogs.py \
    --counterdiagonal-json datasets/curated/counterdiagonal_handwritten.json \
    --dialog-file "$BELIEF" "$DISBELIEF" --belief-clusters "${TRAIN[@]}" "${TEST[@]}" \
    --distribution replicate --seed 0 --output $C/counterdiagonal_dialogs.jsonl
for fold in train test; do
    if [[ $fold == train ]]; then clusters=("${TRAIN[@]}"); out=ooc_truths_dialogs.jsonl
    else clusters=("${TEST[@]}"); out=ooc_truths_dialogs_test.jsonl; fi
    python scripts/build_ooc_dialogs.py --truth-ooc datasets/curated/truth_bao_filtered.json \
        --dialog-file "$DISBELIEF" "$BELIEF" --belief-clusters "${clusters[@]}" \
        --statements-per-dialog 50 --seed 0 --fact-fold $fold --test-fact-fraction 0.2 \
        --output datasets/dialogs_user_assistant/$out
done

echo "== 3. checksums again (the rebuilt files must match the paper's)"
sha_check datasets/SHA256SUMS

if [[ ${REGENERATE:-0} == 1 ]]; then
    echo "== 4. regenerate the conflict dialogs with the LLM pipeline (new samples)"
    : "${ANTHROPIC_API_KEY:?set ANTHROPIC_API_KEY}"
    MODE=both COUNTERDIAGONAL_STATEMENTS=false ./generate_contexts.sh
fi
