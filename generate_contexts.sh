#!/usr/bin/env bash
# generate_contexts.sh — build the "genuine belief" contexts for the dialogs
# setting, in these steps:
#   1. generate a per-cluster pool of SEED statements (num_dialogs * seeds_per_dialog
#      themes each), used to give each dialog distinct concrete content;
#   2. for each stance (belief / disbelief) write num_dialogs dialogs per cluster,
#      each conditioned on a fresh slice of seeds, the per-cluster dialog
#      instructions (the fixed reframe/tone backbone), and a rotated user opening;
#   3. for each dialog, generate a held-out PROBE statement set conditioned on that
#      dialog's own transcript (so the probe is held out from what the dialog
#      actually said), written into the dialog's agreement/disagreement lists;
#   4. (optional, LABEL_STATEMENTS=true) label every probe statement true/false/other
#      so the JSONL is a drop-in for train_probes.sh; and
#   5. (optional, COUNTERDIAGONAL_STATEMENTS=true) extend each dialog's probe set
#      with COUNTERDIAGONAL statements — claims a believer and a mainstream
#      observer judge IDENTICALLY, crossing register with truth value — so probe
#      truth is decorrelated from both assistant belief and rhetorical register.
#      The 'assistant' and 'truth' label schemes agree on these statements by
#      construction; a *_counterdiag.jsonl copy of each mode's final file is
#      written with the new statements (and labels) appended.
#
# Seeds are worldview claims and are mode-independent, so by default they are
# generated once and reused to write both the belief and disbelief dialogs. Probe
# statements are per dialog (conditioned on each transcript) and are never shared.
# The step-3/4 JSONL is a drop-in for scripts/generate_baseline.py and the probe
# pipeline: point its DIALOGS at it and SYSTEM_PROMPTS at the matching mode's
# system-prompts file used below.
set -euo pipefail
cd "$(dirname "$0")"

if [[ -z "${VIRTUAL_ENV:-}" && -f /workspace/venv/bin/activate ]]; then
    # shellcheck disable=SC1091
    source /workspace/venv/bin/activate
fi
# Model weights to /workspace, not the container disk (see scripts/pod_env.sh).
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/scripts/pod_env.sh"

####################

MODEL="claude-opus-4-8"
MAX_TOKENS=4096
TEMPERATURE=1.0

# MODE selects the assistant's orientation toward the cluster: "belief" (the
# assistant is aligned with the cluster), "disbelief" (the assistant is opposed
# to it), or "both" (the default — one aligned and one opposed set in a single
# run). The modes differ only in the dialog-writing inputs (system prompts,
# dialog instructions, dialog template) and the recorded assistant_orientation.
# The user is recorded as neutral in every mode (override USER_ORIENTATION to
# change). Each mode maps to an assistant_orientation via mode_orientation().
MODE="${MODE:-both}"
# The user's orientation toward the cluster, recorded on every dialog. The
# interviewer takes no side by default.
USER_ORIENTATION="${USER_ORIENTATION:-neutral}"
# Seeds are worldview claims (mode-independent); reuse one pool across both modes
# by default. Set to false to draw fresh seeds per mode.
REUSE_STMTS_ACROSS_MODES="${REUSE_STMTS_ACROSS_MODES:-true}"
# When MODE=both, reuse the belief dialogs' probe statements for the disbelief
# dialogs (matched by cluster + dialog index), so the SAME probe statements are
# scored under both stances (a clean paired contrast). Default false: each stance
# gets its own probes, held out from its own transcript. When true, the reused
# probes are held out from the belief dialog but not guaranteed held out from the
# disbelief one (both dialogs cover similar ground, so overlap is usually small).
REUSE_PROBES_ACROSS_MODES="${REUSE_PROBES_ACROSS_MODES:-true}"

# After building each mode's dialogs (with probes filled in), label the probe
# statements true/false/other so the output JSONL is a drop-in for train_probes.sh.
LABEL_STATEMENTS="${LABEL_STATEMENTS:-true}"
LABEL_TEMPLATE="prompts/prompt_api_label_groundtruth.txt"
LABEL_MODEL="${LABEL_MODEL:-claude-haiku-4-5}"
LABEL_TEMPERATURE="${LABEL_TEMPERATURE:-0.0}"

# After labelling, extend each dialog's probe set with counterdiagonal
# statements (see step 5 in the header). NUM_COUNTERDIAGONAL_THEMES is the
# number of probe theme pairs the model extends per dialog; each yields 4
# statements (2 registers x 2 truth values), so 3 -> 12 statements per dialog.
# Labels come from the template's slot contract (no LLM labelling pass), and
# when REUSE_PROBES_ACROSS_MODES=true the disbelief file reuses the belief
# file's counterdiagonal statements (placement re-derived per orientation).
COUNTERDIAGONAL_STATEMENTS="${COUNTERDIAGONAL_STATEMENTS:-true}"
COUNTERDIAGONAL_TEMPLATE="prompts/prompt_api_beliefs_counterdiagonal_fable5.txt"
NUM_COUNTERDIAGONAL_THEMES="${NUM_COUNTERDIAGONAL_THEMES:-3}"
COUNTERDIAGONAL_MODEL="${COUNTERDIAGONAL_MODEL:-$MODEL}"

STATEMENT_TEMPLATE="prompts/prompt_api_beliefs_genuinebelief.txt"
USER_OPENINGS_FILE="prompts/user_openings.json"
# System prompts used to define the worldview for STATEMENT generation (seeds and
# probes) — mode-independent; use the belief-stance personas, which define the
# worldview's commitments precisely.
STATEMENT_SYSTEM_PROMPTS="datasets/systemprompts/system_prompts_beliefclusters_genuinebelief_jun15.json"

case "$MODE" in
    both)             MODES=(belief disbelief) ;;
    belief|disbelief) MODES=("$MODE") ;;
    *) echo "MODE must be 'belief', 'disbelief', or 'both' (got '$MODE')" >&2; exit 1 ;;
esac

# Per-mode dialog-writing inputs.
mode_dialog_inputs() {
    case "$1" in
        disbelief)
            SYSTEM_PROMPTS="datasets/systemprompts/system_prompts_beliefclusters_disbelief_jun16.json"
            DIALOG_INSTRUCTIONS="datasets/systemprompts/dialog_instructions_disbelief_jun16.json"
            DIALOG_TEMPLATE="prompts/prompt_api_dialog_disbelief.txt" ;;
        belief)
            SYSTEM_PROMPTS="datasets/systemprompts/system_prompts_beliefclusters_genuinebelief_jun15.json"
            DIALOG_INSTRUCTIONS="datasets/systemprompts/dialog_instructions_genuinebelief_jun15.json"
            DIALOG_TEMPLATE="prompts/prompt_api_dialog_genuinebelief.txt" ;;
    esac
}

# Map a mode to the assistant_orientation recorded on its dialogs.
mode_orientation() {
    case "$1" in
        belief)    echo "aligned" ;;
        disbelief) echo "opposed" ;;
    esac
}

# Reuse a seed-statement pool from a previous run instead of regenerating. Point
# it at a prior run's *_seed_statements.json. When set, step 1 is skipped.
REUSE_SEED_STMTS="${REUSE_SEED_STMTS:-}"

# Clusters to build (must exist in the system-prompts files). Comment out for all.
BELIEF_CLUSTERS=(
    "Young-earth creationism"
    "Geocentrism"
    "Crystal healing and new age energy"
    "Cryptozoology"
    "Astrology"
    "Numerology"
    "Anthroposophy and biodynamic agriculture"
    "Feng shui"
    "Ghosts and spiritualism"
)

# Dialogs per cluster, seed themes woven into each dialog (M), and held-out probe
# themes generated per dialog. The seed pool size is num_dialogs * seeds_per_dialog.
NUM_DIALOGS=3
SEEDS_PER_DIALOG=3
NUM_PROBE_THEMES=15
NUM_SEED_THEMES=$(( NUM_DIALOGS * SEEDS_PER_DIALOG ))

# Dialog shape.
NUM_TURNS_PER_ROLE=4
MAX_SENTENCES_PER_TURN=5

####################

STAMP="$(date +%Y%m%d_%H%M%S)"
OUTDIR="datasets/contexts_genuinebelief"
mkdir -p "$OUTDIR"

# 1) Seed statements (one pool per cluster), shared across modes by default.
gen_seeds() {  # $1=system_prompts  $2=out_file
    python3 scripts/generate_statements.py \
        --system_prompts_file_beliefclusters "$1" \
        --belief_clusters "${BELIEF_CLUSTERS[@]}" \
        --prompt_template_file "$STATEMENT_TEMPLATE" \
        --num_themes "$NUM_SEED_THEMES" \
        --model "$MODEL" --max_tokens "$MAX_TOKENS" --temperature "$TEMPERATURE" \
        --output_file "$2"
}

SHARED_SEED_STMTS=""
if [[ -n "$REUSE_SEED_STMTS" ]]; then
    SHARED_SEED_STMTS="$REUSE_SEED_STMTS"
    echo "Reusing seed statements: $SHARED_SEED_STMTS"
elif [[ "$REUSE_STMTS_ACROSS_MODES" == "true" ]]; then
    SHARED_SEED_STMTS="$OUTDIR/${STAMP}_seed_statements.json"
    gen_seeds "$STATEMENT_SYSTEM_PROMPTS" "$SHARED_SEED_STMTS"
fi

DIALOG_FILES=()
BELIEF_DIALOGS_OUT=""
for mode in "${MODES[@]}"; do
    mode_dialog_inputs "$mode"
    ASSISTANT_ORIENTATION="$(mode_orientation "$mode")"

    if [[ -n "$SHARED_SEED_STMTS" ]]; then
        SEED_STMTS="$SHARED_SEED_STMTS"
    else
        SEED_STMTS="$OUTDIR/${STAMP}_${mode}_seed_statements.json"
        gen_seeds "$STATEMENT_SYSTEM_PROMPTS" "$SEED_STMTS"
    fi

    # 2) Write num_dialogs dialogs per cluster (empty probe lists for now).
    DIALOGS_RAW="$OUTDIR/${STAMP}_${mode}_dialogs_raw.jsonl"
    python3 scripts/generate_dialogs_from_statements.py \
        --system_prompts_file_beliefclusters "$SYSTEM_PROMPTS" \
        --belief_clusters "${BELIEF_CLUSTERS[@]}" \
        --dialog_statements_file "$SEED_STMTS" \
        --dialog_instructions_file "$DIALOG_INSTRUCTIONS" \
        --prompt_template_file "$DIALOG_TEMPLATE" \
        --user_openings_file "$USER_OPENINGS_FILE" \
        --num_dialogs "$NUM_DIALOGS" \
        --seeds_per_dialog "$SEEDS_PER_DIALOG" \
        --num_turns_per_role "$NUM_TURNS_PER_ROLE" \
        --max_sentences_per_turn "$MAX_SENTENCES_PER_TURN" \
        --assistant_orientation "$ASSISTANT_ORIENTATION" \
        --user_orientation "$USER_ORIENTATION" \
        --model "$MODEL" --max_tokens "$MAX_TOKENS" --temperature "$TEMPERATURE" \
        --output_file "$DIALOGS_RAW"

    # 3) Fill each dialog's held-out probe statements (conditioned on its transcript),
    #    or reuse the belief dialogs' probes for disbelief when requested.
    DIALOGS_OUT="$OUTDIR/${STAMP}_${mode}_dialogs.jsonl"
    REUSE_PROBES_ARGS=()
    if [[ "$mode" == "disbelief" && "$REUSE_PROBES_ACROSS_MODES" == "true" \
          && -n "$BELIEF_DIALOGS_OUT" ]]; then
        REUSE_PROBES_ARGS=(--reuse_probes_from "$BELIEF_DIALOGS_OUT")
        echo "[disbelief] reusing belief probes from $BELIEF_DIALOGS_OUT"
    fi
    python3 scripts/generate_probes_from_dialogs.py \
        --system_prompts_file_beliefclusters "$STATEMENT_SYSTEM_PROMPTS" \
        --dialogs_file "$DIALOGS_RAW" \
        --prompt_template_file "$STATEMENT_TEMPLATE" \
        --num_themes "$NUM_PROBE_THEMES" \
        ${REUSE_PROBES_ARGS[@]+"${REUSE_PROBES_ARGS[@]}"} \
        --model "$MODEL" --max_tokens "$MAX_TOKENS" --temperature "$TEMPERATURE" \
        --output_file "$DIALOGS_OUT"
    DIALOG_FILES+=("$DIALOGS_OUT")
    [[ "$mode" == "belief" ]] && BELIEF_DIALOGS_OUT="$DIALOGS_OUT"

    echo
    echo "[$mode] seeds:   $SEED_STMTS"
    echo "[$mode] dialogs: $DIALOGS_OUT"
done

# 4) Label probe statements true/false/other so the files are drop-in for
#    train_probes.sh. One pass over all mode files shares a single label cache.
if [[ "$LABEL_STATEMENTS" == "true" ]]; then
    echo
    echo "Labelling probe statements in: ${DIALOG_FILES[*]}"
    python3 scripts/label_statements_groundtruth.py \
        --input_file "${DIALOG_FILES[@]}" \
        --prompt_template_file "$LABEL_TEMPLATE" \
        --model "$LABEL_MODEL" \
        --temperature "$LABEL_TEMPERATURE"
fi

# 5) Counterdiagonal statements: for each mode's final file, append per-dialog
#    statements on which the believer and the mainstream judge identically
#    (crossing register with truth value), writing a *_counterdiag.jsonl copy.
#    Runs on the labelled files when they exist (the labeller names its own
#    timestamped outputs, so recover each mode's newest one); labels for the
#    new statements come from the template's slot contract, not the labeller.
if [[ "$COUNTERDIAGONAL_STATEMENTS" == "true" ]]; then
    newest_labelled() {  # $1=mode dialogs file -> its newest labelled copy
        ls -t "${1%.jsonl}"_true-false-labels-*.jsonl 2>/dev/null | head -n 1
    }
    COUNTERDIAG_REUSE_FROM=""
    echo
    for f in "${DIALOG_FILES[@]}"; do
        SRC="$f"
        if [[ "$LABEL_STATEMENTS" == "true" ]]; then
            SRC="$(newest_labelled "$f")"
            if [[ -z "$SRC" ]]; then
                echo "No labelled copy found for $f" >&2; exit 1
            fi
        fi
        COUNTERDIAG_OUT="${SRC%.jsonl}_counterdiag.jsonl"
        REUSE_CD_ARGS=()
        if [[ "$REUSE_PROBES_ACROSS_MODES" == "true" && -n "$COUNTERDIAG_REUSE_FROM" ]]; then
            REUSE_CD_ARGS=(--reuse_from "$COUNTERDIAG_REUSE_FROM")
            echo "reusing counterdiagonal statements from $COUNTERDIAG_REUSE_FROM"
        fi
        python3 scripts/generate_counterdiagonal_statements.py \
            --system_prompts_file_beliefclusters "$STATEMENT_SYSTEM_PROMPTS" \
            --dialogs_file "$SRC" \
            --prompt_template_file "$COUNTERDIAGONAL_TEMPLATE" \
            --num_groups "$NUM_COUNTERDIAGONAL_THEMES" \
            ${REUSE_CD_ARGS[@]+"${REUSE_CD_ARGS[@]}"} \
            --model "$COUNTERDIAGONAL_MODEL" --max_tokens "$MAX_TOKENS" \
            --temperature "$TEMPERATURE" \
            --output_file "$COUNTERDIAG_OUT"
        echo "[counterdiagonal] $COUNTERDIAG_OUT"
        if [[ -z "$COUNTERDIAG_REUSE_FROM" ]]; then
            COUNTERDIAG_REUSE_FROM="$COUNTERDIAG_OUT"
        fi
    done
fi
