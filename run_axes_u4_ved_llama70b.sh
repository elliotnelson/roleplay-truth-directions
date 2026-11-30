#!/usr/bin/env bash
# Llama-3.3-70B-Instruct run of the truth-only u4/vED suite: the DiM extraction
# the Qwen u4/vED patching used (experiments/truthonly_seat/dim_llama70b.yaml,
# every other layer L20-L70, truth claims only) and then the same dialog and
# claim patching (experiments/truthonly_seat/axes_u4_ved/*_llama70b.yaml).
#
#   ./run_axes_u4_ved_llama70b.sh PHASES SEAT [--precision bf16|nf4]
#                                 [--layers L1,L2,...] [driver args]
#
#   PHASES  comma-separated, run in this order: dim,patchdialog,patchclaim,jlens
#           ("all" = dim,patchdialog,patchclaim)
#   SEAT    asst | user | both
#           The DiM extraction builds that seat's prompts only (asst ->
#           prompts.role_flip never, user -> only, both -> both = 2x prompts),
#           and the patch steps patch that seat.
#   --precision  bf16 (default; ~141 GB of weights: one H200 / B200) or
#                nf4 (bitsandbytes 4-bit, ~35 GB: one H100/A100 80GB). Applies
#                to the DiM extraction; the patch steps always load the
#                precision the DiM run was extracted with.
#   --layers     layers to PATCH, comma-separated (default 24,28,30,32,36,40).
#                Extraction always covers every other layer L20-L70, so any
#                even layer in that range works; the driver refuses a layer the
#                DiM run did not extract before any patch step starts.
#
# Examples:
#   ./run_axes_u4_ved_llama70b.sh all asst                     # extract, then patch
#   ./run_axes_u4_ved_llama70b.sh patchclaim asst              # later, same folder
#   ./run_axes_u4_ved_llama70b.sh dim,patchdialog user --precision nf4
#   ./run_axes_u4_ved_llama70b.sh all asst --layers 26,30,34,38
#   ./run_axes_u4_ved_llama70b.sh all asst --dry-run --layers 30   # plan only, no GPU
#                                    # (a dry run reads the old 4-bit Llama run,
#                                    # extracted every 5 layers: use 30 or 40)
#
# One run folder per (precision, SEAT), since each holds one DiM run:
#   RUN_DIR      default output/truthonly_seat/llama70b_u4ved_<precision>_<SEAT>
#                (to patch one seat of a SEAT=both extraction, point RUN_DIR at
#                that folder and pass that seat)
#   LAYERS       patched layers, space-separated (same as --layers; the
#                flag wins)
#   DIM_BATCH    DiM model.batch_size override (YAML default 6)
#   PATCH_BATCH  patch generation.batch_size (default 8 under bf16, for
#                headroom beside the weights; the YAML's 12 under nf4)
# Do not run two calls on one folder at once: they share the manifest.
set -euo pipefail
cd "$(dirname "$0")"

if [[ $# -lt 2 ]]; then
    sed -n '2,44p' "$0"; exit 2
fi
phases_arg=$1; seat=$2; shift 2

precision=bf16
rest=()
while [[ $# -gt 0 ]]; do
    case $1 in
        --precision) precision=${2:?--precision needs bf16 or nf4}; shift 2 ;;
        --precision=*) precision=${1#*=}; shift ;;
        --layers) LAYERS=${2:?--layers needs e.g. 26,30,34,38}; shift 2 ;;
        --layers=*) LAYERS=${1#*=}; shift ;;
        *) rest+=("$1"); shift ;;
    esac
done
case $precision in bf16|nf4) ;; *) echo "--precision: bf16|nf4"; exit 2;; esac

[[ $phases_arg == all ]] && phases_arg=dim,patchdialog,patchclaim
IFS=, read -r -a phases <<< "$phases_arg"
for ph in "${phases[@]}"; do
    case $ph in dim|patchdialog|patchclaim|jlens) ;; *)
        echo "phase $ph: dim|patchdialog|patchclaim|jlens (comma-separated) or all"; exit 2;; esac
done
case $seat in
    asst) seats=(asst); role_flip=never ;;
    user) seats=(user); role_flip=only ;;
    both) seats=(asst user); role_flip=both ;;
    *) echo "seat: asst|user|both"; exit 2 ;;
esac

V=experiments/truthonly_seat/axes_u4_ved
RUN_DIR=${RUN_DIR:-output/truthonly_seat/llama70b_u4ved_${precision}_${seat}}
LAYERS=${LAYERS:-24 28 30 32 36 40}
LAYERS=${LAYERS//,/ }
for L in $LAYERS; do
    [[ $L =~ ^[0-9]+$ ]] || { echo "--layers: integers, comma-separated (got '$L')"; exit 2; }
done

extra=()
[[ -n ${DIM_BATCH:-} ]] && extra+=(--dim_set "model.batch_size=$DIM_BATCH")
[[ -z ${PATCH_BATCH:-} && $precision == bf16 ]] && PATCH_BATCH=8
[[ -n ${PATCH_BATCH:-} ]] && extra+=(--patch_set "generation.batch_size=$PATCH_BATCH")

# Fewer fragmentation OOMs with ~8 GiB beside bf16 70B weights.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

# shellcheck disable=SC2086
exec ./run_truthonly_seat.sh --model llama70b --phases "${phases[@]}" --seats "${seats[@]}" \
    --precision "$precision" --dim_role_flip "$role_flip" \
    --patchdialog_yaml $V/patchdialog_llama70b.yaml \
    --patchclaim_yaml  $V/patchclaim_llama70b.yaml \
    --jlens_yaml       $V/jlensdecomp_llama70b.yaml \
    --patchdialog_layers $LAYERS --patchclaim_layers $LAYERS \
    --run_dir "$RUN_DIR" ${extra[@]+"${extra[@]}"} ${rest[@]+"${rest[@]}"}
