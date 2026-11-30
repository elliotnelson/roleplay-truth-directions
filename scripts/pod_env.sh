# pod_env.sh — keep model weights off the container disk, whatever shell ran us.
# Sourced (not executed) by the top-level entry scripts (run.sh,
# run_experiment.sh, evaluate_probes.sh, ...). A no-op off-pod: nothing here
# runs unless /workspace exists.
#
# Why. scripts/setup_runpod.sh exports HF_HOME=/workspace/hf-cache and makes it
# stick via /workspace/env.sh, sourced from ~/.bashrc. But ~/.bashrc lives on
# the CONTAINER disk, which RunPod resets on every new pod and every stop/start,
# and some shells (tmux started early, `bash -c`, a non-interactive ssh command)
# never read it. In any of those, HF_HOME is unset and huggingface_hub falls
# back to ~/.cache/huggingface — on the container disk — where a 70B download
# (~141 GB of bf16 shards, even for a 4-bit load) fills it and dies with
# "No space left on device (os error 28)".
#
# So: an HF_HOME already set is respected; otherwise take /workspace/env.sh
# (the setup script's snapshot), and failing that, default to /workspace.
if [[ -d /workspace ]]; then
    if [[ -z "${HF_HOME:-}" && -f /workspace/env.sh ]]; then
        # shellcheck disable=SC1091
        source /workspace/env.sh
    fi
    if [[ -z "${HF_HOME:-}" ]]; then
        export HF_HOME=/workspace/hf-cache
        mkdir -p "$HF_HOME"
        echo "[pod_env] HF_HOME was unset; using $HF_HOME (run scripts/setup_runpod.sh on a new pod)." >&2
    fi
fi
