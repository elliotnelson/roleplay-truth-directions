#!/usr/bin/env bash
# setup_runpod.sh — install roleplay-truth-directions deps on a fresh RunPod pod.
#
# Run this from the repo root after `git clone` and `cd roleplay-truth-directions`:
#   bash scripts/setup_runpod.sh
#
# WHY THIS IS NOT scripts/setup_vast.sh (it used to delegate to it):
#
# setup_vast.sh builds a venv on /workspace because that is the right call on
# Vast.AI, where the root overlay is small, shared with other tenants, and fills
# up mid-install, while /workspace is a local per-instance disk.
#
# On RunPod both halves of that are false, and inverted:
#   - The container disk is yours, local, and big enough for the deps (~3GB).
#   - /workspace is NETWORK storage. With a network volume attached it is
#     MooseFS (`df` shows mfs#...runpod.net:9421). A venv there means ~100k
#     small files written over the network at install time and read over the
#     network at every `import transformers` thereafter.
#
# So here we install into the image's SYSTEM python — the one that already owns
# the CUDA torch — and keep only the big-file, write-once caches on /workspace.
# That deletes three chunks of machinery setup_vast.sh needs and RunPod doesn't:
#
#   1. The base-interpreter probe. No venv to seed, so no hunt for "which python
#      owns the CUDA torch" — we install into that python directly.
#   2. The torchaudio shadowing fix. That bug only exists because a
#      --system-site-packages venv makes the image's torchaudio visible while a
#      different torch sits in the venv. One site-packages => one torch =>
#      nothing to shadow, and no force-reinstall from download.pytorch.org.
#   3. venv creation + PATH juggling + activation in ~/.bashrc.
#
# Trade-off, stated plainly: the install lives on the container disk, so it does
# NOT survive a pod stop/start — you re-run this on each new pod. Because
# UV_CACHE_DIR is on /workspace, that re-run relinks from a warm cache in about
# a minute with no downloads. Model weights (HF_HOME) and the uv cache persist;
# only the installed packages are rebuilt.
#
# If you want a pod that needs no setup at all, bake these deps into a Docker
# image on top of runpod/pytorch and point the RunPod template at it.
#
# Env vars honored:
#   HF_TOKEN  OPENAI_API_KEY  ANTHROPIC_API_KEY  GITHUB_PAT
#       Snapshotted to /workspace/env.sh for later shells (see step 6).
#   INSTALL_VLLM=1
#       Also install vLLM (several GB — off by default; das_beliefs.py falls
#       back to HF generation without it).
#   APT_PACKAGES="nano htop"
#       Extra apt packages, on top of the minimal git+rsync+vim set.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ ! -f requirements.txt ]] || [[ ! -f activations.py ]] || [[ ! -d probes ]]; then
    echo "ERROR: run this from the roleplay-truth-directions repo root." >&2
    exit 1
fi

echo "==> Repo root: $REPO_ROOT"

# Recover template env vars this shell may not have inherited (ssh sessions
# routinely don't) before we snapshot them to /workspace/env.sh in step 6.
# Non-fatal here: none of these are needed to install dependencies.
# shellcheck disable=SC1091
source "$REPO_ROOT/scripts/runpod_env.sh"
_rp_hydrate HF_TOKEN OPENAI_API_KEY ANTHROPIC_API_KEY GITHUB_PAT

# ---- 1. caches on /workspace ------------------------------------------------
# Only /workspace persists across a pod stop/start. We put exactly two things
# there, both big-file and write-once — the workloads network storage is
# actually good at:
#   HF_HOME       model weights (tens of GB; re-downloading these is the one
#                 thing genuinely worth persisting)
#   UV_CACHE_DIR  the wheel cache, so a rebuild on a new pod needs no downloads
# Everything else (site-packages) goes to the fast local container disk.

if [[ ! -d /workspace ]]; then
    echo "ERROR: /workspace not found. Create the pod with a volume mounted at" >&2
    echo "       /workspace (RunPod's default volume mount path)." >&2
    exit 1
fi

mkdir -p /workspace/tmp /workspace/uv-cache /workspace/hf-cache
export TMPDIR=/workspace/tmp
export UV_CACHE_DIR=/workspace/uv-cache
export HF_HOME=/workspace/hf-cache

echo "==> Caches on /workspace: TMPDIR, UV_CACHE_DIR, HF_HOME=$HF_HOME"
df -h /workspace | sed 's/^/    /'

# A venv left on /workspace by an older revision of this script would OUTLIVE
# the pod and still be auto-activated by run.sh / run_experiment.sh, silently
# shadowing the system install we're about to make with a stale, network-backed
# one. Refuse to continue quietly; deleting data on a persistent volume is the
# user's call, so make it explicit.
if [[ -e /workspace/venv ]]; then
    if [[ "${REMOVE_OLD_VENV:-0}" == "1" ]]; then
        echo "==> Removing stale /workspace/venv (REMOVE_OLD_VENV=1)"
        rm -rf /workspace/venv
    else
        echo "ERROR: /workspace/venv exists — left by an older setup revision." >&2
        echo "       run.sh and run_experiment.sh auto-activate it, so it would" >&2
        echo "       shadow this system install with a stale network-backed venv." >&2
        echo "       It holds no data you need (packages only). Remove it with:" >&2
        echo "           REMOVE_OLD_VENV=1 bash scripts/setup_runpod.sh" >&2
        echo "       or delete it yourself: rm -rf /workspace/venv" >&2
        exit 1
    fi
fi

# ---- 2. system packages -----------------------------------------------------
# These live on the CONTAINER disk, so they're lost on a pod stop/start and get
# reinstalled here every run — keep the list minimal. git is needed to clone/pull
# and rsync by fetch_outputs_from_runpod.sh from your laptop. vim is here because
# editing a config or script on the pod is a routine part of a run, and the base
# images ship only `vi` (busybox) or nothing at all — the one editor is worth the
# ~5s install rather than being rediscovered as missing mid-run. Anything else
# (other editors, monitors) is a per-taste addition via APT_PACKAGES:
#   APT_PACKAGES="emacs htop" bash scripts/setup_runpod.sh
# Best-effort: a failure here is not fatal.

MISSING=()
for c in git rsync vim ${APT_PACKAGES:-}; do
    command -v "$c" >/dev/null 2>&1 || MISSING+=("$c")
done
if [[ ${#MISSING[@]} -gt 0 ]]; then
    echo "==> Installing missing system packages: ${MISSING[*]}"
    (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${MISSING[@]}") \
        || echo "    WARNING: apt-get failed; continuing without ${MISSING[*]}" >&2
fi

# ---- 3. python + torch ------------------------------------------------------
# We install into whichever python already owns the image's CUDA torch. On the
# runpod/pytorch images that is plain `python3`; some images instead pre-activate
# a venv at /venv/main, in which case $VIRTUAL_ENV points at the right one.

PYTHON=""
for cand in "${VIRTUAL_ENV:-}/bin/python3" "$(command -v python3 || true)" /venv/main/bin/python3; do
    [[ -n "$cand" && -x "$cand" ]] || continue
    if "$cand" -c 'import torch' >/dev/null 2>&1; then PYTHON="$cand"; break; fi
done
if [[ -z "$PYTHON" ]]; then
    PYTHON="$(command -v python3)"
    echo "==> No python with a pre-installed torch found; will install torch from PyPI."
fi
echo "==> Target interpreter: $PYTHON ($("$PYTHON" --version))"

"$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || {
    echo "ERROR: Python >=3.10 required." >&2
    exit 1
}

TORCH_STATUS="$("$PYTHON" - <<'PY'
try:
    import torch
    ok = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 2)
    print(f"present {torch.__version__} cuda={torch.cuda.is_available()} ok={ok}")
except Exception as e:
    print(f"missing {e}")
PY
)"
echo "==> torch status: $TORCH_STATUS"

# ---- 4. uv ------------------------------------------------------------------
# pip's resolver is slow and downloads serially; uv resolves in seconds and
# parallelizes downloads. Bootstrap it only when absent — on a re-run the pip
# pass costs ~20s and changes nothing.
if ! "$PYTHON" -c 'import uv' >/dev/null 2>&1; then
    echo "==> Bootstrapping uv"
    # --break-system-packages: see PIPI below (Ubuntu 24.04 images are PEP 668).
    "$PYTHON" -m pip install --quiet --break-system-packages uv
fi
# --system: install into the interpreter itself rather than a virtualenv (uv
# requires this to be explicit). --break-system-packages: some base images ship
# a PEP 668 EXTERNALLY-MANAGED marker; the container is disposable, so overriding
# it is the intended behavior here.
PIPI=("$PYTHON" -m uv pip install --system --python "$PYTHON" --break-system-packages)

if [[ "$TORCH_STATUS" != present*"ok=True"* ]]; then
    echo "==> Installing torch>=2.2 from the default index"
    "${PIPI[@]}" "torch>=2.2"
fi

# ---- 5. project dependencies ------------------------------------------------
# Protect the CUDA-matched torch stack from an over-tight transitive pin.
# transformer-lens declares `torchvision<0.23` while the base image ships a newer
# torchvision matched to its torch. pip only WARNED about this; uv's resolver is
# stricter and would act on it, downgrading torchvision — and torch with it.
# transformer-lens doesn't use torchvision for LLM work, so pin the torch family
# to what's installed and let uv resolve everything else around it.
OVERRIDE_FILE="$(mktemp)"
# A function, not a straight-line block: step 5.1 may upgrade torch and then
# needs these regenerated against the new version.
write_torch_overrides() {
    "$PYTHON" - >"$OVERRIDE_FILE" <<'PY'
for mod in ("torch", "torchvision", "torchaudio"):
    try:
        m = __import__(mod)
        # Strip the +cuXXX local segment: uv applies these as overrides and
        # resolves them against PyPI, which hosts no +cuXXX wheels. The bare
        # version (2.4.1) is satisfied by the installed 2.4.1+cu124 under
        # PEP 440, so the CUDA build is preserved and the pin still holds.
        print(f"{mod}=={m.__version__.split('+')[0]}")
    except Exception:
        pass
PY
    echo "==> torch-family overrides (prevents downgrade from transformer-lens):"
    sed 's/^/    /' "$OVERRIDE_FILE"
}
write_torch_overrides

echo "==> Installing requirements.txt + ipykernel"
"${PIPI[@]}" --override "$OVERRIDE_FILE" -r requirements.txt ipykernel

# ---- 5.1. transformers v5 (opt-in) ------------------------------------------
# requirements.txt pins transformers<5 (see the comment there). transformers v4
# cannot load the `qwen3_5` architecture (Qwen3.5 and later) at all, so opt in
# with:
#     TRANSFORMERS_V5=1 bash scripts/setup_runpod.sh
# This upgrades transformer-lens in lockstep — TL 3.x is the first release that
# supports transformers v5, and TL 2.x would otherwise hold transformers back.
# NOTE: the TL backend (backend="tl") has not been re-verified against TL 3;
# the HF backend (backend="hf") never imports transformer_lens.
#
# transformers v5 also requires torch>=2.5, and it does NOT fail loudly when
# that is unmet — it prints
#     Disabling PyTorch because PyTorch >= 2.5 is required but found 2.4.1+cu124
# and carries on with a torch-less install, so the failure surfaces much later
# as "AutoModelForCausalLM requires the PyTorch library but it was not found".
# Images pinned to an older torch (RunPod's cu124 pytorch templates ship 2.4.1)
# therefore need torch upgraded FIRST — and the torch-family overrides above
# would otherwise pin it right back to the version that cannot work.
if [[ "${TRANSFORMERS_V5:-0}" == "1" ]]; then
    TORCH_OK_V5="$("$PYTHON" - <<'PYTORCHCHK'
try:
    import torch
    v = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    print(int(v >= (2, 5)))
except Exception:
    print(0)
PYTORCHCHK
)"
    if [[ "$TORCH_OK_V5" != "1" ]]; then
        # Stay on the image's CUDA flavor (same toolkit, same driver
        # requirement) and take the newest torch published for it: 2.6.0 is the
        # last cu124 release. The family moves together or the compiled
        # extensions break with `undefined symbol: torch_library_impl`.
        TORCH_CU_TAG="$("$PYTHON" -c 'import torch; v=torch.__version__; print(v.split("+")[1] if "+" in v else "")')"
        if [[ -n "$TORCH_CU_TAG" ]]; then
            V5_INDEX=(--index-url "https://download.pytorch.org/whl/${TORCH_CU_TAG}")
        else
            V5_INDEX=()
        fi
        echo "==> transformers v5 needs torch>=2.5; upgrading the torch family (${TORCH_CU_TAG:-default index})"
        echo "    This REPLACES the image's torch on the container disk. Undo by"
        echo "    re-running this script without TRANSFORMERS_V5=1."
        set +e
        "${PIPI[@]}" "torch==${TORCH_V5_TARGET:-2.6.0}" \
            "torchvision==${TORCHVISION_V5_TARGET:-0.21.0}" \
            "torchaudio==${TORCHAUDIO_V5_TARGET:-2.6.0}" "${V5_INDEX[@]}"
        TORCH_UPGRADE_RC=$?
        if [[ $TORCH_UPGRADE_RC -ne 0 ]]; then
            echo "    Family install failed; retrying torch alone." >&2
            "${PIPI[@]}" "torch==${TORCH_V5_TARGET:-2.6.0}" "${V5_INDEX[@]}"
            TORCH_UPGRADE_RC=$?
        fi
        set -e
        if [[ $TORCH_UPGRADE_RC -ne 0 ]]; then
            echo "ERROR: could not install torch>=2.5 for ${TORCH_CU_TAG:-the default index}." >&2
            echo "       Skipping the transformers v5 upgrade rather than leaving you a" >&2
            echo "       v5 with PyTorch disabled. Options: use a template with" >&2
            echo "       torch>=2.5, or name different targets, e.g." >&2
            echo "         TORCH_V5_TARGET=2.7.1 TORCHVISION_V5_TARGET=0.22.1 \\" >&2
            echo "         TORCHAUDIO_V5_TARGET=2.7.1 TRANSFORMERS_V5=1 bash scripts/setup_runpod.sh" >&2
            TRANSFORMERS_V5=0
        else
            # The overrides were written from the OLD torch; regenerate them so
            # the resolve below cannot pull torch back down.
            write_torch_overrides
        fi
    fi
fi
if [[ "${TRANSFORMERS_V5:-0}" == "1" ]]; then
    echo "==> Upgrading to the transformers v5 stack (TRANSFORMERS_V5=1)"
    "${PIPI[@]}" --override "$OVERRIDE_FILE" "transformers>=5.4" "transformer-lens>=3.6"
    # v5 disables its torch backend silently; catch it here, not at model load.
    "$PYTHON" - <<'PYV5CHK' || echo "    WARNING: transformers cannot use torch (see above)." >&2
import sys
import torch, transformers
from transformers.utils import is_torch_available

print(f"    transformers {transformers.__version__} / torch {torch.__version__}")
if not is_torch_available():
    print("    FAIL transformers has PyTorch DISABLED (torch too old for v5)",
          file=sys.stderr)
    sys.exit(1)
PYV5CHK
else
    echo "==> transformers pinned <5 (set TRANSFORMERS_V5=1 for Qwen3.5+ / qwen3_5 models)"
fi
rm -f "$OVERRIDE_FILE"

"$PYTHON" -m ipykernel install --name=env_persona_beliefs \
    --display-name "Python (env_persona_beliefs)" >/dev/null 2>&1 \
    || echo "    (ipykernel registration skipped)"

# ---- 5.5. vLLM (opt-in) -----------------------------------------------------
# das_beliefs.sh (USE_VLLM=1) generates baselines with vLLM — faster than HF
# model.generate. It is also by far the largest install here: vLLM plus its deps
# (xformers, flashinfer, ray, cuda-python, ...) run to several GB and dominate
# setup time, and most runs never touch it. Hence opt-in:
#     INSTALL_VLLM=1 bash scripts/setup_runpod.sh
# (or set INSTALL_VLLM=1 in the RunPod template's environment variables).
if [[ "${INSTALL_VLLM:-0}" == "1" ]]; then
    echo "==> Installing vLLM (best-effort)"
    # Constrain torch to the installed PUBLIC version so vLLM's resolver can't
    # swap the CUDA-matched build. Deliberately NO unconstrained retry: if no
    # vLLM matches this torch, we leave torch intact and fall back to HF.
    TORCH_VER_PUB="$("$PYTHON" -c 'import torch; print(torch.__version__.split("+")[0])')"
    CONSTRAINTS_FILE="$(mktemp)"
    printf 'torch==%s\ntorchaudio==%s\n' "$TORCH_VER_PUB" "$TORCH_VER_PUB" > "$CONSTRAINTS_FILE"
    set +e
    "${PIPI[@]}" vllm --constraint "$CONSTRAINTS_FILE"
    VLLM_RC=$?
    set -e
    rm -f "$CONSTRAINTS_FILE"
    if [[ $VLLM_RC -ne 0 ]]; then
        echo "    WARNING: vLLM install failed (likely no build compatible with" >&2
        echo "    torch $TORCH_VER_PUB). torch left untouched; das_beliefs.sh will" >&2
        echo "    fall back to HF generation (set USE_VLLM=0 to silence it)." >&2
    fi
else
    echo "==> Skipping vLLM (set INSTALL_VLLM=1 to install it; das_beliefs.py"
    echo "    falls back to HF generation, or set USE_VLLM=0 to silence its warning)"
fi

# ---- 6. persist environment for later shells --------------------------------
# RunPod template env vars reach the container's start process, but a later
# `ssh` session may not inherit them. Snapshot what we need onto the persistent
# volume and source it from ~/.bashrc. No venv activation line any more — the
# deps are in the system python, which is already on PATH.

ENV_FILE=/workspace/env.sh
{
    echo "# Written by scripts/setup_runpod.sh — roleplay-truth-directions environment."
    echo "export TMPDIR=/workspace/tmp"
    echo "export UV_CACHE_DIR=/workspace/uv-cache"
    echo "export HF_HOME=/workspace/hf-cache"
    for v in HF_TOKEN OPENAI_API_KEY ANTHROPIC_API_KEY GITHUB_PAT; do
        # if/fi, not `[[ ]] &&`: a false test on the last iteration would make
        # the loop (and this redirected group) exit non-zero under `set -e`.
        if [[ -n "${!v:-}" ]]; then printf 'export %s=%q\n' "$v" "${!v}"; fi
    done
} > "$ENV_FILE"
chmod 600 "$ENV_FILE"   # contains API keys
echo "==> Wrote $ENV_FILE (mode 600 — it holds your API keys)"

BASHRC="${HOME}/.bashrc"
MARKER="# >>> roleplay-truth-directions runpod env >>>"
if ! { [[ -f "$BASHRC" ]] && grep -qF "$MARKER" "$BASHRC"; }; then
    cat >> "$BASHRC" <<EOF

$MARKER
[ -f /workspace/env.sh ] && source /workspace/env.sh
# <<< roleplay-truth-directions runpod env <<<
EOF
    echo "    sourced from $BASHRC"
fi

# ---- 7. verification --------------------------------------------------------
echo "==> Verifying install"
"$PYTHON" - <<'PY'
import importlib, sys
for m in ("torch", "transformers", "transformer_lens", "datasets", "sklearn",
          "numpy", "tqdm", "yaml", "peft"):
    try:
        importlib.import_module(m)
        print(f"    ok   {m}")
    except Exception as e:
        print(f"    FAIL {m}: {type(e).__name__}: {e}", file=sys.stderr)
import torch
print(f"    torch {torch.__version__} from {torch.__file__}")
print(f"    cuda available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"    device: {torch.cuda.get_device_name(0)}")
else:
    print("    WARNING: CUDA not available — runs would fall back to CPU.",
          file=sys.stderr)
PY

cat <<'EOF'

==> RunPod setup done.

Notes:
  - Deps are in the system python on the CONTAINER disk: fast to import, but
    gone after a pod stop/start. Re-run this script on a new pod; the uv cache
    on /workspace makes that a fast relink with no downloads.
  - HF weights persist in /workspace/hf-cache. Only /workspace survives.
  - New shells pick up the keys via /workspace/env.sh (sourced from ~/.bashrc).
    For a non-interactive ssh command, source it explicitly:
      ssh ... 'source /workspace/env.sh && cd /workspace/roleplay-truth-directions && bash reproduce/minimal_qwen.sh'
  - Pull results back with:
      rsync -a -e "ssh -p <PORT>" root@<POD_IP>:/workspace/roleplay-truth-directions/output/ output/
EOF
