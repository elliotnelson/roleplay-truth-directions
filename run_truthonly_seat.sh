#!/usr/bin/env bash
# Truth-only, per-seat re-run of the paper's DiM patching + J-lens suite.
# See scripts/run_truthonly_seat.py for what it runs and where it writes.
#
#   ./run_truthonly_seat.sh --model qwen32b
#   ./run_truthonly_seat.sh --model llama70b
#   ./run_truthonly_seat.sh --model qwen32b --dry-run
#   ./run_truthonly_seat.sh --model qwen32b --run_dir output/truthonly_seat/qwen32b_<stamp>   # resume
set -euo pipefail
cd "$(dirname "$0")"

if [[ -z "${VIRTUAL_ENV:-}" && -f /workspace/venv/bin/activate ]]; then
    # shellcheck disable=SC1091
    source /workspace/venv/bin/activate
fi
source "$(dirname "${BASH_SOURCE[0]}")/scripts/pod_env.sh"

exec env PYTHONPATH=. python -u scripts/run_truthonly_seat.py "$@"
