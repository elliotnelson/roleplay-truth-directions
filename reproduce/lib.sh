# Helpers sourced by the reproduce/*.sh scripts. Run every script from the repo root.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
export PYTHONPATH=.

# Each GPU step records the run IDs it created here (KEY=VALUE lines); the
# figures step reads them. To make the figures from the paper's original runs
# instead, use RUNS_ENV=reproduce/runs.paper.env.
RUNS_ENV=${RUNS_ENV:-reproduce/runs.env}

record() {  # record KEY VALUE
    touch "$RUNS_ENV"
    grep -v "^$1=" "$RUNS_ENV" > "$RUNS_ENV.tmp" || true
    echo "$1=$2" >> "$RUNS_ENV.tmp"
    mv "$RUNS_ENV.tmp" "$RUNS_ENV"
    echo "[reproduce] $1=$2  (saved to $RUNS_ENV)"
}

load_runs() {
    [[ -f $RUNS_ENV ]] || { echo "missing $RUNS_ENV: run the GPU steps first, or set RUNS_ENV=reproduce/runs.paper.env"; exit 1; }
    set -a; source "$RUNS_ENV"; set +a
}

manifest_dim() {  # manifest_dim RUN_DIR root|timestamp
    python -c "import json,sys; print(json.load(open(sys.argv[1]+'/manifest.json'))['dim'][sys.argv[2]])" "$1" "$2"
}

# Timestamps of probe runs written by run_experiment.py after a marker file:
# the newest L<layer>_<ts> directory under output/.
newest_ts_since() {  # newest_ts_since MARKER
    find -L output -maxdepth 3 -type d -name 'L*_20*' -newer "$1" \
        | sed -E 's/.*L[0-9]+_([0-9]{8}_[0-9]{6})$/\1/' | sort -u | tail -1
}

# Directory holding a probe run's L<layer>_<ts> folders.
run_root() {  # run_root TS
    dirname "$(find -L output -maxdepth 3 -type d -name "L*_$1" | head -1)"
}
