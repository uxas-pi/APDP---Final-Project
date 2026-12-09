#!/bin/bash
# Build the cluster's scratch environment from nothing.
#
# RUN THIS ON A LOGIN NODE. Jobs never download anything; this is where the
# venv and the model weights come from.
#
# Run once at the start, and again after any scratch purge. Idempotent: it
# skips whatever is already present. 30-40 minutes, mostly weights.
#
#     bash scripts/provision_cluster.sh
#
# Nothing it builds is precious. If scratch is purged, run it again.

set -euo pipefail

# ----------------------------------------------- fill from config/owner.yaml
SCRATCH_ROOT="<SCRATCH>/glp1r"
HOME_ROOT=$HOME/glp1r-scaling
AGENT_MODEL="<AGENT_MODEL>"        # same for all three of us
JUDGE_MODEL="<JUDGE_MODEL>"        # different family from the agent
PYTHON_MODULE="<PYTHON_MODULE>"
CUDA_MODULE="<CUDA_MODULE>"
# -----------------------------------------------------------------------------

echo "=== provisioning $SCRATCH_ROOT ==="
echo "must run on a login node. current host: $(hostname)"
echo

mkdir -p "$SCRATCH_ROOT"/{models,runs,hf_cache,tool_cache}
export HF_HOME="$SCRATCH_ROOT/hf_cache"

module purge
module load "$PYTHON_MODULE" "$CUDA_MODULE"

if [ -d "$SCRATCH_ROOT/venv" ]; then
    echo "[skip] venv exists"
else
    echo "[1/3] creating venv"
    python -m venv "$SCRATCH_ROOT/venv"
    # shellcheck disable=SC1091
    source "$SCRATCH_ROOT/venv/bin/activate"
    pip install --upgrade pip wheel
    echo "[1/3] installing pinned requirements (the slow part)"
    pip install -r "$HOME_ROOT/requirements.txt"
    deactivate
fi

# shellcheck disable=SC1091
source "$SCRATCH_ROOT/venv/bin/activate"

download_model () {
    local repo="$1" dest="$SCRATCH_ROOT/models/$(basename "$1")"
    if [ -d "$dest" ] && [ -n "$(ls -A "$dest" 2>/dev/null)" ]; then
        echo "[skip] $repo already present"; return
    fi
    echo "downloading $repo -> $dest"
    hf download "$repo" --local-dir "$dest"
}

echo "[2/3] agent model";  download_model "$AGENT_MODEL"
echo "[3/3] judge model";  download_model "$JUDGE_MODEL"

echo
echo "=== verifying ==="
python - <<'PY'
import importlib.util, sys
missing = [m for m in ("torch", "vllm", "yaml", "networkx")
           if not importlib.util.find_spec(m)]
print("FAIL missing:", missing) if missing else print("ok  imports")
sys.exit(1 if missing else 0)
PY

for d in "$SCRATCH_ROOT/models"/*/; do
    n=$(find "$d" -name '*.safetensors' | wc -l)
    echo "ok  $(basename "$d"): $n safetensors, $(du -sh "$d" | cut -f1)"
done

cat <<MSG

=== done ===
  venv:       $SCRATCH_ROOT/venv
  models:     $SCRATCH_ROOT/models
  runs:       $SCRATCH_ROOT/runs
  tool_cache: $SCRATCH_ROOT/tool_cache

Put these in config/experiment.yaml as LOCAL paths, not hub ids:
  model.name:          $SCRATCH_ROOT/models/$(basename "$AGENT_MODEL")
  scoring.judge.model: $SCRATCH_ROOT/models/$(basename "$JUDGE_MODEL")

NOTE: experiment.yaml is a SHARED SET file. Agree the paths with your
teammates and change it by PR, not locally.
MSG
