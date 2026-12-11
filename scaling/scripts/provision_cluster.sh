#!/bin/bash
# Build the cluster's scratch environment from nothing.
#
# RUN THIS ON A COMPUTE NODE, through scripts/filled/provision.sbatch. NOT on
# a login node: the Explorer login nodes forbid heavy work, and this installs
# ~170 packages and downloads ~100 GB. Sweep jobs never download anything;
# this is where the venv and the model weights come from.
#
# THIS IS A TEMPLATE. Do not run it directly. From ~/glp1r-scaling:
#     python3 scripts/fill_cluster_scripts.py
#     sbatch scripts/filled/provision.sbatch
# The filler writes your scratch path and modules in from config/owner.yaml.
#
# Run once at the start, and again after any scratch purge. Idempotent: the
# venv is kept if present, and `hf download` skips files it already has.
# About 30-60 minutes the first time, mostly the ~100 GB of weights.
#
# The judge (Gemma) is a GATED repo: accept its licence on huggingface.co and
# log in (`hf auth login`, a light command, fine on a login node once the venv
# exists). The agent (Mistral) is not gated, so its download goes first.
#
# Nothing it builds is precious. If scratch is purged, run it again.

set -euo pipefail

# ------------------------------------- filled from config/owner.yaml
SCRATCH_ROOT="<SCRATCH>"
HOME_ROOT="<HOME_ROOT>"
PYTHON_MODULE="<PYTHON_MODULE>"
CUDA_MODULE="<CUDA_MODULE>"
# yes only for whoever judges (owner.yaml: runs_judge). Everyone else needs
# only the agent model: no 55 GB judge download and no Hugging Face login.
DOWNLOAD_JUDGE="<DOWNLOAD_JUDGE>"

# ------------------------------------- the same for all three of us
# Pinned revisions, so "the same model" means the same files for everyone
# (TEAM_PROPOSAL_model_names.md; read from the Hugging Face API 2026-12-09).
AGENT_REPO="mistralai/Mistral-Small-3.2-24B-Instruct-2506"
AGENT_REVISION="95a6d26c4bfb886c58daf9d3f7332c857cb27b43"
AGENT_DIR="$SCRATCH_ROOT/models/Mistral-Small-3.2-24B-Instruct-2506"
# The repo holds the weights twice (Mistral format and Hugging Face shards,
# 96 GB). vLLM serves it in Mistral format, so only those files are fetched:
# 48 GB instead of 96.
AGENT_FILES=(consolidated.safetensors params.json tekken.json SYSTEM_PROMPT.txt
             config.json generation_config.json README.md)

JUDGE_REPO="google/gemma-3-27b-it"
JUDGE_REVISION="005ad3404e59d6023443cb575daa05336842228a"
JUDGE_DIR="$SCRATCH_ROOT/models/gemma-3-27b-it"
# -----------------------------------------------------------------------------

echo "=== provisioning $SCRATCH_ROOT ==="
echo "running on $(hostname) (must be a compute node, via provision.sbatch, never a login node)"
echo

mkdir -p "$SCRATCH_ROOT"/{models,runs,hf_cache,tool_cache,llm_cache}
export HF_HOME="$SCRATCH_ROOT/hf_cache"

# KEEP THE WEB PROXY ACROSS `module purge`. On Explorer the proxy
# (http_proxy / https_proxy) is set by a module loaded at login, so `module
# purge` deletes it, and then pip and hf cannot reach the internet at all:
# the first provisioning job died this way, every pypi.org connection timing
# out (checked 2026-12-09). Save every *_proxy variable, purge, load, restore.
SAVED_PROXY=$(env | grep -iE '^(http|https|ftp|no|all)_proxy=' || true)
module purge
module load "$PYTHON_MODULE" "$CUDA_MODULE"
while IFS= read -r kv; do
    # (an `if`, not `[ ] && export`: under set -e a false test as the loop's
    # last command could end the script when no proxy is set)
    if [ -n "$kv" ]; then export "$kv"; fi
done <<< "$SAVED_PROXY"
if [ -z "${https_proxy:-}${HTTPS_PROXY:-}" ]; then
    echo "WARNING: no https_proxy set; downloads will fail if this node needs a proxy"
fi

# ---------------------------------------------------------------- 1. venv
# A venv counts as built only when its marker file exists, written as the very
# last step of a successful install. A job killed mid-install (time limit,
# node failure) leaves a venv WITHOUT the marker, and the next run rebuilds it
# instead of keeping a half-installed environment.
VENV="$SCRATCH_ROOT/venv"
DONE="$VENV/.provisioned"
venv_works() {
    "$VENV/bin/python" -c "import vllm, torch, openai, yaml, networkx, mistral_common" > /dev/null 2>&1 \
        && "$VENV/bin/python" -m pip check > /dev/null 2>&1
}

if [ -f "$DONE" ]; then
    echo "[1/4] venv complete (built $(cat "$DONE")), kept"
elif [ -d "$VENV" ] && venv_works; then
    # Built by an earlier version of this script, which wrote no marker, and
    # every key import works with no missing dependencies: keep it.
    echo "[1/4] venv exists, imports work and pip check passes; marking it complete"
    date -u +%Y-%m-%dT%H:%M:%SZ > "$DONE"
else
    if [ -d "$VENV" ]; then
        echo "[1/4] found an INCOMPLETE venv (an earlier install was interrupted); rebuilding it"
        rm -rf "$VENV"
    fi
    echo "[1/4] creating venv with $(python --version)"
    python -m venv "$VENV"
    # shellcheck disable=SC1091
    source "$VENV/bin/activate"
    pip install --upgrade pip wheel
    if [ -f "$HOME_ROOT/requirements.lock" ]; then
        # A teammate already provisioned: install their exact environment.
        echo "[1/4] installing the team's requirements.lock (the slow part)"
        pip install -r "$HOME_ROOT/requirements.lock"
    else
        echo "[1/4] installing pinned requirements.txt (the slow part)"
        pip install -r "$HOME_ROOT/requirements.txt"
        pip freeze --exclude-editable > "$HOME_ROOT/requirements.lock"
        echo "[1/4] wrote $HOME_ROOT/requirements.lock -- copy it to your laptop and commit it, so the others install exactly this"
    fi
    deactivate
    date -u +%Y-%m-%dT%H:%M:%SZ > "$DONE"      # LAST: marks the install complete
fi

# shellcheck disable=SC1091
source "$VENV/bin/activate"

# ---------------------------------------------------------------- 2. imports
echo "[2/4] checking the environment"
python - <<'PY'
import importlib, sys
problems = []
for name in ("torch", "vllm", "yaml", "networkx", "openai", "mistral_common", "pytest"):
    try:
        mod = importlib.import_module(name)
        print(f"  ok  {name:15} {getattr(mod, '__version__', '')}")
    except Exception as e:  # noqa: BLE001
        problems.append(f"{name}: {e}")
try:  # the exact client calls agents/agent.py and scoring/judge.py make
    from openai import AsyncOpenAI
    client = AsyncOpenAI(base_url="http://localhost:1/v1", api_key="EMPTY", timeout=1, max_retries=0)
    assert callable(client.chat.completions.create)
    print("  ok  openai          AsyncOpenAI(..., max_retries=0).chat.completions.create exists")
except Exception as e:  # noqa: BLE001
    problems.append(f"openai client API: {e}")
if problems:
    print("FAIL:", *problems, sep="\n  ")
    sys.exit(1)
PY
command -v hf > /dev/null || { echo "FAIL: the hf command is missing (huggingface-hub)"; exit 1; }

# ---------------------------------------------------------------- 3. agent
echo "[3/4] agent model: $AGENT_REPO @ ${AGENT_REVISION:0:10} (about 48 GB)"
# Filenames as positional arguments: accepted by every version of the hf CLI.
hf download "$AGENT_REPO" "${AGENT_FILES[@]}" \
    --revision "$AGENT_REVISION" --local-dir "$AGENT_DIR"
echo "$AGENT_REVISION" > "$AGENT_DIR/.pinned_revision"

# ---------------------------------------------------------------- 4. judge
if [ "$DOWNLOAD_JUDGE" != yes ]; then
    echo "[4/4] judge model: skipped (runs_judge is false in owner.yaml: you do not judge)"
else
    echo "[4/4] judge model: $JUDGE_REPO @ ${JUDGE_REVISION:0:10} (about 55 GB, gated)"
    logged_in() {
        [ -s "$HF_HOME/token" ] || [ -n "${HF_TOKEN:-}" ] || hf auth whoami > /dev/null 2>&1
    }
    if ! logged_in; then
        cat <<MSG
STOP: not logged in to Hugging Face, and the judge repo is gated.
  1. Accept the licence at https://huggingface.co/$JUDGE_REPO (signed in).
  2. Create a READ token at https://huggingface.co/settings/tokens
  3. On a LOGIN node (logging in is light work), run these four lines. The
     module comes first: the venv's python needs its library files.
       module load $PYTHON_MODULE
       source $SCRATCH_ROOT/venv/bin/activate
       export HF_HOME=$SCRATCH_ROOT/hf_cache
       hf auth login            (paste the token when asked; answer n to git credentials)
  4. Resubmit the provisioning job. The venv and agent download are kept.
MSG
        exit 1
    fi
    [ -f "$HF_HOME/token" ] && chmod 600 "$HF_HOME/token"
    hf download "$JUDGE_REPO" --revision "$JUDGE_REVISION" --local-dir "$JUDGE_DIR"
    echo "$JUDGE_REVISION" > "$JUDGE_DIR/.pinned_revision"
fi

# ---------------------------------------------------------------- summary
echo
echo "=== verifying ==="
for d in "$AGENT_DIR" "$JUDGE_DIR"; do
    [ -d "$d" ] || continue                       # the judge is not downloaded by everyone
    n=$(find "$d" -name '*.safetensors' | wc -l | tr -d ' ')
    echo "ok  $(basename "$d"): $n safetensors, $(du -sh "$d" | cut -f1), revision $(cut -c1-10 "$d/.pinned_revision")"
done

cat <<MSG

=== done ===
  venv:       $SCRATCH_ROOT/venv
  models:     $SCRATCH_ROOT/models
  runs:       $SCRATCH_ROOT/runs
  llm_cache:  $SCRATCH_ROOT/llm_cache

The jobs serve these under the LOGICAL names in config/experiment.yaml
(model.name and scoring.judge.model), not under these paths.
MSG
