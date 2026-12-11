#!/bin/bash
#SBATCH --job-name=glp1r-sweep
#SBATCH --array=<ARRAY>
#SBATCH --gres=<GRES>
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --partition=<PARTITION>
#SBATCH --account=<ACCOUNT>
#SBATCH --output=logs/sweep_%A_%a.out
#SBATCH --error=logs/sweep_%A_%a.err

# PHASE 1 -- inference. The answer key is NOT on the cluster during this phase.
#
# THIS IS A TEMPLATE. Do not submit it. On a login node, from ~/glp1r-scaling:
#     python3 scripts/fill_cluster_scripts.py
#     sbatch scripts/filled/sweep.sbatch
# The filler writes scripts/filled/ from config/owner.yaml (your paths, account,
# GPU type) and config/experiment.yaml (experiment id, served model name).
# scripts/filled/ is gitignored, so nobody's paths reach the repo.
# Submit from ~/glp1r-scaling: the log paths below are relative to it, and
# ~/glp1r-scaling/logs/ must ALREADY EXIST when the job starts. SLURM does not
# create it, and a job without it dies with no log at all. The preflight rsync
# and the filler both create it; if in doubt, `mkdir -p logs` first.
#
# Code and context live in HOME; venv, weights and output live in SCRATCH.

set -euo pipefail

SCRATCH_ROOT="<SCRATCH>"
HOME_ROOT="<HOME_ROOT>"
EXPERIMENT_ID="<EXPERIMENT_ID>"
TOPOLOGY="<TOPOLOGY>"
PORT=$((8000 + SLURM_ARRAY_TASK_ID))

# The agent model, the same for all three of us (TEAM_PROPOSAL_model_names.md).
# Served under a LOGICAL name, so the shared config/experiment.yaml holds that
# name (model.name) and never anyone's local path.
AGENT_MODEL_DIR="$SCRATCH_ROOT/models/Mistral-Small-3.2-24B-Instruct-2506"
AGENT_SERVED_NAME="<AGENT_SERVED_NAME>"

cd "$HOME_ROOT"
mkdir -p logs

module purge
module load "<PYTHON_MODULE>" "<CUDA_MODULE>"
source "$SCRATCH_ROOT/venv/bin/activate"

# NO PROXY IN THIS JOB. Sweeps never download (HF_HUB_OFFLINE below), and the
# agents talk to vLLM at http://localhost. With a web proxy set, that local
# traffic could be sent to the proxy machine, which cannot see this node's
# localhost. `module purge` happens to remove the proxy on Explorer; this
# makes it deliberate, so a site change cannot break it.
unset http_proxy https_proxy ftp_proxy all_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY
export no_proxy=localhost,127.0.0.1 NO_PROXY=localhost,127.0.0.1

# Network exists, but jobs never download. Weights come from provisioning;
# HF_HUB_OFFLINE turns a missing or changed file into a loud failure.
export HF_HOME="$SCRATCH_ROOT/hf_cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# Phase 1 must not see the answer key. The keys are the dataset's answers/
# files, so check both names: an rsync of dataset/answers/ is the same leak.
for KEYDIR in "$HOME_ROOT/dataset/keys" "$HOME_ROOT/dataset/answers"; do
    if [ -d "$KEYDIR" ] && [ -n "$(ls -A "$KEYDIR" 2>/dev/null)" ]; then
        echo "FATAL: $KEYDIR present during Phase 1. Remove it and resubmit."
        exit 1
    fi
done

# Inputs, checked BEFORE vLLM spends minutes starting up.
CONTEXT_DIR="$HOME_ROOT/dataset/context"
CELLS="$SCRATCH_ROOT/runs/${EXPERIMENT_ID}/cells.jsonl"
LLM_CACHE="$SCRATCH_ROOT/llm_cache"
# (|| true: under set -euo pipefail a failed ls would end the job silently.)
N_CONTEXT=$( (ls "$CONTEXT_DIR"/*.json 2>/dev/null || true) | wc -l | tr -d ' ')
if [ "$N_CONTEXT" -ne 97 ]; then
    echo "FATAL: $CONTEXT_DIR has $N_CONTEXT context files, expected 97. rsync them up first."
    exit 1
fi
if [ ! -s "$CELLS" ]; then
    echo "FATAL: $CELLS is missing or empty. Build it on a login node with scripts/build_cell_list.py."
    exit 1
fi
if [ ! -f config/owner.yaml ]; then
    echo "FATAL: config/owner.yaml missing in $HOME_ROOT. Copy owner.example.yaml and fill it in."
    exit 1
fi
if [ ! -f "$AGENT_MODEL_DIR/consolidated.safetensors" ]; then
    echo "FATAL: agent weights not found in $AGENT_MODEL_DIR. Run the provisioning script first."
    exit 1
fi
mkdir -p "$LLM_CACHE"

# Same environment as the team's, or no run: packages = requirements.lock,
# weights at the pinned revision, an H200 whose driver supports CUDA 12.8,
# and the team's 97 context files. A record is kept with the results.
python scripts/check_environment.py --role agent --models-root "$SCRATCH_ROOT/models" \
    --context-dir "$CONTEXT_DIR" \
    --out "$SCRATCH_ROOT/runs/${EXPERIMENT_ID}/environment/sweep_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.json" \
    || { echo "FATAL: environment check failed (see above). Nothing was run."; exit 1; }

echo "=== $TOPOLOGY task ${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT} on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python scripts/core_hash.py | tail -1    # recorded in the log for the merge

# Mistral-Small-3.2 ships its weights and tokenizer in Mistral's own format
# (consolidated.safetensors, params.json, tekken.json), so all three formats
# are "mistral". Request logging is off by default in our pinned vLLM
# (0.19.1, checked in its source); the old --disable-log-requests flag no
# longer exists there and would stop the server.
vllm serve "$AGENT_MODEL_DIR" \
    --served-model-name "$AGENT_SERVED_NAME" \
    --tokenizer-mode mistral --config-format mistral --load-format mistral \
    --port "$PORT" --max-model-len 16384 \
    > "logs/vllm_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

echo "waiting for vLLM on port $PORT ..."
UP=0
for i in $(seq 1 120); do
    if curl -sf "http://localhost:${PORT}/health" > /dev/null; then echo "up after ${i}0s"; UP=1; break; fi
    kill -0 $VLLM_PID 2>/dev/null || { echo "FATAL: vLLM died during startup. See logs/vllm_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log"; exit 1; }
    sleep 10
done
[ "$UP" = 1 ] || { echo "FATAL: vLLM not up after 20 minutes."; exit 1; }

# --skip-complete makes this idempotent. Resubmitting after a timeout resumes.
python scripts/run_sweep.py \
    --config config/experiment.yaml \
    --owner-config config/owner.yaml \
    --context-dir "$CONTEXT_DIR" \
    --cache-dir "$LLM_CACHE" \
    --cells "$CELLS" \
    --runs-root "$SCRATCH_ROOT/runs/${EXPERIMENT_ID}" \
    --shard-index "$SLURM_ARRAY_TASK_ID" \
    --shard-count "$SLURM_ARRAY_TASK_COUNT" \
    --base-url "http://localhost:${PORT}/v1" \
    --cell-concurrency 64 \
    --skip-complete

echo "=== task ${SLURM_ARRAY_TASK_ID} finished ==="
