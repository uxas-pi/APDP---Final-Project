#!/bin/bash
#SBATCH --job-name=glp1r-sweep
#SBATCH --array=0-15
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --partition=<PARTITION>
#SBATCH --account=<ACCOUNT>
#SBATCH --output=logs/sweep_%A_%a.out
#SBATCH --error=logs/sweep_%A_%a.err

# PHASE 1 -- inference. The answer key is NOT on the cluster during this phase.
# Fill every bracketed placeholder from config/owner.yaml before submitting.
# Code and context live in HOME; venv, weights and output live in SCRATCH.

set -euo pipefail

SCRATCH_ROOT="<SCRATCH>/glp1r"
HOME_ROOT=$HOME/glp1r-scaling
EXPERIMENT_ID="<EXPERIMENT_ID>"
TOPOLOGY="<TOPOLOGY>"
PORT=$((8000 + SLURM_ARRAY_TASK_ID))

cd "$HOME_ROOT"
mkdir -p logs

module purge
module load "<PYTHON_MODULE>" "<CUDA_MODULE>"
source "$SCRATCH_ROOT/venv/bin/activate"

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
mkdir -p "$LLM_CACHE"

echo "=== $TOPOLOGY task ${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT} on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python scripts/core_hash.py | tail -1    # recorded in the log for the merge

vllm serve "$SCRATCH_ROOT/models/<AGENT_MODEL_DIR>" \
    --port "$PORT" --max-model-len 16384 --disable-log-requests \
    > "logs/vllm_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

echo "waiting for vLLM on port $PORT ..."
for i in $(seq 1 120); do
    curl -sf "http://localhost:${PORT}/health" > /dev/null && { echo "up after ${i}0s"; break; }
    kill -0 $VLLM_PID 2>/dev/null || { echo "FATAL: vLLM died during startup."; exit 1; }
    sleep 10
done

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
