#!/bin/bash
#SBATCH --job-name=glp1r-judge
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --partition=<PARTITION>
#SBATCH --account=<ACCOUNT>
#SBATCH --output=logs/judge_%j.out
#SBATCH --error=logs/judge_%j.err

# PHASE 2 -- judging. Run only after Phase 1 predictions exist AND the keys
# have been uploaded. No job array: ~5,000 deterministic calls finishes in
# well under an hour on one GPU.

set -euo pipefail

SCRATCH_ROOT="<SCRATCH>/glp1r"
HOME_ROOT=$HOME/glp1r-scaling
EXPERIMENT_ID="<EXPERIMENT_ID>"
PORT=8100

cd "$HOME_ROOT"
mkdir -p logs

module purge
module load "<PYTHON_MODULE>" "<CUDA_MODULE>"
source "$SCRATCH_ROOT/venv/bin/activate"

export HF_HOME="$SCRATCH_ROOT/hf_cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

if [ ! -d "$HOME_ROOT/dataset/keys" ] || \
   [ -z "$(ls -A "$HOME_ROOT/dataset/keys" 2>/dev/null)" ]; then
    echo "FATAL: dataset/keys/ is empty. rsync the keys up before Phase 2."
    exit 1
fi

echo "=== judge on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

vllm serve "$SCRATCH_ROOT/models/<JUDGE_MODEL_DIR>" \
    --port "$PORT" --max-model-len 16384 --disable-log-requests \
    > "logs/vllm_judge_${SLURM_JOB_ID}.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

echo "waiting for judge model on port $PORT ..."
for i in $(seq 1 120); do
    curl -sf "http://localhost:${PORT}/health" > /dev/null && { echo "up"; break; }
    kill -0 $VLLM_PID 2>/dev/null || { echo "FATAL: vLLM died."; exit 1; }
    sleep 10
done

# --repeats 3 on the dev set measures judge self-consistency. Do that before
# trusting any headline number.
python scripts/run_judge.py \
    --config config/experiment.yaml \
    --runs-root "$SCRATCH_ROOT/runs/${EXPERIMENT_ID}" \
    --keys dataset/keys \
    --base-url "http://localhost:${PORT}/v1" \
    --skip-complete

echo "=== judge finished ==="
