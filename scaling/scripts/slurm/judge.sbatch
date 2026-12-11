#!/bin/bash
#SBATCH --job-name=glp1r-judge
#SBATCH --gres=<GRES>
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
#
# THIS IS A TEMPLATE. Do not submit it. On a login node, from ~/glp1r-scaling:
#     python3 scripts/fill_cluster_scripts.py
#     sbatch scripts/filled/judge.sbatch
# (see sweep.sbatch for why the filled copies are separate and gitignored, and
# why ~/glp1r-scaling/logs/ must exist before you submit)

set -euo pipefail

SCRATCH_ROOT="<SCRATCH>"
HOME_ROOT="<HOME_ROOT>"
EXPERIMENT_ID="<EXPERIMENT_ID>"
PORT=8100

# The judge, the same for all three of us, served under the logical name that
# config/experiment.yaml holds as scoring.judge.model.
JUDGE_MODEL_DIR="$SCRATCH_ROOT/models/gemma-3-27b-it"
JUDGE_SERVED_NAME="<JUDGE_SERVED_NAME>"

cd "$HOME_ROOT"
mkdir -p logs

module purge
module load "<PYTHON_MODULE>" "<CUDA_MODULE>"
source "$SCRATCH_ROOT/venv/bin/activate"

# NO PROXY IN THIS JOB: judging never downloads, and the judge is reached at
# http://localhost, which a web proxy cannot see. (See sweep.sbatch.)
unset http_proxy https_proxy ftp_proxy all_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY
export no_proxy=localhost,127.0.0.1 NO_PROXY=localhost,127.0.0.1

export HF_HOME="$SCRATCH_ROOT/hf_cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

if [ ! -d "$HOME_ROOT/dataset/keys" ] || \
   [ -z "$(ls -A "$HOME_ROOT/dataset/keys" 2>/dev/null)" ]; then
    echo "FATAL: dataset/keys/ is empty. rsync the keys up before Phase 2."
    exit 1
fi
if [ ! -f "$JUDGE_MODEL_DIR/config.json" ]; then
    echo "FATAL: judge weights not found in $JUDGE_MODEL_DIR. Run the provisioning script first."
    exit 1
fi

# Same environment as the team's, or no judging (see check_environment.py).
python scripts/check_environment.py --role judge --models-root "$SCRATCH_ROOT/models" \
    --out "$SCRATCH_ROOT/runs/${EXPERIMENT_ID}/environment/judge_${SLURM_JOB_ID}.json" \
    || { echo "FATAL: environment check failed (see above). Nothing was judged."; exit 1; }

echo "=== judge on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# Request logging is off by default in our pinned vLLM (0.19.1, checked in
# its source); the old --disable-log-requests flag no longer exists there and
# would stop the server.
vllm serve "$JUDGE_MODEL_DIR" \
    --served-model-name "$JUDGE_SERVED_NAME" \
    --port "$PORT" --max-model-len 16384 \
    > "logs/vllm_judge_${SLURM_JOB_ID}.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

echo "waiting for judge model on port $PORT ..."
UP=0
for i in $(seq 1 120); do
    if curl -sf "http://localhost:${PORT}/health" > /dev/null; then echo "up after ${i}0s"; UP=1; break; fi
    kill -0 $VLLM_PID 2>/dev/null || { echo "FATAL: vLLM died. See logs/vllm_judge_${SLURM_JOB_ID}.log"; exit 1; }
    sleep 10
done
[ "$UP" = 1 ] || { echo "FATAL: judge not up after 20 minutes."; exit 1; }

# --repeats 3 on the dev set measures judge self-consistency. Do that before
# trusting any headline number.
python scripts/run_judge.py \
    --config config/experiment.yaml \
    --runs-root "$SCRATCH_ROOT/runs/${EXPERIMENT_ID}" \
    --keys dataset/keys \
    --base-url "http://localhost:${PORT}/v1" \
    --skip-complete

echo "=== judge finished ==="
