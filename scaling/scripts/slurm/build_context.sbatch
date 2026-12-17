#!/bin/bash
#SBATCH --job-name=glp1r-context
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --partition=<CPU_PARTITION>
#SBATCH --account=<ACCOUNT>
#SBATCH --output=logs/context_%j.out
#SBATCH --error=logs/context_%j.err

# Build the 97 context files ON THE CLUSTER, as a CPU batch job.
#
# For teammates working only in the cluster's terminal (Open OnDemand), who
# cannot rsync context files up from a laptop. It does what the dataset
# README says (download the 36 restricted-licence papers from Europe PMC,
# rebuild), in a throwaway clone in scratch, then copies ONLY dataset/context/
# into this checkout (gitignored, never committed: 36 of the papers may not be
# redistributed) and refuses to finish unless the result has the team's
# dataset_sha256. The answer key is not copied.
#
# THIS IS A TEMPLATE. On a login node, from your scaling/ folder:
#     python3 scripts/fill_cluster_scripts.py
#     sbatch scripts/filled/build_context.sbatch
#     tail -F logs/context_JOBID.out
# Needs no GPU and no model. ~5-15 minutes.

set -euo pipefail

SCRATCH_ROOT="<SCRATCH>"
HOME_ROOT="<HOME_ROOT>"
REPO_URL="https://github.com/uxas-pi/APDP---Final-Project.git"
BRANCH="scaffold-metrics-scoring"
WORK="$SCRATCH_ROOT/context_build"

cd "$HOME_ROOT"
mkdir -p logs

# NO `module purge`: on Explorer it also drops the web proxy, and this job
# downloads (see provision_cluster.sh). Load the Python module only.
module load "<PYTHON_MODULE>"

echo "=== building the 97 context files on $(hostname), job ${SLURM_JOB_ID:-?} ==="
rm -rf "$WORK"
mkdir -p "$WORK"
git clone --quiet --depth 1 --branch "$BRANCH" "$REPO_URL" "$WORK/repo"

# The dataset pipeline's own two dependencies, at the versions the team's
# corpus was built with (a different lxml could parse differently).
python -m venv "$WORK/venv"
# shellcheck disable=SC1091
source "$WORK/venv/bin/activate"
pip install --quiet --upgrade pip
pip install --quiet "requests==2.32.5" "lxml==5.3.0"

cd "$WORK/repo"
# Europe PMC sometimes times out; the downloader skips finished papers, so a
# second and third pass only fetch what is still missing.
for attempt in 1 2 3; do
    echo "--- download pass $attempt"
    python -m glp1r_bench.download --only config/restricted_licence_papers.txt > "$WORK/download_$attempt.json" || true
    if grep -q '"download_failed": 0' "$WORK/download_$attempt.json"; then break; fi
done

# KNOWN: build_dataset ends with an error in a published clone (it reads
# unpublished discovery records for corpus_frozen.json) AFTER writing every
# per-paper file, and corpus_frozen.json is already committed. So the build's
# exit code is ignored and the result is verified instead.
python -m glp1r_bench.build_dataset > "$WORK/build.txt" 2>&1 \
    || echo "(build ended with an error, as expected in a clone; verifying the files instead)"
python -m glp1r_bench.build_dataset --verify | tee "$WORK/verify.txt"
grep -q "VERIFY: OK" "$WORK/verify.txt" || { echo "FATAL: VERIFY did not print OK"; exit 1; }

N=$( (ls dataset/context/*.json 2>/dev/null || true) | wc -l | tr -d ' ')
[ "$N" -eq 97 ] || { echo "FATAL: built $N context files, expected 97 (see $WORK/download_*.json)"; exit 1; }

mkdir -p "$HOME_ROOT/dataset/context"
cp dataset/context/*.json "$HOME_ROOT/dataset/context/"
deactivate

python "$HOME_ROOT/scripts/dataset_digest.py" "$HOME_ROOT/dataset/context" --expect \
    || { echo "FATAL: the built corpus is not the team's corpus"; exit 1; }
rm -rf "$WORK"
echo "=== done: 97 context files in $HOME_ROOT/dataset/context, matching the team's dataset_sha256 ==="
