#!/bin/bash
#SBATCH --job-name=glp1r-provision
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --partition=<CPU_PARTITION>
#SBATCH --account=<ACCOUNT>
#SBATCH --output=logs/provision_%j.out
#SBATCH --error=logs/provision_%j.err

# Provisioning, run as a batch job on a CPU compute node.
#
# The cluster's login nodes must not run heavy work (their login banner), and
# provisioning installs ~170 packages and downloads ~100 GB of weights. A
# batch job also survives your SSH connection dropping. No GPU is needed.
# Compute nodes reach the internet through the site's proxy (checked
# 2026-12-09), which pip and the hf tool use automatically.
#
# THIS IS A TEMPLATE. Do not submit it. On a login node, from ~/glp1r-scaling:
#     python3 scripts/fill_cluster_scripts.py      # or rsync scripts/filled/ up
#     sbatch scripts/filled/provision.sbatch
#     tail -F logs/provision_JOBID.out             # watch it (JOBID = the number
#                                                  # sbatch printed)
# logs/ must ALREADY EXIST when the job starts: SLURM does not create it, and
# a job without it dies with no log at all. The preflight rsync and the filler
# both create it; if in doubt, `mkdir -p logs` first.
#
# The judge model is gated: the job stops before downloading it if you are
# not logged in to Hugging Face, and prints how to log in. Then resubmit;
# everything already done is kept.

set -euo pipefail

HOME_ROOT="<HOME_ROOT>"
cd "$HOME_ROOT"
mkdir -p logs

echo "=== provisioning on $(hostname) (a compute node), job ${SLURM_JOB_ID:-?} ==="
bash scripts/filled/provision_cluster.sh
