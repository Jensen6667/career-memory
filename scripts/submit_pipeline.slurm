#!/bin/bash
#SBATCH --job-name=pipe01-04
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=logs/sbatch_%j.out
#SBATCH --error=logs/sbatch_%j.err

# Usage (submit from the project root):
#   cd /scratch/USER/shared/job_shared
#   sbatch scripts/submit_pipeline.slurm
#   # progress:
#   squeue -u USER
#   tail -f logs/sbatch_<JOBID>.out

set -e

cd /scratch/USER/shared/job_shared
module load uv
export PATH="$HOME/.local/bin:$PATH"

echo "=== node: $(hostname) cores: $(nproc) mem: $(free -h | awk '/^Mem/ {print $2}') ==="
echo "=== starting pipeline at $(date) ==="

bash scripts/run_pipeline_00_to_04.sh

echo "=== pipeline finished at $(date) ==="
