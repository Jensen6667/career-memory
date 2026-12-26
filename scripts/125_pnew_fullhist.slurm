#!/bin/bash
#SBATCH --job-name=pnew125
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=logs/sbatch_%j.out
#SBATCH --error=logs/sbatch_%j.err

# full-population P_new(S) with full-history S over the 95F parts
#   cd /scratch/USER/shared/job_shared && sbatch scripts/125_pnew_fullhist.slurm
set -e
cd /scratch/USER/shared/job_shared
module load uv
export PATH="$HOME/.local/bin:$PATH"
echo "=== node: $(hostname) cores: $(nproc) start: $(date) ==="
bash scripts/125_pnew_fullhist.sh 'outputs/95F_dated_full/part_*.parquet' outputs/125_pnew_fullhist/pnew_fullpop.csv
echo "=== done: $(date) ==="
