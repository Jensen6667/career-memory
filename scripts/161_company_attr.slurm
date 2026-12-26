#!/bin/bash
#SBATCH --job-name=coattr161
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --output=logs/sbatch_161_%j.out
#SBATCH --error=logs/sbatch_161_%j.err
# usage: cd /scratch/USER/shared/job_shared && sbatch scripts/161_company_attr.slurm
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd /scratch/USER/shared/job_shared
mkdir -p outputs/135_heterogeneity_clean .duckdb_tmp
{ echo "PRAGMA memory_limit='50GB'; PRAGMA threads=8; PRAGMA temp_directory='.duckdb_tmp';"; cat scripts/161_company_attr.sql; } | duckdb
echo "=== done $(date) ==="
