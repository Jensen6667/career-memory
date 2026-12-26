#!/bin/bash
#SBATCH --job-name=b2v3_121
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=04:00:00
#SBATCH --output=logs/sbatch_121_%j.out
#SBATCH --error=logs/sbatch_121_%j.err
# 121: run-aware person x industry entry table (taste control), 20% universe.
set -e
cd /scratch/USER/shared/job_shared
export PATH="$HOME/.local/bin:$PATH"
mkdir -p outputs/121_b2v3 .duckdb_tmp logs

echo "=== 121 start $(date) ==="
duckdb < scripts/121_b2v3_runs.sql
echo "=== done $(date) ==="
ls -lh outputs/121_b2v3/
