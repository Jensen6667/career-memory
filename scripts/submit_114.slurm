#!/bin/bash
#SBATCH --job-name=gates114
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=150G
#SBATCH --time=2:00:00
#SBATCH --output=logs/sbatch_114_%j.out
#SBATCH --error=logs/sbatch_114_%j.err
set -e
cd /scratch/USER/shared/job_shared
export PATH="$HOME/.local/bin:$PATH"
mkdir -p outputs/114_gates .duckdb_tmp logs
echo "=== 114 start $(date) ==="
duckdb < scripts/114_hpc_extract.sql
echo "=== done $(date) ==="
ls -lh outputs/114_gates/
