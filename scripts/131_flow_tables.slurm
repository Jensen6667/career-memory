#!/bin/bash
#SBATCH --job-name=tbl131
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=logs/sbatch_131_%j.out
#SBATCH --error=logs/sbatch_131_%j.err
set -e
cd /scratch/USER/shared/job_shared
export PATH="$HOME/.local/bin:$PATH"
mkdir -p outputs/131_flow_tables .duckdb_tmp logs
echo "=== 131 start $(date) ==="
duckdb < scripts/131_flow_tables.sql
echo "=== done $(date) ==="
ls -lh outputs/131_flow_tables/
