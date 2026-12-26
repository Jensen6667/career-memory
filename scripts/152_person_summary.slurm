#!/bin/bash
#SBATCH --job-name=person152
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=interactive
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH --output=logs/sbatch_152_%j.out
#SBATCH --error=logs/sbatch_152_%j.err

# 152: one row per worker for the results pack, all workers, 10 shards.
# usage: cd /scratch/USER/shared/job_shared && sbatch scripts/152_person_summary.slurm
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd /scratch/USER/shared/job_shared
mkdir -p outputs/152_person_summary logs .duckdb_tmp
echo "=== node $(hostname), start $(date) ==="
duckdb --version

export DUCKDB_SET="PRAGMA memory_limit='100GB'; PRAGMA threads=16; PRAGMA temp_directory='.duckdb_tmp';"
bash scripts/152_person_summary.sh outputs/152_person_summary 10
{ echo "$DUCKDB_SET"; cat scripts/152_person_assemble.sql; } | duckdb
echo "--- outputs ---"
ls -la outputs/152_person_summary/
echo "=== done $(date) ==="
