#!/bin/bash
#SBATCH --job-name=blocked182
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=interactive
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/sbatch_182_%j.out
#SBATCH --error=logs/sbatch_182_%j.err

# For every switch of every sample, the industries a move to which could not be recorded (see 182_blocked_pairs.sql).
# Needs outputs/182_blocked_pairs/keys.parquet, written locally by 182_blocked_pairs_keys.sql and copied here.
# usage: cd /scratch/USER/shared/job_shared && sbatch scripts/182_blocked_pairs.slurm

set -e
cd /scratch/USER/shared/job_shared
export PATH="$HOME/.local/bin:$PATH"
mkdir -p logs .duckdb_tmp
echo "=== node $(hostname), start $(date) ==="
duckdb --version
{ echo "PRAGMA memory_limit='52GB'; PRAGMA threads=8; PRAGMA temp_directory='.duckdb_tmp';";
  sed -e "s|__SRC__|data/interim/01_experience_us/experience_us.parquet|g" \
      -e "s|__KEYS__|outputs/182_blocked_pairs/keys.parquet|g" \
      -e "s|__OUT__|outputs/182_blocked_pairs|g" scripts/182_blocked_pairs.sql; } | duckdb
ls -la outputs/182_blocked_pairs/
echo "=== done $(date) ==="
