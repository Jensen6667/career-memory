#!/bin/bash
#SBATCH --job-name=blocked181
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=interactive
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/sbatch_181_%j.out
#SBATCH --error=logs/sbatch_181_%j.err

# Which options of the kernel choice sets can never be a return (see 181_blocked_options.sql).
# Needs outputs/181_blocked_options/keys.parquet, written locally by 181_blocked_options_keys.sql and copied here.
# usage: cd /scratch/USER/shared/job_shared && sbatch scripts/181_blocked_options.slurm

set -e
cd /scratch/USER/shared/job_shared
export PATH="$HOME/.local/bin:$PATH"
mkdir -p logs .duckdb_tmp
echo "=== node $(hostname), start $(date) ==="
duckdb --version
{ echo "PRAGMA memory_limit='40GB'; PRAGMA threads=8; PRAGMA temp_directory='.duckdb_tmp';";
  sed -e "s|__SRC__|data/interim/01_experience_us/experience_us.parquet|g" \
      -e "s|__KEYS__|outputs/181_blocked_options/keys.parquet|g" \
      -e "s|__OUT__|outputs/181_blocked_options|g" scripts/181_blocked_options.sql; } | duckdb
ls -la outputs/181_blocked_options/
echo "=== done $(date) ==="
