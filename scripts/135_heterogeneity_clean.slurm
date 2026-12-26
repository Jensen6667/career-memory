#!/bin/bash
#SBATCH --job-name=het135c
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=interactive
#SBATCH --cpus-per-task=16
#SBATCH --mem=210G
#SBATCH --time=03:00:00
#SBATCH --output=logs/sbatch_135c_%j.out
#SBATCH --error=logs/sbatch_135c_%j.err

# 135 on the cleaned transition table (95G): same SQL, input and output folders redirected.
# usage: cd /scratch/USER/shared/job_shared && sbatch scripts/135_heterogeneity_clean.slurm
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd /scratch/USER/shared/job_shared
mkdir -p outputs/135_heterogeneity_clean logs .duckdb_tmp
echo "=== node $(hostname), start $(date) ==="
{ echo "PRAGMA memory_limit='185GB'; PRAGMA threads=16; PRAGMA temp_directory='.duckdb_tmp';";
  grep -v "^PRAGMA" scripts/135_heterogeneity.sql \
    | sed -e "s|outputs/95F_dated_full|outputs/95G_dated_clean|g" \
          -e "s|outputs/135_heterogeneity|outputs/135_heterogeneity_clean|g" \
          -e "s|x -> x\.|lambda x: x.|g"; } | duckdb
ls -la outputs/135_heterogeneity_clean
echo "=== done $(date) ==="
