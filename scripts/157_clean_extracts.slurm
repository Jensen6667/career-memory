#!/bin/bash
#SBATCH --job-name=clean157
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=interactive
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=logs/sbatch_157_%j.out
#SBATCH --error=logs/sbatch_157_%j.err

# 157: samples from the cleaned transition table (95G), and the full-population tables of
# 125 (exploration counts) and 131 (matrices, role shares and flows) recomputed on it.
# usage: cd /scratch/USER/shared/job_shared && sbatch scripts/157_clean_extracts.slurm
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd /scratch/USER/shared/job_shared
mkdir -p outputs/107_canonical_clean outputs/107_canonical_clean_b1 outputs/107_canonical_clean_b2 \
         outputs/107_canonical_clean_b3 outputs/95_e4_dated_clean outputs/125_pnew_fullhist_clean \
         outputs/131_flow_tables_clean logs .duckdb_tmp
echo "=== node $(hostname), start $(date) ==="
SET="PRAGMA memory_limit='170GB'; PRAGMA threads=16; PRAGMA temp_directory='.duckdb_tmp';"
echo "--- samples  $(date) ---"
{ echo "$SET"; cat scripts/157_clean_extracts.sql; } | duckdb
echo "--- 125 exploration counts, all workers  $(date) ---"
{ echo "$SET";
  sed -e "s|__SRC__|outputs/95G_dated_clean/part_*.parquet|" \
      -e "s|__OUT__|outputs/125_pnew_fullhist_clean/pnew_fullpop.csv|" \
      -e "s|x -> x\.|lambda x: x.|g" scripts/125_pnew_fullhist.sql; } | duckdb
echo "--- 131 matrices and role tables  $(date) ---"
{ echo "$SET";
  grep -v "^PRAGMA" scripts/131_flow_tables.sql \
    | sed -e "s|/scratch/USER/shared/job_shared/outputs/95F_dated_full|outputs/95G_dated_clean|g" \
          -e "s|/scratch/USER/shared/job_shared/outputs/131_flow_tables|outputs/131_flow_tables_clean|g" \
          -e "s|x -> x\.|lambda x: x.|g"; } | duckdb
echo "--- outputs ---"
ls -la outputs/107_canonical_clean* outputs/95_e4_dated_clean outputs/125_pnew_fullhist_clean outputs/131_flow_tables_clean
echo "=== done $(date) ==="
