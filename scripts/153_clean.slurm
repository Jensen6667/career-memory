#!/bin/bash
#SBATCH --job-name=clean153
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=interactive
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=logs/sbatch_153_%j.out
#SBATCH --error=logs/sbatch_153_%j.err

# 153 + 154: Fig. 1 tables and the person table on the non-overlapping spells of 145.
# usage: cd /scratch/USER/shared/job_shared && sbatch scripts/153_clean.slurm
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd /scratch/USER/shared/job_shared
mkdir -p outputs/153_clean_fig1 outputs/154_person_summary_clean logs .duckdb_tmp
echo "=== node $(hostname), start $(date) ==="
duckdb --version
SET="PRAGMA memory_limit='170GB'; PRAGMA threads=16; PRAGMA temp_directory='.duckdb_tmp';"

echo "--- 154 person table, 10 shards  $(date) ---"
O=outputs/154_person_summary_clean
for s in 0 1 2 3 4 5 6 7 8 9; do
  echo "--- shard $s  $(date) ---"
  { echo "$SET";
    sed -e "s|__SRC__|data/interim/01_experience_us/experience_us.parquet|g" \
        -e "s|__EDU__|data/interim/03_education_us/education_us.parquet|g" \
        -e "s|__MAJ__|data/interim/04_major_us/major_us.parquet|g" \
        -e "s|__CIP__|docs/major_to_cip.csv|g" \
        -e "s|__SP__|outputs/145_spells|g" -e "s|__OUT__|$O|g" -e "s|__NSHARD__|10|g" -e "s|__SHARD__|$s|g" \
        scripts/154_person_summary_clean.sql; } | duckdb
done
{ echo "$SET"; cat scripts/154_person_assemble.sql; } | duckdb
echo "--- 153 Fig. 1 tables  $(date) ---"
{ echo "$SET"; cat scripts/153_clean_fig1.sql; } | duckdb
echo "--- outputs ---"
ls -la outputs/153_clean_fig1/ outputs/154_person_summary_clean/ | grep -v part_
echo "=== done $(date) ==="
