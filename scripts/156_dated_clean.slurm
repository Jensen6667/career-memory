#!/bin/bash
#SBATCH --job-name=clean156
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=interactive
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=logs/sbatch_156_%j.out
#SBATCH --error=logs/sbatch_156_%j.err

# 156: dated transition table (95F schema) on cleaned job records, all workers, 10 shards.
# usage: cd /scratch/USER/shared/job_shared && sbatch scripts/156_dated_clean.slurm
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd /scratch/USER/shared/job_shared
O=outputs/95G_dated_clean
mkdir -p "$O" logs .duckdb_tmp
echo "=== node $(hostname), start $(date) ==="
duckdb --version
SET="PRAGMA memory_limit='170GB'; PRAGMA threads=16; PRAGMA temp_directory='.duckdb_tmp';"
for s in 0 1 2 3 4 5 6 7 8 9; do
  echo "--- shard $s  $(date) ---"
  { echo "$SET";
    sed -e "s|__SRC__|data/interim/01_experience_us/experience_us.parquet|g" \
        -e "s|__OUT__|$O|g" -e "s|__NSHARD__|10|g" -e "s|__SHARD__|$s|g" scripts/156_dated_clean.sql; } | duckdb
done
echo "--- books ---"
cat "$O"/book_part_*.csv | sort -u
echo "--- 145 books (n_rec, n_person, n_spell, n_switch, n_switch_0824) ---"
cut -d, -f1,2,3,12,18,19 outputs/145_spells/book.csv
ls -la "$O" | head -30
echo "=== done $(date) ==="
