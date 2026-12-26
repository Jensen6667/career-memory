#!/bin/bash
#SBATCH --job-name=clean160
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=interactive
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH --output=logs/sbatch_160_%j.out
#SBATCH --error=logs/sbatch_160_%j.err

# 160: the upstream tables that start from job records, rebuilt on the cleaned jobs.
#   156b  cleaned jobs with the experience table's column names
#         -> data/interim/07_experience_jobs_clean/experience_us.parquet
#   121 (person x industry runs), 114 (industry starts), 98 (yearly tensors), 99 (person-year
#   panel): the same SQL, with the experience table / 95F parts replaced by the cleaned ones
#   and the output folder given the suffix _clean.
# usage: cd /scratch/USER/shared/job_shared && sbatch scripts/160_clean_upstream.slurm
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd /scratch/USER/shared/job_shared
B=/scratch/USER/shared/job_shared
J=data/interim/07_experience_jobs_clean
mkdir -p "$J" outputs/95G_dated_clean outputs/121_b2v3_clean outputs/114_gates_clean \
         outputs/98_yearly_tensors_clean outputs/99_person_year_clean logs .duckdb_tmp
echo "=== node $(hostname), start $(date) ==="
SET="PRAGMA memory_limit='170GB'; PRAGMA threads=16; PRAGMA temp_directory='.duckdb_tmp';"

if [ ! -f "$J/experience_us.parquet" ]; then
  for s in 0 1 2 3 4 5 6 7 8 9; do
    echo "--- 156b shard $s  $(date) ---"
    { echo "$SET";
      sed -e "s|__SRC__|data/interim/01_experience_us/experience_us.parquet|g" \
          -e "s|__OUT__|outputs/95G_dated_clean|g" -e "s|__NSHARD__|10|g" -e "s|__SHARD__|$s|g" scripts/156b_jobs_clean.sql; } | duckdb || exit 1
  done
  { echo "$SET"; echo "COPY (SELECT * FROM read_parquet('outputs/95G_dated_clean/jobs_part_*.parquet')) TO '$J/experience_us.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
    SELECT count(*) AS jobs, count(DISTINCT PERSON_ID) AS persons FROM read_parquet('$J/experience_us.parquet');"; } | duckdb || exit 1
fi

redo() {   # redo <sql file> <old output folder>
  local f="$1" o="$2"
  echo "--- $f  $(date) ---"
  sed -e "s|$B/data/interim/01_experience_us/experience_us.parquet|$B/$J/experience_us.parquet|g" \
      -e "s|$B/outputs/95F_dated_full|$B/outputs/95G_dated_clean|g" \
      -e "s|$B/outputs/$o|$B/outputs/${o}_clean|g" \
      -e "s|x -> x\.|lambda x: x.|g" "scripts/$f" | duckdb && echo "OK $f" || echo "FAILED $f"
  rm -f outputs/${o}_clean/_*tmp*.parquet
}
redo 121_b2v3_runs.sql 121_b2v3
redo 114_hpc_extract.sql 114_gates
redo 98_yearly_tensors.sql 98_yearly_tensors
redo 99_person_year.sql 99_person_year
echo "--- outputs ---"
ls -la "$J" outputs/121_b2v3_clean outputs/114_gates_clean outputs/98_yearly_tensors_clean outputs/99_person_year_clean
echo "=== done $(date) ==="
