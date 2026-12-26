#!/bin/bash
#SBATCH --job-name=sim99
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=8:00:00
#SBATCH --output=logs/sbatch_99_%j.out
#SBATCH --error=logs/sbatch_99_%j.err
# 99_person_year.sql: person-year risk panel for the 3-layer career simulator (20% sample).
# Outputs: hazard_cells / hazard_cells_by_ind / flows_at_risk / eval_sample (parquet).
# Scratch intermediates (_sp20/_spr/_runs/_risk) are removed at the end.
# 100_simulate_eval.py then runs locally on the returned parquets.
set -e
cd /scratch/USER/shared/job_shared
export PATH="$HOME/.local/bin:$PATH"
mkdir -p outputs/99_person_year .duckdb_tmp logs

echo "=== 99 start $(date) ==="
duckdb < scripts/99_person_year.sql
rm -f outputs/99_person_year/_sp20_tmp.parquet \
      outputs/99_person_year/_spr_tmp.parquet \
      outputs/99_person_year/_runs_tmp.parquet \
      outputs/99_person_year/_risk_tmp.parquet
echo "=== done $(date) ==="
ls -lh outputs/99_person_year/
