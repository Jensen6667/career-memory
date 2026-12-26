#!/bin/bash
#SBATCH --job-name=nulls148f
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=interactive
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --output=logs/sbatch_148f_%j.out
#SBATCH --error=logs/sbatch_148f_%j.err

# 148 again, leaving out the switches at which a return to one of the worker's earlier industries could not
# have been recorded (148_nulls_blocked.sql). Writes to outputs_feasible/148_nulls; outputs/148_nulls stays.
# usage: cd /scratch/USER/shared/job_shared && sbatch scripts/148_nulls_feasible.slurm
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd /scratch/USER/shared/job_shared
mkdir -p outputs_feasible/148_nulls logs .duckdb_tmp
echo "=== node $(hostname), start $(date) ==="
duckdb --version

export DUCKDB_SET="PRAGMA memory_limit='100GB'; PRAGMA threads=16; PRAGMA temp_directory='.duckdb_tmp';"
export JOB_RECORDS=data/interim/01_experience_us/experience_us.parquet
bash scripts/148_nulls.sh outputs/145_spells outputs_feasible/148_nulls 10

echo "--- check against 182 on the switches of the kernel sample (both counts must be equal) ---"
duckdb -c "
WITH a AS (SELECT pid, nxt_sd, B, unnest(blk) AS k FROM read_parquet('outputs_feasible/148_nulls/blk_part_*.parquet')),
     s AS (SELECT b.* FROM read_parquet('outputs/182_blocked_pairs/blocked_pairs.parquet') b
           SEMI JOIN read_parquet('outputs/145_spells/switch20.parquet') w
             ON w.PERSON_ID = b.PERSON_ID AND w.nxt_sd = b.nxt_sd AND w.i = b.i)
SELECT (SELECT count(*) FROM s) AS pairs_182_kernel_sample,
       (SELECT count(*) FROM s JOIN a ON a.pid = s.PERSON_ID AND a.nxt_sd = s.nxt_sd AND a.B = s.i AND a.k = s.k) AS found_in_148,
       (SELECT count(*) FROM a) AS pairs_148_all_workers,
       (SELECT count(*) FROM (SELECT DISTINCT pid, nxt_sd FROM a)) AS switches_148_all_workers;"
echo "--- outputs ---"
ls -la outputs_feasible/148_nulls/
echo "=== done $(date) ==="
