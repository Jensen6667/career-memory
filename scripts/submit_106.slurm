#!/bin/bash
#SBATCH --job-name=dist106
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=2:00:00
#SBATCH --output=logs/sbatch_106_%j.out
#SBATCH --error=logs/sbatch_106_%j.err
# 106_dist_fix.sql: rebuild skill distances with non-negative IDF (ln(148/(1+df)));
# outputs old+new variants side by side for the 147-industry full frame.
set -e
cd /scratch/USER/shared/job_shared
export PATH="$HOME/.local/bin:$PATH"
mkdir -p outputs/106_dist_fix logs

echo "=== 106 start $(date) ==="
duckdb < scripts/106_dist_fix.sql
echo "=== done $(date) ==="
ls -lh outputs/106_dist_fix/
