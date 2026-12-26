#!/bin/bash
#SBATCH --job-name=tensors_98
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=12:00:00
#SBATCH --output=logs/sbatch_98_%j.out
#SBATCH --error=logs/sbatch_98_%j.err
# 98: yearly tensors (N_i(t), F_ij(t), M_ij(t)) on the 20% person sample.
# One duckdb stage: scripts/98_yearly_tensors.sql stages the 20% spell table to
# outputs/98_yearly_tensors/_sp20_tmp.parquet once, builds all three tensors from it
# (M = 20 INSERT passes over year-end dates 2004-2023), then verifies. The staged
# temp parquet is removed afterwards. duckdb CLI is at $HOME/.local/bin per repo convention.
set -e
cd /scratch/USER/shared/job_shared
export PATH="$HOME/.local/bin:$PATH"
module load uv 2>/dev/null || true
mkdir -p outputs/98_yearly_tensors .duckdb_tmp logs

echo "=== 98 start $(date) ==="
duckdb < scripts/98_yearly_tensors.sql
rm -f outputs/98_yearly_tensors/_sp20_tmp.parquet

echo "=== done $(date) ==="
ls -lh outputs/98_yearly_tensors/
