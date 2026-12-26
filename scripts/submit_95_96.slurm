#!/bin/bash
#SBATCH --job-name=e4dated_mij
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=logs/sbatch_9596_%j.out
#SBATCH --error=logs/sbatch_9596_%j.err
set -e
cd /scratch/USER/shared/job_shared
export PATH="$HOME/.local/bin:$PATH"
mkdir -p outputs/95_e4_dated outputs/96_mij
echo "=== 95 start $(date) ==="
duckdb < scripts/95_e4_dated.sql
echo "=== 96 start $(date) ==="
duckdb < scripts/96_mij_stock.sql
echo "=== done $(date) ==="
ls -lh outputs/95_e4_dated/ outputs/96_mij/
