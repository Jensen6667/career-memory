#!/bin/bash
#SBATCH --job-name=person_major
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:40:00
#SBATCH --output=logs/sbatch_83_%j.out
#SBATCH --error=logs/sbatch_83_%j.err
set -e
cd /scratch/USER/shared/job_shared
export PATH="$HOME/.local/bin:$PATH"
mkdir -p outputs/83_person_major
echo "=== start $(date) ==="
duckdb < scripts/83_person_major.sql
echo "=== done $(date) ==="
ls -lh outputs/83_person_major/pm.parquet
duckdb -c "SELECT count(*) FROM read_parquet('outputs/83_person_major/pm.parquet')"
