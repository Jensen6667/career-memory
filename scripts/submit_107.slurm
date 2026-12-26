#!/bin/bash
#SBATCH --job-name=canon107
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=4:00:00
#SBATCH --output=logs/sbatch_107_%j.out
#SBATCH --error=logs/sbatch_107_%j.err
# 107_canonical_extract.sql: canonical extraction (20% persons, window 2008-2024).
# Estimation happens locally (108) on the returned parquets.
set -e
cd /scratch/USER/shared/job_shared
export PATH="$HOME/.local/bin:$PATH"
mkdir -p outputs/107_canonical .duckdb_tmp logs

echo "=== 107 start $(date) ==="
duckdb < scripts/107_canonical_extract.sql
echo "=== done $(date) ==="
ls -lh outputs/107_canonical/
