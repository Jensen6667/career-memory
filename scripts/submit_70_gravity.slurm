#!/bin/bash
#SBATCH --job-name=grav_exog
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:40:00
#SBATCH --output=logs/sbatch_70_%j.out
#SBATCH --error=logs/sbatch_70_%j.err
set -e
cd /scratch/USER/shared/job_shared
export PATH="$HOME/.local/bin:$PATH"
mkdir -p outputs/70_gravity_exog
echo "=== node $(hostname) start $(date) ==="
duckdb < scripts/70_gravity_exog_mass.sql
echo "=== done $(date) ==="
wc -l outputs/70_gravity_exog/gravity_table.csv
head -4 outputs/70_gravity_exog/gravity_table.csv
