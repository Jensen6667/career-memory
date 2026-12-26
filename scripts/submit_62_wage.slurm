#!/bin/bash
#SBATCH --job-name=ind_wage
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:40:00
#SBATCH --output=logs/sbatch_62_%j.out
#SBATCH --error=logs/sbatch_62_%j.err
set -e
cd /scratch/USER/shared/job_shared
export PATH="$HOME/.local/bin:$PATH"
mkdir -p outputs/62_industry_wage
echo "=== node $(hostname) start $(date) ==="
duckdb < scripts/62_industry_wage.sql
echo "=== done $(date) ==="
wc -l outputs/62_industry_wage/industry_wage_yearly.csv
head -6 outputs/62_industry_wage/industry_wage_yearly.csv
