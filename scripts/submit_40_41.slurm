#!/bin/bash
#SBATCH --job-name=spec_dasym
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=02:00:00
#SBATCH --output=logs/sbatch_4041_%j.out
#SBATCH --error=logs/sbatch_4041_%j.err

# Usage: cd /scratch/USER/shared/job_shared && sbatch scripts/submit_40_41.slurm

set -e
cd /scratch/USER/shared/job_shared
module load uv
export PATH="$HOME/.local/bin:$PATH"
mkdir -p data/interim/40_industry_year_skill outputs/41_spec_dasym_annual logs

echo "=== node $(hostname) - 40 (DuckDB join) at $(date) ==="
duckdb < scripts/40_industry_year_skill.sql > "logs/40_iys_$(date +%Y%m%d_%H%M%S).log" 2>&1
echo "--- 40 outputs ---"
du -sh data/interim/40_industry_year_skill/*

echo "=== 41 (Python spec + d_asym) at $(date) ==="
# one-off venv (not needed for duckdb; numpy/pandas/pyarrow only)
if [ ! -d .venv_analysis ]; then
  uv venv .venv_analysis --python 3.13
  uv pip install --python .venv_analysis numpy pandas pyarrow
fi
.venv_analysis/bin/python scripts/41_spec_dasym_annual.py

echo "=== done at $(date) ==="
ls -la outputs/41_spec_dasym_annual/
