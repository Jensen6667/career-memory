#!/bin/bash
#SBATCH --job-name=transitions
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=logs/sbatch_50_%j.out
#SBATCH --error=logs/sbatch_50_%j.err

set -e
cd /scratch/USER/shared/job_shared
export PATH="$HOME/.local/bin:$PATH"
mkdir -p data/interim/50_transitions logs

echo "=== node $(hostname) start at $(date) ==="
duckdb < scripts/50_annual_transitions.sql > "logs/50_transitions_$(date +%Y%m%d_%H%M%S).log" 2>&1
echo "=== done at $(date) ==="
du -sh data/interim/50_transitions/*
