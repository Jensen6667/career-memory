#!/bin/bash
#SBATCH --job-name=spells145
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=08:00:00
#SBATCH --output=logs/sbatch_145_%j.out
#SBATCH --error=logs/sbatch_145_%j.err

# Non-overlapping industry spells for all workers (10 shards), then the sample and the
# summary tables for the local fits.
# usage: cd /scratch/USER/shared/job_shared && sbatch scripts/145_spells.slurm

set -e
cd /scratch/USER/shared/job_shared
export PATH="$HOME/.local/bin:$PATH"
mkdir -p outputs/145_spells logs .duckdb_tmp

echo "=== node $(hostname), start $(date) ==="
duckdb --version
ls -la data/interim/01_experience_us/
export DUCKDB_SET="PRAGMA memory_limit='150GB'; PRAGMA threads=16; PRAGMA temp_directory='.duckdb_tmp';"
bash scripts/145_spells.sh data/interim/01_experience_us/experience_us.parquet outputs/145_spells 10
{ echo "$DUCKDB_SET"; sed -e "s|__OUT__|outputs/145_spells|g" scripts/145b_spells_collect.sql; } | duckdb
echo "--- outputs ---"
ls -la outputs/145_spells/
echo "=== done $(date) ==="
