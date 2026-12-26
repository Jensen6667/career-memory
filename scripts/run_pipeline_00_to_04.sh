#!/usr/bin/env bash
# run_pipeline_00_to_04.sh - the 4 SQL steps from raw to interim.
#
# Usage (on the cluster):
#   module load uv
#   export PATH="$HOME/.local/bin:$PATH"   # duckdb CLI
#   cd /scratch/USER/shared/job_shared
#   bash scripts/run_pipeline_00_to_04.sh           # all steps
#   bash scripts/run_pipeline_00_to_04.sh 02        # from step 02
#
# Step 00 copied the raw data on a local machine; on the cluster the raw files are downloaded straight to data/raw/.

set -euo pipefail

# Run from the project root (the folder that holds scripts/ and data/)
if [ ! -d scripts ] || [ ! -d data ]; then
  echo "ERROR: run from the project root (cd /scratch/USER/shared/job_shared, then bash scripts/run_pipeline_00_to_04.sh)"
  exit 1
fi

mkdir -p logs
mkdir -p data/interim/01_experience_us
mkdir -p data/interim/02_skill_us
mkdir -p data/interim/03_education_us
mkdir -p data/interim/04_major_us

STAGES=(01_experience_us 02_skill_us 03_education_us 04_major_us)
START_FROM="${1:-01}"

for stage in "${STAGES[@]}"; do
  num="${stage:0:2}"
  if [ "$num" \< "$START_FROM" ]; then
    echo "[skip] $stage"
    continue
  fi
  ts=$(date +%Y%m%d_%H%M%S)
  log="logs/${stage}_${ts}.log"
  echo "=== [$(date)] starting $stage -> $log ==="
  duckdb < "scripts/${stage}.sql" > "$log" 2>&1
  echo "=== [$(date)] $stage done, see $log ==="
  tail -8 "$log"
  echo ""
done

echo "=== ALL DONE === ($(date))"
du -sh data/interim/*/
