#!/bin/bash
#SBATCH --job-name=full_95F97
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=24:00:00
#SBATCH --output=logs/sbatch_95F97_%j.out
#SBATCH --error=logs/sbatch_95F97_%j.err
# One job, three stages:
#   1. 95F_dated_full.sql  - full-population dated rebuild, 10 hash shards -> part_0..9.parquet
#                            (+ tiny pnew_part_N / immob_part_N aggregates per shard)
#   2. 96F_mij_full.sql    - M_ij stock + F_ij post-2018 flows at 100%
#   3. 97_full_aggregates.py - small CSVs (funnel / pnew_by_S / immobility / sameco / decay / matrices)
# Python assumption: a python3 with pandas+pyarrow+numpy on PATH (e.g. module python or a user
# venv). If the import test fails we fall back to `uv run --with ...` (needs network on the node,
# or a warm uv cache in $HOME). duckdb CLI is at $HOME/.local/bin per the repo convention.
set -e
cd /scratch/USER/shared/job_shared
export PATH="$HOME/.local/bin:$PATH"
module load uv 2>/dev/null || true
mkdir -p outputs/95F_dated_full outputs/96F_mij_full outputs/97_full_aggregates .duckdb_tmp logs

echo "=== 95F start $(date) ==="
duckdb < scripts/95F_dated_full.sql
echo "=== 96F start $(date) ==="
duckdb < scripts/96F_mij_full.sql
rm -f outputs/96F_mij_full/_sp_tmp.parquet

echo "=== 97 start $(date) ==="
if python3 -c "import pandas, pyarrow, numpy" 2>/dev/null; then
  PY="python3"
elif command -v uv >/dev/null 2>&1; then
  echo "python3 lacks pandas/pyarrow, falling back to uv run"
  PY="uv run --with pandas --with pyarrow --with numpy python"
else
  echo "FATAL: no usable python (need pandas+pyarrow+numpy, or uv)" >&2
  exit 1
fi
$PY scripts/97_full_aggregates.py \
  --base outputs/95F_dated_full \
  --mij  outputs/96F_mij_full \
  --out  outputs/97_full_aggregates

echo "=== done $(date) ==="
ls -lh outputs/95F_dated_full/ outputs/96F_mij_full/ outputs/97_full_aggregates/
