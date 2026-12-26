#!/bin/bash
# usage (from project root):
#   bash scripts/152_person_summary.sh <OUT dir> <NSHARD> [first shard] [last shard]
# e.g. bash scripts/152_person_summary.sh outputs/152_person_summary 10
# Each shard is one duckdb run over the persons with hash(PERSON_ID) % NSHARD = shard.
# DUCKDB_SET (optional) is put in front of the SQL, e.g. "PRAGMA memory_limit='100GB'; PRAGMA threads=16;"
set -e
OUT="$1"; NSHARD="$2"; FIRST="${3:-0}"; LAST="${4:-$((NSHARD-1))}"
SRC=data/interim/01_experience_us/experience_us.parquet
EDU=data/interim/03_education_us/education_us.parquet
MAJ=data/interim/04_major_us/major_us.parquet
CIP=docs/major_to_cip.csv
mkdir -p "$OUT"
for s in $(seq "$FIRST" "$LAST"); do
  echo "--- shard $s / $NSHARD  $(date) ---"
  { echo "${DUCKDB_SET:-}";
    sed -e "s|__SRC__|$SRC|g" -e "s|__EDU__|$EDU|g" -e "s|__MAJ__|$MAJ|g" -e "s|__CIP__|$CIP|g" \
        -e "s|__OUT__|$OUT|g" -e "s|__NSHARD__|$NSHARD|g" -e "s|__SHARD__|$s|g" scripts/152_person_summary.sql; } | duckdb
done
echo "wrote $OUT  $(date)"
