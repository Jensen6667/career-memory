#!/bin/bash
# usage (from project root):
#   bash scripts/145_spells.sh <SRC parquet> <OUT dir> <NSHARD> [first shard] [last shard]
# e.g. bash scripts/145_spells.sh data/interim/01_experience_us/experience_us.parquet outputs/145_spells 10
# Each shard is one duckdb run over the persons with hash(PERSON_ID) % NSHARD = shard.
# DUCKDB_SET (optional) is put in front of the SQL, e.g. "PRAGMA memory_limit='150GB'; PRAGMA threads=16;"
set -e
SRC="$1"; OUT="$2"; NSHARD="$3"; FIRST="${4:-0}"; LAST="${5:-$((NSHARD-1))}"
mkdir -p "$OUT"
for s in $(seq "$FIRST" "$LAST"); do
  echo "--- shard $s / $NSHARD  $(date) ---"
  { echo "${DUCKDB_SET:-}";
    sed -e "s|__SRC__|$SRC|g" -e "s|__OUT__|$OUT|g" -e "s|__NSHARD__|$NSHARD|g" -e "s|__SHARD__|$s|g" scripts/145_spells.sql; } | duckdb
done
echo "wrote $OUT  $(date)"
