#!/bin/bash
# 148: null-test inputs from 145's spell tables, one shard at a time.
# usage (project root): bash scripts/148_nulls.sh <SPELL dir> <OUT dir> <NSHARD> [first] [last]
# With JOB_RECORDS=<job records parquet> the switches at which a return to an earlier industry could not have
# been recorded are found first (148_nulls_blocked.sql) and left out; without it nothing is left out.
set -euo pipefail
SP=$1; OUT=$2; NSHARD=$3; FIRST=${4:-0}; LAST=${5:-$((NSHARD-1))}
mkdir -p "$OUT"
for s in $(seq "$FIRST" "$LAST"); do
  echo "--- shard $s / $NSHARD  $(date) ---"
  if [ -n "${JOB_RECORDS:-}" ]; then
    { echo "${DUCKDB_SET:-}"
      sed -e "s|__SRC__|$JOB_RECORDS|g" -e "s|__SP__|$SP|g" -e "s|__OUT__|$OUT|g" -e "s|__SHARD__|$s|g" scripts/148_nulls_blocked.sql
    } | duckdb
  else
    echo "COPY (SELECT ''::VARCHAR AS pid, 0::BIGINT AS r, DATE '2000-01-01' AS nxt_sd, ''::VARCHAR AS B, ['']::VARCHAR[] AS blk WHERE FALSE) TO '$OUT/blk_part_$s.parquet' (FORMAT PARQUET);" | duckdb
  fi
  { echo "${DUCKDB_SET:-}"
    sed -e "s|__SP__|$SP|g" -e "s|__OUT__|$OUT|g" -e "s|__SHARD__|$s|g" scripts/148_nulls.sql
  } | duckdb
done
