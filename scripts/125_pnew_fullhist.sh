#!/bin/bash
# usage (from project root): bash scripts/125_pnew_fullhist.sh <SRC parquet or glob> <OUT csv>
# e.g. bash scripts/125_pnew_fullhist.sh outputs/95_e4_dated/moves_dated.parquet outputs/125_pnew_fullhist/pnew_5pct.csv
set -e
SRC="$1"; OUT="$2"
mkdir -p "$(dirname "$OUT")"
sed -e "s|__SRC__|$SRC|" -e "s|__OUT__|$OUT|" scripts/125_pnew_fullhist.sql | duckdb
echo "wrote $OUT"
