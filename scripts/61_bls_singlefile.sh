#!/usr/bin/env bash
# 61_bls_singlefile.sh - download BLS QCEW annual singlefile zips (1990+),
# filter each to US-national-private (area_fips=US000, own_code=5), keep NAICS
# wage/employment, accumulate into one parquet. Big CSVs deleted after filtering.
set -e
cd /c/job_shared
BLS=data/external/bls
mkdir -p "$BLS/zips"
WINBLS="C:/job_shared/$BLS"

for Y in $(seq 2005 2024); do
  zip="$BLS/zips/${Y}.zip"
  csv="$BLS/zips/${Y}.annual.singlefile.csv"
  out="$BLS/zips/us_${Y}.parquet"
  [ -f "$out" ] && { echo "skip $Y (done)"; continue; }
  if [ ! -f "$zip" ]; then
    echo "downloading $Y ..."
    curl -s -A "Mozilla/5.0 research" \
      "https://data.bls.gov/cew/data/files/${Y}/csv/${Y}_annual_singlefile.zip" -o "$zip"
  fi
  unzip -o -q "$zip" -d "$BLS/zips/"
  # filter with duckdb (Windows paths)
  duckdb -c "COPY (
    SELECT industry_code AS naics_code, CAST(year AS INT) AS year,
           CAST(annual_avg_emplvl AS BIGINT) AS employment,
           CAST(avg_annual_pay AS DOUBLE) AS avg_annual_pay,
           CAST(total_annual_wages AS DOUBLE) AS total_annual_wages
    FROM read_csv_auto('${WINBLS}/zips/${Y}.annual.singlefile.csv', all_varchar=true)
    WHERE area_fips='US000' AND own_code='5'
  ) TO '${WINBLS}/zips/us_${Y}.parquet' (FORMAT PARQUET);" 2>&1 | tail -1
  rm -f "$csv"     # delete the 516MB csv
  echo "done $Y"
done

# concatenate all years
duckdb -c "COPY (SELECT * FROM read_parquet('${WINBLS}/zips/us_*.parquet') ORDER BY naics_code, year)
  TO '${WINBLS}/bls_qcew_national_2005_2024.parquet' (FORMAT PARQUET);"
echo "=== final ==="
duckdb -c "SELECT COUNT(*) n_rows, COUNT(DISTINCT naics_code) n_naics, MIN(year), MAX(year)
  FROM read_parquet('${WINBLS}/bls_qcew_national_2005_2024.parquet');"
