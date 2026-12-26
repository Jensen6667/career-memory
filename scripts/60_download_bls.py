"""60_download_bls.py - download BLS QCEW annual wage/employment by NAICS, US national.

Downloads annual single-file CSVs from the QCEW open-data API for a set of NAICS
codes across years, keeps only US-national-private rows (area_fips=US000, own_code=5),
and writes a tidy table: (naics_code, year, employment, avg_annual_pay, total_wages).

URL pattern: https://data.bls.gov/cew/data/api/{YEAR}/a/industry/{NAICS}.csv
  (the 'a' slot = annual averages)

Usage:
  python scripts/60_download_bls.py            # default: 2-digit sectors, 2005-2024
"""
from pathlib import Path
import time
import io
import urllib.request
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data" / "external" / "bls"
OUT.mkdir(parents=True, exist_ok=True)
RAW = OUT / "raw_csv"
RAW.mkdir(exist_ok=True)

YEARS = range(2005, 2025)

# 2-digit NAICS sectors (20 sectors)
SECTORS = ["11", "21", "22", "23", "31-33", "42", "44-45", "48-49", "51", "52",
           "53", "54", "55", "56", "61", "62", "71", "72", "81", "92"]

UA = "Mozilla/5.0 (research; academic use)"


def fetch(year, naics):
    url = f"https://data.bls.gov/cew/data/api/{year}/a/industry/{naics}.csv"
    fn = RAW / f"{naics.replace('-', '_')}_{year}.csv"
    if fn.exists() and fn.stat().st_size > 1000:
        return fn
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        fn.write_bytes(data)
        return fn
    except Exception as e:
        print(f"  FAIL {naics} {year}: {e}")
        return None


rows = []
for naics in SECTORS:
    for year in YEARS:
        fn = fetch(year, naics)
        if fn is None:
            continue
        try:
            df = pd.read_csv(fn, dtype=str)
        except Exception:
            continue
        # US national private
        us = df[(df.area_fips == "US000") & (df.own_code == "5")]
        for _, r in us.iterrows():
            rows.append({
                "naics_code": r["industry_code"],
                "year": int(r["year"]),
                "employment": float(r["annual_avg_emplvl"] or 0),
                "avg_annual_pay": float(r["avg_annual_pay"] or 0),
                "total_annual_wages": float(r["total_annual_wages"] or 0),
            })
        time.sleep(0.3)  # be polite to BLS
    print(f"done sector {naics}")

out = pd.DataFrame(rows).drop_duplicates(["naics_code", "year"])
out.to_csv(OUT / "bls_qcew_sector_annual.csv", index=False)
print(f"\nwrote {len(out)} rows to {OUT / 'bls_qcew_sector_annual.csv'}")
print(out.head(20).to_string())
print("\nwage trend (mean across sectors):")
print(out.groupby("year")["avg_annual_pay"].mean().round(0).to_string())
