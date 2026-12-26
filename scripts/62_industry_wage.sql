-- 62_industry_wage.sql
--   Build wage(V1_industry, year) comparable to spec(industry, year).
--   Path: experience.COMPANY_ID -> company.NAICS -> BLS wage, aggregated to
--   PDL V1 industry x year, worker-count-weighted.
--
-- Inputs (HPC):
--   data/interim/01_experience_us/experience_us.parquet
--   data/raw/company/naics/*.parquet
--   data/external/bls/bls_qcew_national_2005_2024.parquet   (pushed from local)
-- Output:
--   outputs/62_industry_wage/industry_wage_yearly.csv

.mode csv
.once outputs/62_industry_wage/industry_wage_yearly.csv

WITH comp1 AS (   -- one NAICS per company: most specific (longest code)
  SELECT COMPANY_ID, NAICS_CODE FROM (
    SELECT COMPANY_ID, NAICS_CODE,
           ROW_NUMBER() OVER (PARTITION BY COMPANY_ID
                              ORDER BY length(NAICS_CODE) DESC, NAICS_CODE) rn
    FROM read_parquet('data/raw/company/naics/*.parquet')
    WHERE NAICS_CODE IS NOT NULL
  ) WHERE rn = 1
),
en AS (          -- job-starts: V1 industry x year x NAICS, with worker counts
  SELECT e.COMPANY_INDUSTRY AS industry,
         CAST(substr(e.START_DATE,1,4) AS INT) AS yr,
         c.NAICS_CODE,
         COUNT(*) AS cnt
  FROM read_parquet('data/interim/01_experience_us/experience_us.parquet') e
  JOIN comp1 c ON e.COMPANY_ID = c.COMPANY_ID
  WHERE e.START_DATE IS NOT NULL AND length(e.START_DATE) >= 4
    AND e.COMPANY_INDUSTRY IS NOT NULL
    AND CAST(substr(e.START_DATE,1,4) AS INT) BETWEEN 2005 AND 2024
  GROUP BY 1,2,3
)
SELECT en.industry, en.yr AS year,
       ROUND(SUM(b.avg_annual_pay * en.cnt) / SUM(en.cnt), 0) AS wage_workerwt,
       ROUND(SUM(b.avg_annual_pay * en.cnt) / SUM(en.cnt) , 0) AS wage,
       SUM(en.cnt) AS n_jobstarts_matched
FROM en
JOIN read_parquet('data/external/bls/bls_qcew_national_2005_2024.parquet') b
  ON en.NAICS_CODE = b.naics_code AND en.yr = b.year
GROUP BY en.industry, en.yr
ORDER BY en.industry, en.yr;
