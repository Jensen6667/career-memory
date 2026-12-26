-- 161_company_attr.sql : attributes of the origin employers of the canonical cleaned sample, defined
-- exactly as in 135 (most specific NAICS code; modal size band and region over the employer's
-- records). Used locally to put the 135 group labels on the kernel menus (162).
-- Run on the cluster from the project root (see 161_company_attr.slurm).
CREATE OR REPLACE TEMP TABLE co AS
SELECT DISTINCT cur_co AS COMPANY_ID
FROM read_parquet(['outputs/95G_dated_clean/part_0.parquet', 'outputs/95G_dated_clean/part_1.parquet'])
WHERE cur_co IS NOT NULL AND j != i;

CREATE OR REPLACE TEMP TABLE comp_naics AS
SELECT COMPANY_ID, substr(NAICS_CODE, 1, 2) AS naics2 FROM (
  SELECT COMPANY_ID, NAICS_CODE,
         row_number() OVER (PARTITION BY COMPANY_ID ORDER BY length(NAICS_CODE) DESC, NAICS_CODE) rn
  FROM read_parquet('data/raw/company/naics/*.parquet')
  WHERE NAICS_CODE IS NOT NULL AND COMPANY_ID IN (SELECT COMPANY_ID FROM co)) WHERE rn = 1;

CREATE OR REPLACE TEMP TABLE comp_attr AS
SELECT COMPANY_ID, mode(COMPANY_SIZE) AS size_band, mode(COMPANY_LOCATION_REGION) AS region
FROM read_parquet('data/interim/01_experience_us/experience_us.parquet')
WHERE COMPANY_ID IN (SELECT COMPANY_ID FROM co) GROUP BY 1;

COPY (
  SELECT co.COMPANY_ID, n.naics2, a.size_band, a.region
  FROM co LEFT JOIN comp_naics n USING (COMPANY_ID) LEFT JOIN comp_attr a USING (COMPANY_ID)
) TO 'outputs/135_heterogeneity_clean/company_attr_p01.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
SELECT count(*) AS companies, count(naics2) AS with_naics, count(size_band) AS with_size, count(region) AS with_region
FROM read_parquet('outputs/135_heterogeneity_clean/company_attr_p01.parquet');
