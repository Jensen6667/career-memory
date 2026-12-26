-- 50_annual_transitions.sql
--   Yearly transition table: each person's jobs in order of START_DATE, consecutive jobs paired -> (from, to, year)
--   Output: data/interim/50_transitions/transitions.parquet
--   The downstream gravity tables read this table.
--
-- Usage: cd /scratch/USER/shared/job_shared && sbatch via submit_50_transitions.slurm

SET threads TO 16;
SET preserve_insertion_order TO false;

.print '=== 50: build annual transition pairs ==='
.timer on

CREATE TEMP TABLE seq AS
SELECT
  PERSON_ID,
  COMPANY_INDUSTRY  AS industry,
  TITLE_ROLE        AS role,
  COMPANY_ID,
  CAST(substr(START_DATE, 1, 4) AS INT) AS yr,
  ROW_NUMBER() OVER (PARTITION BY PERSON_ID ORDER BY START_DATE, ID) AS rn
FROM read_parquet('data/interim/01_experience_us/experience_us.parquet')
WHERE START_DATE IS NOT NULL AND length(START_DATE) >= 4
  AND COMPANY_INDUSTRY IS NOT NULL
  AND CAST(substr(START_DATE, 1, 4) AS INT) BETWEEN 1995 AND 2025;

COPY (
  SELECT
    a.PERSON_ID,
    a.industry      AS from_industry,
    a.role          AS from_role,
    a.COMPANY_ID    AS from_company,
    a.yr            AS from_year,
    b.industry      AS to_industry,
    b.role          AS to_role,
    b.COMPANY_ID    AS to_company,
    b.yr            AS to_year
  FROM seq a
  JOIN seq b ON a.PERSON_ID = b.PERSON_ID AND b.rn = a.rn + 1
  WHERE b.industry IS NOT NULL
    AND b.yr BETWEEN 2005 AND 2024  -- years of the transitions
) TO 'data/interim/50_transitions/transitions.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

.print '=== verify ==='
SELECT
  COUNT(*) AS n_transitions,
  approx_count_distinct(PERSON_ID) AS n_persons_with_transitions,
  MIN(to_year), MAX(to_year)
FROM read_parquet('data/interim/50_transitions/transitions.parquet');

-- per-year volume + same-industry / same-role share
.print '=== per-year breakdown ==='
SELECT
  to_year,
  COUNT(*) AS n_transitions,
  ROUND(AVG(CASE WHEN from_industry = to_industry THEN 1.0 ELSE 0 END), 4) AS same_industry_rate,
  ROUND(AVG(CASE WHEN from_role = to_role THEN 1.0 ELSE 0 END), 4) AS same_role_rate
FROM read_parquet('data/interim/50_transitions/transitions.parquet')
GROUP BY to_year ORDER BY to_year;
