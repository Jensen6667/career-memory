-- 04_major_us.sql
--   Merge the major csv.gz shards and drop education records that are not in education_us.
--   Long table: one row = (EDUCATION_ID, MAJOR). One education record can have several majors.
--
-- Columns (2):
--   EDUCATION_ID, MAJOR
--
-- Usage (run from the project root):
--   cd /scratch/USER/shared/job_shared
--   duckdb < scripts/04_major_us.sql > logs/04_major_us_$(date +%Y%m%d_%H%M%S).log 2>&1

SET threads TO 16;
SET preserve_insertion_order TO false;

.print '=== merge major + filter by education_us ids + write ==='
.timer on

-- Type fix: education.ID is varchar (parquet schema), major.EDUCATION_ID is bigint
-- (inferred from csv.gz). An IN comparison across the two types returns no rows or fails, so both sides are CAST to VARCHAR.
COPY (
  SELECT
    CAST(m.EDUCATION_ID AS VARCHAR) AS EDUCATION_ID,
    m.MAJOR
  FROM read_csv_auto(
    'data/raw/major/major/*.csv.gz',
    union_by_name = true
  ) m
  WHERE CAST(m.EDUCATION_ID AS VARCHAR) IN (
    SELECT DISTINCT ID
    FROM read_parquet('data/interim/03_education_us/education_us.parquet')
  )
)
TO 'data/interim/04_major_us/major_us.parquet'
(FORMAT PARQUET, COMPRESSION ZSTD);

.print '=== verify ==='

SELECT
  COUNT(*)                                  AS n_rows,
  approx_count_distinct(EDUCATION_ID)       AS n_education_records_approx,
  approx_count_distinct(MAJOR)              AS n_distinct_majors_approx,
  ROUND(COUNT(*) * 1.0 / approx_count_distinct(EDUCATION_ID), 3) AS avg_majors_per_edu
FROM read_parquet('data/interim/04_major_us/major_us.parquet');
