-- 03_education_us.sql
--   Merge the education parquet shards and drop persons who are not in experience_us.
--
-- Columns (9):
--   ID, PERSON_ID, SCHOOL_ID, SCHOOL_NAME, SCHOOL_TYPE
--   START_DATE, END_DATE
--   SCHOOL_LOCATION_COUNTRY, SCHOOL_LOCATION_REGION
--
-- Usage (run from the project root):
--   cd /scratch/USER/shared/job_shared
--   duckdb < scripts/03_education_us.sql > logs/03_education_us_$(date +%Y%m%d_%H%M%S).log 2>&1

SET threads TO 16;
SET preserve_insertion_order TO false;

.print '=== merge education + filter by experience_us persons + write ==='
.timer on

COPY (
  SELECT
    e.ID,
    e.PERSON_ID,
    e.SCHOOL_ID,
    e.SCHOOL_NAME,
    e.SCHOOL_TYPE,
    e.START_DATE,
    e.END_DATE,
    e.SCHOOL_LOCATION_COUNTRY,
    e.SCHOOL_LOCATION_REGION
  FROM read_parquet(
    'data/raw/education/education/*.snappy.parquet',
    union_by_name = true
  ) e
  WHERE e.PERSON_ID IN (
    SELECT DISTINCT PERSON_ID
    FROM read_parquet('data/interim/01_experience_us/experience_us.parquet')
  )
)
TO 'data/interim/03_education_us/education_us.parquet'
(FORMAT PARQUET, COMPRESSION ZSTD);

.print '=== verify ==='

SELECT
  COUNT(*)                                                   AS n_rows,
  approx_count_distinct(PERSON_ID)                           AS n_persons_approx,
  approx_count_distinct(SCHOOL_ID)                           AS n_schools_approx,
  SUM(CASE WHEN SCHOOL_NAME IS NULL THEN 1 ELSE 0 END)       AS null_school_name,
  SUM(CASE WHEN START_DATE  IS NULL THEN 1 ELSE 0 END)       AS null_start,
  SUM(CASE WHEN END_DATE    IS NULL THEN 1 ELSE 0 END)       AS null_end,
  SUM(CASE WHEN SCHOOL_LOCATION_REGION IS NULL THEN 1 ELSE 0 END) AS null_region
FROM read_parquet('data/interim/03_education_us/education_us.parquet');
