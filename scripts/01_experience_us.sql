-- 01_experience_us.sql
--   Merge the experience parquet shards in one step:
--     - UNION schema
--     - keep US records
--     - LEFT JOIN location (the place of work, one to one ON experience.ID = location.EXPERIENCE_ID)
--     - split the single location field LOCATION_NAME into WORK_CITY / WORK_STATE
--     - keep 14 columns
--     - write one ZSTD parquet file
--
-- Columns (14):
--     ID, PERSON_ID, COMPANY_ID
--     START_DATE, END_DATE, IS_PRIMARY
--     TITLE_NAME, TITLE_ROLE, TITLE_SUB_ROLE
--     COMPANY_INDUSTRY, COMPANY_SIZE, COMPANY_LOCATION_REGION   -- state of the company headquarters
--     WORK_CITY, WORK_STATE                                      -- place of work (from LOCATION_NAME)
--
-- Usage (run from the project root; all paths are relative):
--   cd /scratch/USER/shared/job_shared        # HPC
--   cd C:/job_shared                            # local
--   duckdb < scripts/01_experience_us.sql > logs/01_experience_us_$(date +%Y%m%d_%H%M%S).log 2>&1
--
-- From the Dewey 2026-05 release, experience/skill/education are .snappy.parquet (one sub-folder per data set);
-- major + location are still .csv.gz. location now has the single column LOCATION_NAME ('city, state, country').

SET threads TO 16;
SET preserve_insertion_order TO false;

.print '=== merge + filter + join location + write ==='
.timer on

COPY (
  SELECT
    e.ID,
    e.PERSON_ID,
    e.COMPANY_ID,
    e.START_DATE,
    e.END_DATE,
    e.IS_PRIMARY,
    e.TITLE_NAME,
    e.TITLE_ROLE,
    e.TITLE_SUB_ROLE,
    e.COMPANY_INDUSTRY,
    e.COMPANY_SIZE,
    e.COMPANY_LOCATION_REGION,
    -- LOCATION_NAME has the form 'city, state, country' -> split into city / state
    TRIM(split_part(loc.LOCATION_NAME, ',', 1)) AS WORK_CITY,
    TRIM(split_part(loc.LOCATION_NAME, ',', 2)) AS WORK_STATE
  FROM read_parquet(
    'data/raw/experience/experience/*.snappy.parquet',
    union_by_name = true
  ) e
  LEFT JOIN read_csv_auto(
    'data/raw/location/experience-location-name/*.csv.gz',
    union_by_name = true
  ) loc
    ON e.ID = loc.EXPERIENCE_ID
  WHERE e.COMPANY_LOCATION_COUNTRY = 'united states'
)
TO 'data/interim/01_experience_us/experience_us.parquet'
(FORMAT PARQUET, COMPRESSION ZSTD);

.print '=== verify ==='

SELECT
  COUNT(*)                                                          AS n_rows,
  approx_count_distinct(PERSON_ID)                                  AS n_persons_approx,
  approx_count_distinct(COMPANY_ID)                                 AS n_companies_approx,
  SUM(CASE WHEN TITLE_ROLE       IS NULL THEN 1 ELSE 0 END)         AS null_role,
  SUM(CASE WHEN COMPANY_INDUSTRY IS NULL THEN 1 ELSE 0 END)         AS null_industry,
  SUM(CASE WHEN START_DATE       IS NULL THEN 1 ELSE 0 END)         AS null_start,
  SUM(CASE WHEN END_DATE         IS NULL THEN 1 ELSE 0 END)         AS null_end,
  SUM(CASE WHEN IS_PRIMARY                THEN 1 ELSE 0 END)        AS primary_rows,
  SUM(CASE WHEN WORK_CITY  = '' OR WORK_CITY  IS NULL THEN 1 ELSE 0 END) AS null_work_city,
  SUM(CASE WHEN WORK_STATE = '' OR WORK_STATE IS NULL THEN 1 ELSE 0 END) AS null_work_state
FROM read_parquet('data/interim/01_experience_us/experience_us.parquet');
