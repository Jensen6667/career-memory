-- 02_skill_us.sql
--   Merge the skill parquet shards and drop persons who are not in experience_us.
--   Long table: one row = (PERSON_ID, SKILL). A person with several skills has several rows.
--
-- Columns (2):
--   PERSON_ID, SKILL
--
-- Usage (run from the project root):
--   cd /scratch/USER/shared/job_shared
--   duckdb < scripts/02_skill_us.sql > logs/02_skill_us_$(date +%Y%m%d_%H%M%S).log 2>&1

SET threads TO 16;
SET preserve_insertion_order TO false;

.print '=== merge skill + filter by experience_us persons + write ==='
.timer on

COPY (
  SELECT
    s.PERSON_ID,
    s.SKILL
  FROM read_parquet(
    'data/raw/skill/skill/*.snappy.parquet',
    union_by_name = true
  ) s
  WHERE s.PERSON_ID IN (
    SELECT DISTINCT PERSON_ID
    FROM read_parquet('data/interim/01_experience_us/experience_us.parquet')
  )
)
TO 'data/interim/02_skill_us/skill_us.parquet'
(FORMAT PARQUET, COMPRESSION ZSTD);

.print '=== verify ==='

SELECT
  COUNT(*)                              AS n_rows,
  approx_count_distinct(PERSON_ID)      AS n_persons_approx,
  approx_count_distinct(SKILL)          AS n_skills_approx,
  ROUND(COUNT(*) * 1.0 / approx_count_distinct(PERSON_ID), 2) AS avg_skills_per_person
FROM read_parquet('data/interim/02_skill_us/skill_us.parquet');
