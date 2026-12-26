-- 40_industry_year_skill.sql
--   Counts for the yearly specificity / skill-distance analysis. Raw skills (not clustered).
--   Definition: a person is in (industry, year) if the person started a job in that industry with START_DATE in that year
--         (job-start basis). Skills are a snapshot over the whole career.
--
-- Writes 3 tables to data/interim/40_industry_year_skill/:
--   iys.parquet         (industry, yr, skill, n_persons)   -- main table
--   iy_pop.parquet      (industry, yr, n_persons)          -- persons per industry and year (for weights)
--   skill_global.parquet(skill, n_persons_global, n_industries) -- for the vocabulary and the idf
--
-- Usage: cd /scratch/USER/shared/job_shared && duckdb < scripts/40_industry_year_skill.sql

SET threads TO 16;
SET preserve_insertion_order TO false;

.print '=== 40: build (person, industry, year) ==='
.timer on

-- person x (industry, start year), de-duplicated; US records with a valid year
CREATE TEMP TABLE pjy AS
SELECT DISTINCT
  PERSON_ID,
  COMPANY_INDUSTRY AS industry,
  CAST(substr(START_DATE,1,4) AS INT) AS yr
FROM read_parquet('data/interim/01_experience_us/experience_us.parquet')
WHERE START_DATE IS NOT NULL AND length(START_DATE) >= 4
  AND COMPANY_INDUSTRY IS NOT NULL
  AND CAST(substr(START_DATE,1,4) AS INT) BETWEEN 2005 AND 2024;

-- de-duplicated (person, skill), so that repeated rows do not inflate the counts
CREATE TEMP TABLE ps AS
SELECT DISTINCT PERSON_ID, SKILL
FROM read_parquet('data/interim/02_skill_us/skill_us.parquet')
WHERE SKILL IS NOT NULL AND SKILL <> '';

.print '=== 40: industry x year x skill person counts ==='
COPY (
  SELECT
    p.industry, p.yr, s.SKILL AS skill,
    COUNT(*) AS n_persons          -- (person,industry,yr) and (person,skill) are each unique -> COUNT(*) = number of persons
  FROM pjy p
  JOIN ps s ON p.PERSON_ID = s.PERSON_ID
  GROUP BY 1,2,3
  HAVING COUNT(*) >= 3             -- mild noise cut (the vocabulary is filtered further in Python)
) TO 'data/interim/40_industry_year_skill/iys.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

.print '=== 40: industry x year population ==='
COPY (
  SELECT industry, yr, COUNT(DISTINCT PERSON_ID) AS n_persons
  FROM pjy GROUP BY 1,2
) TO 'data/interim/40_industry_year_skill/iy_pop.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

.print '=== 40: global skill stats (for vocab + idf) ==='
COPY (
  SELECT
    s.SKILL AS skill,
    COUNT(DISTINCT s.PERSON_ID)                   AS n_persons_global,
    COUNT(DISTINCT p.industry)                    AS n_industries
  FROM ps s
  JOIN pjy p ON s.PERSON_ID = p.PERSON_ID
  GROUP BY 1
) TO 'data/interim/40_industry_year_skill/skill_global.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

.print '=== 40 done ==='
