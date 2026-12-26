-- Individual trajectory features. Sample 5% of persons first, then window (LAG/row_number)
-- over just those persons' sequences.
PRAGMA memory_limit='16GB';
PRAGMA threads=8;
COPY (
  WITH base AS (
    SELECT PERSON_ID, from_year, to_year, from_industry, from_role, to_industry
    FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/50_transitions/transitions.parquet')
    WHERE from_industry IS NOT NULL AND to_industry IS NOT NULL AND from_role IS NOT NULL
      AND hash(PERSON_ID) % 20 = 0
  ),
  seq AS (
    SELECT *,
           LAG(from_industry) OVER (PARTITION BY PERSON_ID ORDER BY from_year, to_year) AS prev_industry,
           row_number()       OVER (PARTITION BY PERSON_ID ORDER BY from_year, to_year) AS step_num
    FROM base
  )
  SELECT PERSON_ID, to_year, from_industry, from_role,
         COALESCE(prev_industry, 'NONE') AS prev_industry, step_num, to_industry
  FROM seq
  WHERE to_year BETWEEN 2008 AND 2024
) TO '/scratch/USER/shared/job_shared/outputs/82_traj_features/feat.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
