-- 114: two small extractions for the gate refits (any-later-start + edu-match),
-- 20% person universe (parts 0-1 of 95F = hash(PERSON_ID)%10 IN (0,1)).
-- Outputs (outputs/114_gates/):
--   person_ind_starts.parquet : distinct (PERSON_ID, ind, sd) -- every industry start,
--                               so "holds k at any spell starting after this move" is
--                               computable locally.
--   person_major20.parquet    : one major per person (83's join, 20% filter).
PRAGMA memory_limit='150GB';
PRAGMA threads=16;
PRAGMA temp_directory='/scratch/USER/shared/job_shared/.duckdb_tmp';

CREATE TEMP VIEW parts01 AS
SELECT * FROM read_parquet(['/scratch/USER/shared/job_shared/outputs/95F_dated_full/part_0.parquet',
                            '/scratch/USER/shared/job_shared/outputs/95F_dated_full/part_1.parquet']);

COPY (
  SELECT DISTINCT PERSON_ID, ind, sd FROM (
    SELECT PERSON_ID, i AS ind, sd FROM parts01
    UNION ALL
    SELECT PERSON_ID, j AS ind, nxt_sd FROM parts01 WHERE j IS NOT NULL AND nxt_sd IS NOT NULL
  )
) TO '/scratch/USER/shared/job_shared/outputs/114_gates/person_ind_starts.parquet'
  (FORMAT PARQUET, COMPRESSION ZSTD);

COPY (
  SELECT PERSON_ID, any_value(major) AS major
  FROM (
    SELECT ed.PERSON_ID, lower(trim(mj.MAJOR)) AS major
    FROM (SELECT CAST(ID AS VARCHAR) AS eid, PERSON_ID
          FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/03_education_us/*.parquet')
          WHERE hash(PERSON_ID) % 10 IN (0, 1)) ed
    JOIN (SELECT CAST(EDUCATION_ID AS VARCHAR) AS eid, MAJOR
          FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/04_major_us/*.parquet')
          WHERE MAJOR IS NOT NULL) mj USING (eid)
  )
  GROUP BY PERSON_ID
) TO '/scratch/USER/shared/job_shared/outputs/114_gates/person_major20.parquet'
  (FORMAT PARQUET, COMPRESSION ZSTD);

SELECT (SELECT count(*) FROM read_parquet('/scratch/USER/shared/job_shared/outputs/114_gates/person_ind_starts.parquet')) AS ind_start_rows,
       (SELECT count(*) FROM read_parquet('/scratch/USER/shared/job_shared/outputs/114_gates/person_major20.parquet')) AS persons_with_major;
