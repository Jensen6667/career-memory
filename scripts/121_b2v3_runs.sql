-- 121: run-aware person x industry entry table for the taste control,
-- 20% person universe (hash(PERSON_ID)%10 IN (0,1), same as 107/114).
-- A "run" collapses a person's overlapping/contiguous spells in one industry:
-- sorted by start date, a spell opens a new run iff it starts strictly after
-- every earlier spell in that industry has ended (NULL end = ongoing = +inf,
-- so nothing after an open-ended spell ever opens a new run).
-- Flag downstream: candidate k at move time t carries "later taste" iff k
-- has a run start strictly after t. For the chosen destination (entered at t)
-- this requires leaving and re-entering; continuation spells within a run
-- do not count.
-- Output: outputs/121_b2v3/person_ind_runs.parquet
--   (PERSON_ID, ind, run_start, run_end; run_end NULL if any spell open-ended)
PRAGMA memory_limit='150GB';
PRAGMA threads=16;
PRAGMA temp_directory='/scratch/USER/shared/job_shared/.duckdb_tmp';

COPY (
  WITH sp AS (
    SELECT PERSON_ID, COMPANY_INDUSTRY AS ind,
           make_date(left(START_DATE,4)::INT,
             CASE WHEN length(START_DATE)>=7 THEN substr(START_DATE,6,2)::INT ELSE 1 END, 1) AS sd,
           CASE WHEN END_DATE IS NOT NULL AND length(END_DATE)>=4 THEN
             make_date(left(END_DATE,4)::INT,
               CASE WHEN length(END_DATE)>=7 THEN substr(END_DATE,6,2)::INT ELSE 1 END, 1)
           ELSE NULL END AS ed
    FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/01_experience_us/experience_us.parquet')
    WHERE START_DATE IS NOT NULL AND length(START_DATE)>=4
      AND COMPANY_INDUSTRY IS NOT NULL AND COMPANY_ID IS NOT NULL
      AND hash(PERSON_ID) % 10 IN (0, 1)
  ),
  flagged AS (
    SELECT PERSON_ID, ind, sd, ed,
      CASE WHEN max(COALESCE(ed, DATE '9999-01-01'))
                 OVER (PARTITION BY PERSON_ID, ind ORDER BY sd
                       ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) IS NULL
             OR sd > max(COALESCE(ed, DATE '9999-01-01'))
                 OVER (PARTITION BY PERSON_ID, ind ORDER BY sd
                       ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
           THEN 1 ELSE 0 END AS is_run_start
    FROM sp
  ),
  grp AS (
    SELECT *, sum(is_run_start) OVER (PARTITION BY PERSON_ID, ind ORDER BY sd
                                      ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS run_id
    FROM flagged
  )
  SELECT PERSON_ID, ind,
         min(sd) AS run_start,
         CASE WHEN bool_or(ed IS NULL) THEN NULL ELSE max(ed) END AS run_end
  FROM grp
  GROUP BY PERSON_ID, ind, run_id
) TO '/scratch/USER/shared/job_shared/outputs/121_b2v3/person_ind_runs.parquet'
  (FORMAT PARQUET, COMPRESSION ZSTD);

SELECT count(*) AS runs,
       approx_count_distinct(PERSON_ID) AS persons,
       avg(CASE WHEN run_end IS NULL THEN 1 ELSE 0 END) AS open_share
FROM read_parquet('/scratch/USER/shared/job_shared/outputs/121_b2v3/person_ind_runs.parquet');
