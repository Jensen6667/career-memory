-- 107_canonical_extract.sql
--   Extraction for the canonical fits (clogit family + EPR kernels + role
--   kernels), all on the 2008-2024 window and the fixed 147-industry distance frame.
--   Universe: parts 0-1 of 95F_dated_full = 20% of persons, full population build.
--   Outputs (outputs/107_canonical/):
--     moves20.parquet          ~2M sampled industry switches, dest year 2008-2024,
--                              with the full prior-spell STRUCT list retained
--     person_ind_firsts.parquet person x industry first-start dates (for the
--                              future-industry taste control)
--     flows_0824.csv           pooled 2008-2024 switch flows (menu pools, 147 frame)
PRAGMA memory_limit='150GB';
PRAGMA threads=16;
PRAGMA temp_directory='/scratch/USER/shared/job_shared/.duckdb_tmp';

CREATE TEMP VIEW parts01 AS
SELECT * FROM read_parquet(['/scratch/USER/shared/job_shared/outputs/95F_dated_full/part_0.parquet',
                            '/scratch/USER/shared/job_shared/outputs/95F_dated_full/part_1.parquet']);

COPY (
  SELECT PERSON_ID, i, j, cur_co, cur_role, nxt_co, nxt_role, sd, nxt_sd,
         year(nxt_sd) AS yr, prior
  FROM parts01
  WHERE j IS NOT NULL AND j != i
    AND nxt_sd IS NOT NULL AND year(nxt_sd) BETWEEN 2008 AND 2024
    AND hash(PERSON_ID || strftime(nxt_sd, '%Y%m%d') || j) % 10 = 0
) TO '/scratch/USER/shared/job_shared/outputs/107_canonical/moves20.parquet'
  (FORMAT PARQUET, COMPRESSION ZSTD);

COPY (
  WITH sp AS (
    SELECT PERSON_ID, i AS ind, sd FROM parts01
    UNION ALL
    SELECT PERSON_ID, j AS ind, nxt_sd FROM parts01 WHERE j IS NOT NULL AND nxt_sd IS NOT NULL
  )
  SELECT PERSON_ID, ind, min(sd) AS first_sd FROM sp GROUP BY 1, 2
) TO '/scratch/USER/shared/job_shared/outputs/107_canonical/person_ind_firsts.parquet'
  (FORMAT PARQUET, COMPRESSION ZSTD);

.mode csv
.once /scratch/USER/shared/job_shared/outputs/107_canonical/flows_0824.csv
SELECT i, j, COUNT(*) AS F
FROM parts01
WHERE j IS NOT NULL AND j != i
  AND nxt_sd IS NOT NULL AND year(nxt_sd) BETWEEN 2008 AND 2024
GROUP BY 1, 2;

SELECT (SELECT COUNT(*) FROM read_parquet('/scratch/USER/shared/job_shared/outputs/107_canonical/moves20.parquet')) AS sampled_moves,
       (SELECT COUNT(*) FROM read_parquet('/scratch/USER/shared/job_shared/outputs/107_canonical/person_ind_firsts.parquet')) AS person_ind_rows;
