-- 136_sample_b_extract.sql  (robustness experiment B)
--   Same extraction as 107_canonical_extract.sql, on a different 20% person shard of
--   95F_dated_full with a different switch-sampling salt. The slurm wrapper replaces
--   __TAG__ (b1/b2/b3), __PA__/__PB__ (the two part numbers) before running.
--     b1 = parts 2-3,  b2 = parts 4-5,  b3 = parts 6-7      (canonical 107 = parts 0-1)
--   Outputs (outputs/107_canonical___TAG__/):
--     moves20.parquet   ~2M sampled industry switches, dest year 2008-2024, prior STRUCT list kept
--     flows_0824.csv    pooled 2008-2024 switch flows of the shard (menu pools, 147 frame)
--   person_ind_firsts is not extracted: the later-entry taste control is outside experiment B.
PRAGMA memory_limit='150GB';
PRAGMA threads=16;
PRAGMA temp_directory='/scratch/USER/shared/job_shared/.duckdb_tmp';

CREATE TEMP VIEW shard AS
SELECT * FROM read_parquet(['/scratch/USER/shared/job_shared/outputs/95F_dated_full/part___PA__.parquet',
                            '/scratch/USER/shared/job_shared/outputs/95F_dated_full/part___PB__.parquet']);

COPY (
  SELECT PERSON_ID, i, j, cur_co, cur_role, nxt_co, nxt_role, sd, nxt_sd,
         year(nxt_sd) AS yr, prior
  FROM shard
  WHERE j IS NOT NULL AND j != i
    AND nxt_sd IS NOT NULL AND year(nxt_sd) BETWEEN 2008 AND 2024
    AND hash('__TAG__' || PERSON_ID || strftime(nxt_sd, '%Y%m%d') || j) % 10 = 0
) TO '/scratch/USER/shared/job_shared/outputs/107_canonical___TAG__/moves20.parquet'
  (FORMAT PARQUET, COMPRESSION ZSTD);

.mode csv
.once /scratch/USER/shared/job_shared/outputs/107_canonical___TAG__/flows_0824.csv
SELECT i, j, COUNT(*) AS F
FROM shard
WHERE j IS NOT NULL AND j != i
  AND nxt_sd IS NOT NULL AND year(nxt_sd) BETWEEN 2008 AND 2024
GROUP BY 1, 2;

SELECT '__TAG__' AS shard,
       (SELECT COUNT(*) FROM read_parquet('/scratch/USER/shared/job_shared/outputs/107_canonical___TAG__/moves20.parquet')) AS sampled_moves,
       (SELECT COUNT(DISTINCT PERSON_ID) FROM read_parquet('/scratch/USER/shared/job_shared/outputs/107_canonical___TAG__/moves20.parquet')) AS persons;
