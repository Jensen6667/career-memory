-- 157_clean_extracts.sql : the working samples, drawn from the cleaned transition table (95G)
-- with the rules of the scripts they replace, so that the fitting scripts run unchanged
-- (JOB_SAMPLE=_clean, _clean_b1, _clean_b2, _clean_b3; 5% extract in 95_e4_dated_clean/).
--   107_canonical_extract.sql  -> outputs/107_canonical_clean/      (parts 0-1, 10% of switches)
--   136_sample_b_extract.sql   -> outputs/107_canonical_clean_b{1,2,3}/ (parts 2-3, 4-5, 6-7)
--   95_e4_dated.sql            -> outputs/95_e4_dated_clean/moves_dated.parquet (5% of workers)
-- Run on the cluster from the project root: sbatch scripts/157_clean_extracts.slurm

CREATE OR REPLACE TEMP VIEW p01 AS
SELECT * FROM read_parquet(['outputs/95G_dated_clean/part_0.parquet', 'outputs/95G_dated_clean/part_1.parquet']);

COPY (
  SELECT PERSON_ID, i, j, cur_co, cur_role, nxt_co, nxt_role, sd, nxt_sd, year(nxt_sd) AS yr, prior
  FROM p01
  WHERE j IS NOT NULL AND j != i
    AND nxt_sd IS NOT NULL AND year(nxt_sd) BETWEEN 2008 AND 2024
    AND hash(PERSON_ID || strftime(nxt_sd, '%Y%m%d') || j) % 10 = 0
) TO 'outputs/107_canonical_clean/moves20.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

COPY (
  WITH sp AS (
    SELECT PERSON_ID, i AS ind, sd FROM p01
    UNION ALL
    SELECT PERSON_ID, j AS ind, nxt_sd FROM p01 WHERE j IS NOT NULL AND nxt_sd IS NOT NULL
  )
  SELECT PERSON_ID, ind, min(sd) AS first_sd FROM sp GROUP BY 1, 2
) TO 'outputs/107_canonical_clean/person_ind_firsts.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

COPY (
  SELECT i, j, count(*) AS F FROM p01
  WHERE j IS NOT NULL AND j != i AND nxt_sd IS NOT NULL AND year(nxt_sd) BETWEEN 2008 AND 2024
  GROUP BY 1, 2
) TO 'outputs/107_canonical_clean/flows_0824.csv' (FORMAT CSV, HEADER);

-- ---------------------------------------------------------------- b1
CREATE OR REPLACE TEMP VIEW sh AS
SELECT * FROM read_parquet(['outputs/95G_dated_clean/part_2.parquet', 'outputs/95G_dated_clean/part_3.parquet']);
COPY (
  SELECT PERSON_ID, i, j, cur_co, cur_role, nxt_co, nxt_role, sd, nxt_sd, year(nxt_sd) AS yr, prior
  FROM sh
  WHERE j IS NOT NULL AND j != i AND nxt_sd IS NOT NULL AND year(nxt_sd) BETWEEN 2008 AND 2024
    AND hash('b1' || PERSON_ID || strftime(nxt_sd, '%Y%m%d') || j) % 10 = 0
) TO 'outputs/107_canonical_clean_b1/moves20.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
COPY (
  SELECT i, j, count(*) AS F FROM sh
  WHERE j IS NOT NULL AND j != i AND nxt_sd IS NOT NULL AND year(nxt_sd) BETWEEN 2008 AND 2024 GROUP BY 1, 2
) TO 'outputs/107_canonical_clean_b1/flows_0824.csv' (FORMAT CSV, HEADER);

-- ---------------------------------------------------------------- b2
CREATE OR REPLACE TEMP VIEW sh AS
SELECT * FROM read_parquet(['outputs/95G_dated_clean/part_4.parquet', 'outputs/95G_dated_clean/part_5.parquet']);
COPY (
  SELECT PERSON_ID, i, j, cur_co, cur_role, nxt_co, nxt_role, sd, nxt_sd, year(nxt_sd) AS yr, prior
  FROM sh
  WHERE j IS NOT NULL AND j != i AND nxt_sd IS NOT NULL AND year(nxt_sd) BETWEEN 2008 AND 2024
    AND hash('b2' || PERSON_ID || strftime(nxt_sd, '%Y%m%d') || j) % 10 = 0
) TO 'outputs/107_canonical_clean_b2/moves20.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
COPY (
  SELECT i, j, count(*) AS F FROM sh
  WHERE j IS NOT NULL AND j != i AND nxt_sd IS NOT NULL AND year(nxt_sd) BETWEEN 2008 AND 2024 GROUP BY 1, 2
) TO 'outputs/107_canonical_clean_b2/flows_0824.csv' (FORMAT CSV, HEADER);

-- ---------------------------------------------------------------- b3
CREATE OR REPLACE TEMP VIEW sh AS
SELECT * FROM read_parquet(['outputs/95G_dated_clean/part_6.parquet', 'outputs/95G_dated_clean/part_7.parquet']);
COPY (
  SELECT PERSON_ID, i, j, cur_co, cur_role, nxt_co, nxt_role, sd, nxt_sd, year(nxt_sd) AS yr, prior
  FROM sh
  WHERE j IS NOT NULL AND j != i AND nxt_sd IS NOT NULL AND year(nxt_sd) BETWEEN 2008 AND 2024
    AND hash('b3' || PERSON_ID || strftime(nxt_sd, '%Y%m%d') || j) % 10 = 0
) TO 'outputs/107_canonical_clean_b3/moves20.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
COPY (
  SELECT i, j, count(*) AS F FROM sh
  WHERE j IS NOT NULL AND j != i AND nxt_sd IS NOT NULL AND year(nxt_sd) BETWEEN 2008 AND 2024 GROUP BY 1, 2
) TO 'outputs/107_canonical_clean_b3/flows_0824.csv' (FORMAT CSV, HEADER);

-- ---------------------------------------------------------------- 5% of workers (all of them are in part 0)
COPY (
  SELECT * FROM read_parquet('outputs/95G_dated_clean/part_0.parquet') WHERE hash(PERSON_ID) % 20 = 0
) TO 'outputs/95_e4_dated_clean/moves_dated.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

SELECT 'canonical' AS sample, count(*) AS switches, count(DISTINCT PERSON_ID) AS persons FROM read_parquet('outputs/107_canonical_clean/moves20.parquet')
UNION ALL SELECT 'b1', count(*), count(DISTINCT PERSON_ID) FROM read_parquet('outputs/107_canonical_clean_b1/moves20.parquet')
UNION ALL SELECT 'b2', count(*), count(DISTINCT PERSON_ID) FROM read_parquet('outputs/107_canonical_clean_b2/moves20.parquet')
UNION ALL SELECT 'b3', count(*), count(DISTINCT PERSON_ID) FROM read_parquet('outputs/107_canonical_clean_b3/moves20.parquet')
UNION ALL SELECT '5pct transitions', count(*), count(DISTINCT PERSON_ID) FROM read_parquet('outputs/95_e4_dated_clean/moves_dated.parquet');
