-- 95F: full-population dated choice-set rebuild (100% persons), sharded 10x.
-- Mirrors scripts/95_e4_dated.sql, but loops hash(PERSON_ID)%10 = 0..9 so the
-- window array_agg(prior STRUCT) never holds more than 10% of persons at once.
-- Each pass writes outputs/95F_dated_full/part_N.parquet (same schema as 5% moves_dated).
-- Persons are hash-sharded, so every person's rows live entirely inside one part
-- (97_full_aggregates.py relies on that, not on row order).
--
-- Two extra per-shard outputs (lead-window pass, no array_agg):
--   pnew_part_N.parquet  : (def, S, n, n_new) P_new-by-S under def A (industry switches only)
--                          and def B (all moves incl. same-industry), on the
--                          50_annual_transitions + 82_traj_features universe (spell yr 1995-2025,
--                          COMPANY_ID not required, from_role NOT NULL, to_year 2008-2024).
--   immob_part_N.parquet : per modal industry, persons with >=3 qualifying steps and how many
--                          never switch (bool_and(from_ind = to_ind)).
--   These exist because moves_dated cannot recover persons who never industry-switch and never
--   role-change (they have zero qualifying moves).
--
-- Memory: each 10% shard is ~2x the load of the 5% run (which fit in 100GB).
-- If a pass OOMs, split further (hash%20, 20 parts) - schema stays the same.
PRAGMA memory_limit='150GB';
PRAGMA threads=16;
PRAGMA temp_directory='/scratch/USER/shared/job_shared/.duckdb_tmp';

-- ============================ shard 0: dated moves ============================
COPY (
  WITH sp AS (
    SELECT PERSON_ID, COMPANY_INDUSTRY AS ind, COMPANY_ID AS co, TITLE_ROLE AS role,
           make_date(left(START_DATE,4)::INT,
             CASE WHEN length(START_DATE)>=7 THEN substr(START_DATE,6,2)::INT ELSE 1 END, 1) AS sd,
           CASE WHEN END_DATE IS NOT NULL AND length(END_DATE)>=4 THEN
             make_date(left(END_DATE,4)::INT,
               CASE WHEN length(END_DATE)>=7 THEN substr(END_DATE,6,2)::INT ELSE 1 END, 1)
           ELSE NULL END AS ed
    FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/01_experience_us/experience_us.parquet')
    WHERE START_DATE IS NOT NULL AND length(START_DATE)>=4
      AND COMPANY_INDUSTRY IS NOT NULL AND COMPANY_ID IS NOT NULL
      AND hash(PERSON_ID) % 10 = 0
  ),
  ordd AS (
    SELECT PERSON_ID, ind, co, role, sd, ed,
      array_agg(struct_pack(ind:=ind, co:=co, role:=role, sd:=sd, ed:=ed))
        OVER (PARTITION BY PERSON_ID ORDER BY sd, ind
              ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prior,
      lead(ind)  OVER w AS j,
      lead(co)   OVER w AS nxt_co,
      lead(role) OVER w AS nxt_role,
      lead(sd)   OVER w AS nxt_sd
    FROM sp
    WINDOW w AS (PARTITION BY PERSON_ID ORDER BY sd, ind)
  )
  SELECT PERSON_ID, ind AS i, j, co AS cur_co, role AS cur_role, sd, ed,
         nxt_co, nxt_role, nxt_sd, prior
  FROM ordd
  WHERE j IS NOT NULL
    AND (j != ind OR (role IS NOT NULL AND nxt_role IS NOT NULL AND nxt_role != role))
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/part_0.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

-- shard 0: traj-universe step table (replicates 50_annual_transitions pairing + 82 filters)
CREATE OR REPLACE TEMP TABLE steps AS (
  WITH sp2 AS (
    SELECT PERSON_ID, COMPANY_INDUSTRY AS ind, TITLE_ROLE AS role,
           CAST(substr(START_DATE,1,4) AS INT) AS yr, START_DATE, ID
    FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/01_experience_us/experience_us.parquet')
    WHERE START_DATE IS NOT NULL AND length(START_DATE)>=4
      AND COMPANY_INDUSTRY IS NOT NULL
      AND CAST(substr(START_DATE,1,4) AS INT) BETWEEN 1995 AND 2025
      AND hash(PERSON_ID) % 10 = 0
  ),
  pairs AS (
    SELECT PERSON_ID, ind AS from_ind, role AS from_role, yr AS from_yr,
           lead(ind) OVER w AS to_ind, lead(yr) OVER w AS to_yr,
           row_number() OVER w AS rn
    FROM sp2 WINDOW w AS (PARTITION BY PERSON_ID ORDER BY START_DATE, ID)
  )
  SELECT PERSON_ID, from_ind, to_ind,
         row_number() OVER (PARTITION BY PERSON_ID ORDER BY from_yr, to_yr, rn) AS k
  FROM pairs
  WHERE to_ind IS NOT NULL AND to_yr BETWEEN 2008 AND 2024 AND from_role IS NOT NULL
);

CREATE OR REPLACE TEMP TABLE st1 AS (
  WITH stream AS (
    SELECT PERSON_ID, 0 AS pos, from_ind AS ind, NULL::VARCHAR AS own_from
    FROM steps WHERE k = 1
    UNION ALL
    SELECT PERSON_ID, k AS pos, to_ind AS ind, from_ind AS own_from FROM steps
  )
  SELECT PERSON_ID, pos, ind, own_from,
         (row_number() OVER (PARTITION BY PERSON_ID, ind ORDER BY pos) = 1)::INT AS first_occ
  FROM stream
);

COPY (
  WITH st2 AS (
    SELECT *, sum(first_occ) OVER (PARTITION BY PERSON_ID ORDER BY pos) AS S_after
    FROM st1
  )
  SELECT 'B' AS def, (S_after - first_occ) AS S, count(*) AS n, sum(first_occ) AS n_new
  FROM st2 WHERE pos > 0 GROUP BY 2
  UNION ALL
  SELECT 'A' AS def, (S_after - first_occ) AS S, count(*) AS n, sum(first_occ) AS n_new
  FROM st2 WHERE pos > 0 AND ind != own_from GROUP BY 2
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/pnew_part_0.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

COPY (
  WITH per AS (
    SELECT PERSON_ID, count(*) AS n_steps,
           bool_and(from_ind = to_ind) AS never_switch,
           mode(from_ind) AS modal_ind
    FROM steps GROUP BY 1
  )
  SELECT modal_ind, count(*) AS n_3plus, sum(never_switch::INT) AS n_never
  FROM per WHERE n_steps >= 3 GROUP BY 1
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/immob_part_0.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
DROP TABLE st1; DROP TABLE steps;

-- ============================ shard 1: dated moves ============================
COPY (
  WITH sp AS (
    SELECT PERSON_ID, COMPANY_INDUSTRY AS ind, COMPANY_ID AS co, TITLE_ROLE AS role,
           make_date(left(START_DATE,4)::INT,
             CASE WHEN length(START_DATE)>=7 THEN substr(START_DATE,6,2)::INT ELSE 1 END, 1) AS sd,
           CASE WHEN END_DATE IS NOT NULL AND length(END_DATE)>=4 THEN
             make_date(left(END_DATE,4)::INT,
               CASE WHEN length(END_DATE)>=7 THEN substr(END_DATE,6,2)::INT ELSE 1 END, 1)
           ELSE NULL END AS ed
    FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/01_experience_us/experience_us.parquet')
    WHERE START_DATE IS NOT NULL AND length(START_DATE)>=4
      AND COMPANY_INDUSTRY IS NOT NULL AND COMPANY_ID IS NOT NULL
      AND hash(PERSON_ID) % 10 = 1
  ),
  ordd AS (
    SELECT PERSON_ID, ind, co, role, sd, ed,
      array_agg(struct_pack(ind:=ind, co:=co, role:=role, sd:=sd, ed:=ed))
        OVER (PARTITION BY PERSON_ID ORDER BY sd, ind
              ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prior,
      lead(ind)  OVER w AS j,
      lead(co)   OVER w AS nxt_co,
      lead(role) OVER w AS nxt_role,
      lead(sd)   OVER w AS nxt_sd
    FROM sp
    WINDOW w AS (PARTITION BY PERSON_ID ORDER BY sd, ind)
  )
  SELECT PERSON_ID, ind AS i, j, co AS cur_co, role AS cur_role, sd, ed,
         nxt_co, nxt_role, nxt_sd, prior
  FROM ordd
  WHERE j IS NOT NULL
    AND (j != ind OR (role IS NOT NULL AND nxt_role IS NOT NULL AND nxt_role != role))
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/part_1.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

-- shard 1: traj-universe step table (replicates 50_annual_transitions pairing + 82 filters)
CREATE OR REPLACE TEMP TABLE steps AS (
  WITH sp2 AS (
    SELECT PERSON_ID, COMPANY_INDUSTRY AS ind, TITLE_ROLE AS role,
           CAST(substr(START_DATE,1,4) AS INT) AS yr, START_DATE, ID
    FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/01_experience_us/experience_us.parquet')
    WHERE START_DATE IS NOT NULL AND length(START_DATE)>=4
      AND COMPANY_INDUSTRY IS NOT NULL
      AND CAST(substr(START_DATE,1,4) AS INT) BETWEEN 1995 AND 2025
      AND hash(PERSON_ID) % 10 = 1
  ),
  pairs AS (
    SELECT PERSON_ID, ind AS from_ind, role AS from_role, yr AS from_yr,
           lead(ind) OVER w AS to_ind, lead(yr) OVER w AS to_yr,
           row_number() OVER w AS rn
    FROM sp2 WINDOW w AS (PARTITION BY PERSON_ID ORDER BY START_DATE, ID)
  )
  SELECT PERSON_ID, from_ind, to_ind,
         row_number() OVER (PARTITION BY PERSON_ID ORDER BY from_yr, to_yr, rn) AS k
  FROM pairs
  WHERE to_ind IS NOT NULL AND to_yr BETWEEN 2008 AND 2024 AND from_role IS NOT NULL
);

CREATE OR REPLACE TEMP TABLE st1 AS (
  WITH stream AS (
    SELECT PERSON_ID, 0 AS pos, from_ind AS ind, NULL::VARCHAR AS own_from
    FROM steps WHERE k = 1
    UNION ALL
    SELECT PERSON_ID, k AS pos, to_ind AS ind, from_ind AS own_from FROM steps
  )
  SELECT PERSON_ID, pos, ind, own_from,
         (row_number() OVER (PARTITION BY PERSON_ID, ind ORDER BY pos) = 1)::INT AS first_occ
  FROM stream
);

COPY (
  WITH st2 AS (
    SELECT *, sum(first_occ) OVER (PARTITION BY PERSON_ID ORDER BY pos) AS S_after
    FROM st1
  )
  SELECT 'B' AS def, (S_after - first_occ) AS S, count(*) AS n, sum(first_occ) AS n_new
  FROM st2 WHERE pos > 0 GROUP BY 2
  UNION ALL
  SELECT 'A' AS def, (S_after - first_occ) AS S, count(*) AS n, sum(first_occ) AS n_new
  FROM st2 WHERE pos > 0 AND ind != own_from GROUP BY 2
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/pnew_part_1.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

COPY (
  WITH per AS (
    SELECT PERSON_ID, count(*) AS n_steps,
           bool_and(from_ind = to_ind) AS never_switch,
           mode(from_ind) AS modal_ind
    FROM steps GROUP BY 1
  )
  SELECT modal_ind, count(*) AS n_3plus, sum(never_switch::INT) AS n_never
  FROM per WHERE n_steps >= 3 GROUP BY 1
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/immob_part_1.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
DROP TABLE st1; DROP TABLE steps;

-- ============================ shard 2: dated moves ============================
COPY (
  WITH sp AS (
    SELECT PERSON_ID, COMPANY_INDUSTRY AS ind, COMPANY_ID AS co, TITLE_ROLE AS role,
           make_date(left(START_DATE,4)::INT,
             CASE WHEN length(START_DATE)>=7 THEN substr(START_DATE,6,2)::INT ELSE 1 END, 1) AS sd,
           CASE WHEN END_DATE IS NOT NULL AND length(END_DATE)>=4 THEN
             make_date(left(END_DATE,4)::INT,
               CASE WHEN length(END_DATE)>=7 THEN substr(END_DATE,6,2)::INT ELSE 1 END, 1)
           ELSE NULL END AS ed
    FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/01_experience_us/experience_us.parquet')
    WHERE START_DATE IS NOT NULL AND length(START_DATE)>=4
      AND COMPANY_INDUSTRY IS NOT NULL AND COMPANY_ID IS NOT NULL
      AND hash(PERSON_ID) % 10 = 2
  ),
  ordd AS (
    SELECT PERSON_ID, ind, co, role, sd, ed,
      array_agg(struct_pack(ind:=ind, co:=co, role:=role, sd:=sd, ed:=ed))
        OVER (PARTITION BY PERSON_ID ORDER BY sd, ind
              ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prior,
      lead(ind)  OVER w AS j,
      lead(co)   OVER w AS nxt_co,
      lead(role) OVER w AS nxt_role,
      lead(sd)   OVER w AS nxt_sd
    FROM sp
    WINDOW w AS (PARTITION BY PERSON_ID ORDER BY sd, ind)
  )
  SELECT PERSON_ID, ind AS i, j, co AS cur_co, role AS cur_role, sd, ed,
         nxt_co, nxt_role, nxt_sd, prior
  FROM ordd
  WHERE j IS NOT NULL
    AND (j != ind OR (role IS NOT NULL AND nxt_role IS NOT NULL AND nxt_role != role))
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/part_2.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

-- shard 2: traj-universe step table (replicates 50_annual_transitions pairing + 82 filters)
CREATE OR REPLACE TEMP TABLE steps AS (
  WITH sp2 AS (
    SELECT PERSON_ID, COMPANY_INDUSTRY AS ind, TITLE_ROLE AS role,
           CAST(substr(START_DATE,1,4) AS INT) AS yr, START_DATE, ID
    FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/01_experience_us/experience_us.parquet')
    WHERE START_DATE IS NOT NULL AND length(START_DATE)>=4
      AND COMPANY_INDUSTRY IS NOT NULL
      AND CAST(substr(START_DATE,1,4) AS INT) BETWEEN 1995 AND 2025
      AND hash(PERSON_ID) % 10 = 2
  ),
  pairs AS (
    SELECT PERSON_ID, ind AS from_ind, role AS from_role, yr AS from_yr,
           lead(ind) OVER w AS to_ind, lead(yr) OVER w AS to_yr,
           row_number() OVER w AS rn
    FROM sp2 WINDOW w AS (PARTITION BY PERSON_ID ORDER BY START_DATE, ID)
  )
  SELECT PERSON_ID, from_ind, to_ind,
         row_number() OVER (PARTITION BY PERSON_ID ORDER BY from_yr, to_yr, rn) AS k
  FROM pairs
  WHERE to_ind IS NOT NULL AND to_yr BETWEEN 2008 AND 2024 AND from_role IS NOT NULL
);

CREATE OR REPLACE TEMP TABLE st1 AS (
  WITH stream AS (
    SELECT PERSON_ID, 0 AS pos, from_ind AS ind, NULL::VARCHAR AS own_from
    FROM steps WHERE k = 1
    UNION ALL
    SELECT PERSON_ID, k AS pos, to_ind AS ind, from_ind AS own_from FROM steps
  )
  SELECT PERSON_ID, pos, ind, own_from,
         (row_number() OVER (PARTITION BY PERSON_ID, ind ORDER BY pos) = 1)::INT AS first_occ
  FROM stream
);

COPY (
  WITH st2 AS (
    SELECT *, sum(first_occ) OVER (PARTITION BY PERSON_ID ORDER BY pos) AS S_after
    FROM st1
  )
  SELECT 'B' AS def, (S_after - first_occ) AS S, count(*) AS n, sum(first_occ) AS n_new
  FROM st2 WHERE pos > 0 GROUP BY 2
  UNION ALL
  SELECT 'A' AS def, (S_after - first_occ) AS S, count(*) AS n, sum(first_occ) AS n_new
  FROM st2 WHERE pos > 0 AND ind != own_from GROUP BY 2
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/pnew_part_2.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

COPY (
  WITH per AS (
    SELECT PERSON_ID, count(*) AS n_steps,
           bool_and(from_ind = to_ind) AS never_switch,
           mode(from_ind) AS modal_ind
    FROM steps GROUP BY 1
  )
  SELECT modal_ind, count(*) AS n_3plus, sum(never_switch::INT) AS n_never
  FROM per WHERE n_steps >= 3 GROUP BY 1
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/immob_part_2.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
DROP TABLE st1; DROP TABLE steps;

-- ============================ shard 3: dated moves ============================
COPY (
  WITH sp AS (
    SELECT PERSON_ID, COMPANY_INDUSTRY AS ind, COMPANY_ID AS co, TITLE_ROLE AS role,
           make_date(left(START_DATE,4)::INT,
             CASE WHEN length(START_DATE)>=7 THEN substr(START_DATE,6,2)::INT ELSE 1 END, 1) AS sd,
           CASE WHEN END_DATE IS NOT NULL AND length(END_DATE)>=4 THEN
             make_date(left(END_DATE,4)::INT,
               CASE WHEN length(END_DATE)>=7 THEN substr(END_DATE,6,2)::INT ELSE 1 END, 1)
           ELSE NULL END AS ed
    FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/01_experience_us/experience_us.parquet')
    WHERE START_DATE IS NOT NULL AND length(START_DATE)>=4
      AND COMPANY_INDUSTRY IS NOT NULL AND COMPANY_ID IS NOT NULL
      AND hash(PERSON_ID) % 10 = 3
  ),
  ordd AS (
    SELECT PERSON_ID, ind, co, role, sd, ed,
      array_agg(struct_pack(ind:=ind, co:=co, role:=role, sd:=sd, ed:=ed))
        OVER (PARTITION BY PERSON_ID ORDER BY sd, ind
              ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prior,
      lead(ind)  OVER w AS j,
      lead(co)   OVER w AS nxt_co,
      lead(role) OVER w AS nxt_role,
      lead(sd)   OVER w AS nxt_sd
    FROM sp
    WINDOW w AS (PARTITION BY PERSON_ID ORDER BY sd, ind)
  )
  SELECT PERSON_ID, ind AS i, j, co AS cur_co, role AS cur_role, sd, ed,
         nxt_co, nxt_role, nxt_sd, prior
  FROM ordd
  WHERE j IS NOT NULL
    AND (j != ind OR (role IS NOT NULL AND nxt_role IS NOT NULL AND nxt_role != role))
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/part_3.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

-- shard 3: traj-universe step table (replicates 50_annual_transitions pairing + 82 filters)
CREATE OR REPLACE TEMP TABLE steps AS (
  WITH sp2 AS (
    SELECT PERSON_ID, COMPANY_INDUSTRY AS ind, TITLE_ROLE AS role,
           CAST(substr(START_DATE,1,4) AS INT) AS yr, START_DATE, ID
    FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/01_experience_us/experience_us.parquet')
    WHERE START_DATE IS NOT NULL AND length(START_DATE)>=4
      AND COMPANY_INDUSTRY IS NOT NULL
      AND CAST(substr(START_DATE,1,4) AS INT) BETWEEN 1995 AND 2025
      AND hash(PERSON_ID) % 10 = 3
  ),
  pairs AS (
    SELECT PERSON_ID, ind AS from_ind, role AS from_role, yr AS from_yr,
           lead(ind) OVER w AS to_ind, lead(yr) OVER w AS to_yr,
           row_number() OVER w AS rn
    FROM sp2 WINDOW w AS (PARTITION BY PERSON_ID ORDER BY START_DATE, ID)
  )
  SELECT PERSON_ID, from_ind, to_ind,
         row_number() OVER (PARTITION BY PERSON_ID ORDER BY from_yr, to_yr, rn) AS k
  FROM pairs
  WHERE to_ind IS NOT NULL AND to_yr BETWEEN 2008 AND 2024 AND from_role IS NOT NULL
);

CREATE OR REPLACE TEMP TABLE st1 AS (
  WITH stream AS (
    SELECT PERSON_ID, 0 AS pos, from_ind AS ind, NULL::VARCHAR AS own_from
    FROM steps WHERE k = 1
    UNION ALL
    SELECT PERSON_ID, k AS pos, to_ind AS ind, from_ind AS own_from FROM steps
  )
  SELECT PERSON_ID, pos, ind, own_from,
         (row_number() OVER (PARTITION BY PERSON_ID, ind ORDER BY pos) = 1)::INT AS first_occ
  FROM stream
);

COPY (
  WITH st2 AS (
    SELECT *, sum(first_occ) OVER (PARTITION BY PERSON_ID ORDER BY pos) AS S_after
    FROM st1
  )
  SELECT 'B' AS def, (S_after - first_occ) AS S, count(*) AS n, sum(first_occ) AS n_new
  FROM st2 WHERE pos > 0 GROUP BY 2
  UNION ALL
  SELECT 'A' AS def, (S_after - first_occ) AS S, count(*) AS n, sum(first_occ) AS n_new
  FROM st2 WHERE pos > 0 AND ind != own_from GROUP BY 2
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/pnew_part_3.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

COPY (
  WITH per AS (
    SELECT PERSON_ID, count(*) AS n_steps,
           bool_and(from_ind = to_ind) AS never_switch,
           mode(from_ind) AS modal_ind
    FROM steps GROUP BY 1
  )
  SELECT modal_ind, count(*) AS n_3plus, sum(never_switch::INT) AS n_never
  FROM per WHERE n_steps >= 3 GROUP BY 1
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/immob_part_3.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
DROP TABLE st1; DROP TABLE steps;

-- ============================ shard 4: dated moves ============================
COPY (
  WITH sp AS (
    SELECT PERSON_ID, COMPANY_INDUSTRY AS ind, COMPANY_ID AS co, TITLE_ROLE AS role,
           make_date(left(START_DATE,4)::INT,
             CASE WHEN length(START_DATE)>=7 THEN substr(START_DATE,6,2)::INT ELSE 1 END, 1) AS sd,
           CASE WHEN END_DATE IS NOT NULL AND length(END_DATE)>=4 THEN
             make_date(left(END_DATE,4)::INT,
               CASE WHEN length(END_DATE)>=7 THEN substr(END_DATE,6,2)::INT ELSE 1 END, 1)
           ELSE NULL END AS ed
    FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/01_experience_us/experience_us.parquet')
    WHERE START_DATE IS NOT NULL AND length(START_DATE)>=4
      AND COMPANY_INDUSTRY IS NOT NULL AND COMPANY_ID IS NOT NULL
      AND hash(PERSON_ID) % 10 = 4
  ),
  ordd AS (
    SELECT PERSON_ID, ind, co, role, sd, ed,
      array_agg(struct_pack(ind:=ind, co:=co, role:=role, sd:=sd, ed:=ed))
        OVER (PARTITION BY PERSON_ID ORDER BY sd, ind
              ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prior,
      lead(ind)  OVER w AS j,
      lead(co)   OVER w AS nxt_co,
      lead(role) OVER w AS nxt_role,
      lead(sd)   OVER w AS nxt_sd
    FROM sp
    WINDOW w AS (PARTITION BY PERSON_ID ORDER BY sd, ind)
  )
  SELECT PERSON_ID, ind AS i, j, co AS cur_co, role AS cur_role, sd, ed,
         nxt_co, nxt_role, nxt_sd, prior
  FROM ordd
  WHERE j IS NOT NULL
    AND (j != ind OR (role IS NOT NULL AND nxt_role IS NOT NULL AND nxt_role != role))
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/part_4.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

-- shard 4: traj-universe step table (replicates 50_annual_transitions pairing + 82 filters)
CREATE OR REPLACE TEMP TABLE steps AS (
  WITH sp2 AS (
    SELECT PERSON_ID, COMPANY_INDUSTRY AS ind, TITLE_ROLE AS role,
           CAST(substr(START_DATE,1,4) AS INT) AS yr, START_DATE, ID
    FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/01_experience_us/experience_us.parquet')
    WHERE START_DATE IS NOT NULL AND length(START_DATE)>=4
      AND COMPANY_INDUSTRY IS NOT NULL
      AND CAST(substr(START_DATE,1,4) AS INT) BETWEEN 1995 AND 2025
      AND hash(PERSON_ID) % 10 = 4
  ),
  pairs AS (
    SELECT PERSON_ID, ind AS from_ind, role AS from_role, yr AS from_yr,
           lead(ind) OVER w AS to_ind, lead(yr) OVER w AS to_yr,
           row_number() OVER w AS rn
    FROM sp2 WINDOW w AS (PARTITION BY PERSON_ID ORDER BY START_DATE, ID)
  )
  SELECT PERSON_ID, from_ind, to_ind,
         row_number() OVER (PARTITION BY PERSON_ID ORDER BY from_yr, to_yr, rn) AS k
  FROM pairs
  WHERE to_ind IS NOT NULL AND to_yr BETWEEN 2008 AND 2024 AND from_role IS NOT NULL
);

CREATE OR REPLACE TEMP TABLE st1 AS (
  WITH stream AS (
    SELECT PERSON_ID, 0 AS pos, from_ind AS ind, NULL::VARCHAR AS own_from
    FROM steps WHERE k = 1
    UNION ALL
    SELECT PERSON_ID, k AS pos, to_ind AS ind, from_ind AS own_from FROM steps
  )
  SELECT PERSON_ID, pos, ind, own_from,
         (row_number() OVER (PARTITION BY PERSON_ID, ind ORDER BY pos) = 1)::INT AS first_occ
  FROM stream
);

COPY (
  WITH st2 AS (
    SELECT *, sum(first_occ) OVER (PARTITION BY PERSON_ID ORDER BY pos) AS S_after
    FROM st1
  )
  SELECT 'B' AS def, (S_after - first_occ) AS S, count(*) AS n, sum(first_occ) AS n_new
  FROM st2 WHERE pos > 0 GROUP BY 2
  UNION ALL
  SELECT 'A' AS def, (S_after - first_occ) AS S, count(*) AS n, sum(first_occ) AS n_new
  FROM st2 WHERE pos > 0 AND ind != own_from GROUP BY 2
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/pnew_part_4.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

COPY (
  WITH per AS (
    SELECT PERSON_ID, count(*) AS n_steps,
           bool_and(from_ind = to_ind) AS never_switch,
           mode(from_ind) AS modal_ind
    FROM steps GROUP BY 1
  )
  SELECT modal_ind, count(*) AS n_3plus, sum(never_switch::INT) AS n_never
  FROM per WHERE n_steps >= 3 GROUP BY 1
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/immob_part_4.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
DROP TABLE st1; DROP TABLE steps;

-- ============================ shard 5: dated moves ============================
COPY (
  WITH sp AS (
    SELECT PERSON_ID, COMPANY_INDUSTRY AS ind, COMPANY_ID AS co, TITLE_ROLE AS role,
           make_date(left(START_DATE,4)::INT,
             CASE WHEN length(START_DATE)>=7 THEN substr(START_DATE,6,2)::INT ELSE 1 END, 1) AS sd,
           CASE WHEN END_DATE IS NOT NULL AND length(END_DATE)>=4 THEN
             make_date(left(END_DATE,4)::INT,
               CASE WHEN length(END_DATE)>=7 THEN substr(END_DATE,6,2)::INT ELSE 1 END, 1)
           ELSE NULL END AS ed
    FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/01_experience_us/experience_us.parquet')
    WHERE START_DATE IS NOT NULL AND length(START_DATE)>=4
      AND COMPANY_INDUSTRY IS NOT NULL AND COMPANY_ID IS NOT NULL
      AND hash(PERSON_ID) % 10 = 5
  ),
  ordd AS (
    SELECT PERSON_ID, ind, co, role, sd, ed,
      array_agg(struct_pack(ind:=ind, co:=co, role:=role, sd:=sd, ed:=ed))
        OVER (PARTITION BY PERSON_ID ORDER BY sd, ind
              ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prior,
      lead(ind)  OVER w AS j,
      lead(co)   OVER w AS nxt_co,
      lead(role) OVER w AS nxt_role,
      lead(sd)   OVER w AS nxt_sd
    FROM sp
    WINDOW w AS (PARTITION BY PERSON_ID ORDER BY sd, ind)
  )
  SELECT PERSON_ID, ind AS i, j, co AS cur_co, role AS cur_role, sd, ed,
         nxt_co, nxt_role, nxt_sd, prior
  FROM ordd
  WHERE j IS NOT NULL
    AND (j != ind OR (role IS NOT NULL AND nxt_role IS NOT NULL AND nxt_role != role))
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/part_5.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

-- shard 5: traj-universe step table (replicates 50_annual_transitions pairing + 82 filters)
CREATE OR REPLACE TEMP TABLE steps AS (
  WITH sp2 AS (
    SELECT PERSON_ID, COMPANY_INDUSTRY AS ind, TITLE_ROLE AS role,
           CAST(substr(START_DATE,1,4) AS INT) AS yr, START_DATE, ID
    FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/01_experience_us/experience_us.parquet')
    WHERE START_DATE IS NOT NULL AND length(START_DATE)>=4
      AND COMPANY_INDUSTRY IS NOT NULL
      AND CAST(substr(START_DATE,1,4) AS INT) BETWEEN 1995 AND 2025
      AND hash(PERSON_ID) % 10 = 5
  ),
  pairs AS (
    SELECT PERSON_ID, ind AS from_ind, role AS from_role, yr AS from_yr,
           lead(ind) OVER w AS to_ind, lead(yr) OVER w AS to_yr,
           row_number() OVER w AS rn
    FROM sp2 WINDOW w AS (PARTITION BY PERSON_ID ORDER BY START_DATE, ID)
  )
  SELECT PERSON_ID, from_ind, to_ind,
         row_number() OVER (PARTITION BY PERSON_ID ORDER BY from_yr, to_yr, rn) AS k
  FROM pairs
  WHERE to_ind IS NOT NULL AND to_yr BETWEEN 2008 AND 2024 AND from_role IS NOT NULL
);

CREATE OR REPLACE TEMP TABLE st1 AS (
  WITH stream AS (
    SELECT PERSON_ID, 0 AS pos, from_ind AS ind, NULL::VARCHAR AS own_from
    FROM steps WHERE k = 1
    UNION ALL
    SELECT PERSON_ID, k AS pos, to_ind AS ind, from_ind AS own_from FROM steps
  )
  SELECT PERSON_ID, pos, ind, own_from,
         (row_number() OVER (PARTITION BY PERSON_ID, ind ORDER BY pos) = 1)::INT AS first_occ
  FROM stream
);

COPY (
  WITH st2 AS (
    SELECT *, sum(first_occ) OVER (PARTITION BY PERSON_ID ORDER BY pos) AS S_after
    FROM st1
  )
  SELECT 'B' AS def, (S_after - first_occ) AS S, count(*) AS n, sum(first_occ) AS n_new
  FROM st2 WHERE pos > 0 GROUP BY 2
  UNION ALL
  SELECT 'A' AS def, (S_after - first_occ) AS S, count(*) AS n, sum(first_occ) AS n_new
  FROM st2 WHERE pos > 0 AND ind != own_from GROUP BY 2
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/pnew_part_5.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

COPY (
  WITH per AS (
    SELECT PERSON_ID, count(*) AS n_steps,
           bool_and(from_ind = to_ind) AS never_switch,
           mode(from_ind) AS modal_ind
    FROM steps GROUP BY 1
  )
  SELECT modal_ind, count(*) AS n_3plus, sum(never_switch::INT) AS n_never
  FROM per WHERE n_steps >= 3 GROUP BY 1
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/immob_part_5.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
DROP TABLE st1; DROP TABLE steps;

-- ============================ shard 6: dated moves ============================
COPY (
  WITH sp AS (
    SELECT PERSON_ID, COMPANY_INDUSTRY AS ind, COMPANY_ID AS co, TITLE_ROLE AS role,
           make_date(left(START_DATE,4)::INT,
             CASE WHEN length(START_DATE)>=7 THEN substr(START_DATE,6,2)::INT ELSE 1 END, 1) AS sd,
           CASE WHEN END_DATE IS NOT NULL AND length(END_DATE)>=4 THEN
             make_date(left(END_DATE,4)::INT,
               CASE WHEN length(END_DATE)>=7 THEN substr(END_DATE,6,2)::INT ELSE 1 END, 1)
           ELSE NULL END AS ed
    FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/01_experience_us/experience_us.parquet')
    WHERE START_DATE IS NOT NULL AND length(START_DATE)>=4
      AND COMPANY_INDUSTRY IS NOT NULL AND COMPANY_ID IS NOT NULL
      AND hash(PERSON_ID) % 10 = 6
  ),
  ordd AS (
    SELECT PERSON_ID, ind, co, role, sd, ed,
      array_agg(struct_pack(ind:=ind, co:=co, role:=role, sd:=sd, ed:=ed))
        OVER (PARTITION BY PERSON_ID ORDER BY sd, ind
              ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prior,
      lead(ind)  OVER w AS j,
      lead(co)   OVER w AS nxt_co,
      lead(role) OVER w AS nxt_role,
      lead(sd)   OVER w AS nxt_sd
    FROM sp
    WINDOW w AS (PARTITION BY PERSON_ID ORDER BY sd, ind)
  )
  SELECT PERSON_ID, ind AS i, j, co AS cur_co, role AS cur_role, sd, ed,
         nxt_co, nxt_role, nxt_sd, prior
  FROM ordd
  WHERE j IS NOT NULL
    AND (j != ind OR (role IS NOT NULL AND nxt_role IS NOT NULL AND nxt_role != role))
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/part_6.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

-- shard 6: traj-universe step table (replicates 50_annual_transitions pairing + 82 filters)
CREATE OR REPLACE TEMP TABLE steps AS (
  WITH sp2 AS (
    SELECT PERSON_ID, COMPANY_INDUSTRY AS ind, TITLE_ROLE AS role,
           CAST(substr(START_DATE,1,4) AS INT) AS yr, START_DATE, ID
    FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/01_experience_us/experience_us.parquet')
    WHERE START_DATE IS NOT NULL AND length(START_DATE)>=4
      AND COMPANY_INDUSTRY IS NOT NULL
      AND CAST(substr(START_DATE,1,4) AS INT) BETWEEN 1995 AND 2025
      AND hash(PERSON_ID) % 10 = 6
  ),
  pairs AS (
    SELECT PERSON_ID, ind AS from_ind, role AS from_role, yr AS from_yr,
           lead(ind) OVER w AS to_ind, lead(yr) OVER w AS to_yr,
           row_number() OVER w AS rn
    FROM sp2 WINDOW w AS (PARTITION BY PERSON_ID ORDER BY START_DATE, ID)
  )
  SELECT PERSON_ID, from_ind, to_ind,
         row_number() OVER (PARTITION BY PERSON_ID ORDER BY from_yr, to_yr, rn) AS k
  FROM pairs
  WHERE to_ind IS NOT NULL AND to_yr BETWEEN 2008 AND 2024 AND from_role IS NOT NULL
);

CREATE OR REPLACE TEMP TABLE st1 AS (
  WITH stream AS (
    SELECT PERSON_ID, 0 AS pos, from_ind AS ind, NULL::VARCHAR AS own_from
    FROM steps WHERE k = 1
    UNION ALL
    SELECT PERSON_ID, k AS pos, to_ind AS ind, from_ind AS own_from FROM steps
  )
  SELECT PERSON_ID, pos, ind, own_from,
         (row_number() OVER (PARTITION BY PERSON_ID, ind ORDER BY pos) = 1)::INT AS first_occ
  FROM stream
);

COPY (
  WITH st2 AS (
    SELECT *, sum(first_occ) OVER (PARTITION BY PERSON_ID ORDER BY pos) AS S_after
    FROM st1
  )
  SELECT 'B' AS def, (S_after - first_occ) AS S, count(*) AS n, sum(first_occ) AS n_new
  FROM st2 WHERE pos > 0 GROUP BY 2
  UNION ALL
  SELECT 'A' AS def, (S_after - first_occ) AS S, count(*) AS n, sum(first_occ) AS n_new
  FROM st2 WHERE pos > 0 AND ind != own_from GROUP BY 2
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/pnew_part_6.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

COPY (
  WITH per AS (
    SELECT PERSON_ID, count(*) AS n_steps,
           bool_and(from_ind = to_ind) AS never_switch,
           mode(from_ind) AS modal_ind
    FROM steps GROUP BY 1
  )
  SELECT modal_ind, count(*) AS n_3plus, sum(never_switch::INT) AS n_never
  FROM per WHERE n_steps >= 3 GROUP BY 1
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/immob_part_6.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
DROP TABLE st1; DROP TABLE steps;

-- ============================ shard 7: dated moves ============================
COPY (
  WITH sp AS (
    SELECT PERSON_ID, COMPANY_INDUSTRY AS ind, COMPANY_ID AS co, TITLE_ROLE AS role,
           make_date(left(START_DATE,4)::INT,
             CASE WHEN length(START_DATE)>=7 THEN substr(START_DATE,6,2)::INT ELSE 1 END, 1) AS sd,
           CASE WHEN END_DATE IS NOT NULL AND length(END_DATE)>=4 THEN
             make_date(left(END_DATE,4)::INT,
               CASE WHEN length(END_DATE)>=7 THEN substr(END_DATE,6,2)::INT ELSE 1 END, 1)
           ELSE NULL END AS ed
    FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/01_experience_us/experience_us.parquet')
    WHERE START_DATE IS NOT NULL AND length(START_DATE)>=4
      AND COMPANY_INDUSTRY IS NOT NULL AND COMPANY_ID IS NOT NULL
      AND hash(PERSON_ID) % 10 = 7
  ),
  ordd AS (
    SELECT PERSON_ID, ind, co, role, sd, ed,
      array_agg(struct_pack(ind:=ind, co:=co, role:=role, sd:=sd, ed:=ed))
        OVER (PARTITION BY PERSON_ID ORDER BY sd, ind
              ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prior,
      lead(ind)  OVER w AS j,
      lead(co)   OVER w AS nxt_co,
      lead(role) OVER w AS nxt_role,
      lead(sd)   OVER w AS nxt_sd
    FROM sp
    WINDOW w AS (PARTITION BY PERSON_ID ORDER BY sd, ind)
  )
  SELECT PERSON_ID, ind AS i, j, co AS cur_co, role AS cur_role, sd, ed,
         nxt_co, nxt_role, nxt_sd, prior
  FROM ordd
  WHERE j IS NOT NULL
    AND (j != ind OR (role IS NOT NULL AND nxt_role IS NOT NULL AND nxt_role != role))
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/part_7.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

-- shard 7: traj-universe step table (replicates 50_annual_transitions pairing + 82 filters)
CREATE OR REPLACE TEMP TABLE steps AS (
  WITH sp2 AS (
    SELECT PERSON_ID, COMPANY_INDUSTRY AS ind, TITLE_ROLE AS role,
           CAST(substr(START_DATE,1,4) AS INT) AS yr, START_DATE, ID
    FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/01_experience_us/experience_us.parquet')
    WHERE START_DATE IS NOT NULL AND length(START_DATE)>=4
      AND COMPANY_INDUSTRY IS NOT NULL
      AND CAST(substr(START_DATE,1,4) AS INT) BETWEEN 1995 AND 2025
      AND hash(PERSON_ID) % 10 = 7
  ),
  pairs AS (
    SELECT PERSON_ID, ind AS from_ind, role AS from_role, yr AS from_yr,
           lead(ind) OVER w AS to_ind, lead(yr) OVER w AS to_yr,
           row_number() OVER w AS rn
    FROM sp2 WINDOW w AS (PARTITION BY PERSON_ID ORDER BY START_DATE, ID)
  )
  SELECT PERSON_ID, from_ind, to_ind,
         row_number() OVER (PARTITION BY PERSON_ID ORDER BY from_yr, to_yr, rn) AS k
  FROM pairs
  WHERE to_ind IS NOT NULL AND to_yr BETWEEN 2008 AND 2024 AND from_role IS NOT NULL
);

CREATE OR REPLACE TEMP TABLE st1 AS (
  WITH stream AS (
    SELECT PERSON_ID, 0 AS pos, from_ind AS ind, NULL::VARCHAR AS own_from
    FROM steps WHERE k = 1
    UNION ALL
    SELECT PERSON_ID, k AS pos, to_ind AS ind, from_ind AS own_from FROM steps
  )
  SELECT PERSON_ID, pos, ind, own_from,
         (row_number() OVER (PARTITION BY PERSON_ID, ind ORDER BY pos) = 1)::INT AS first_occ
  FROM stream
);

COPY (
  WITH st2 AS (
    SELECT *, sum(first_occ) OVER (PARTITION BY PERSON_ID ORDER BY pos) AS S_after
    FROM st1
  )
  SELECT 'B' AS def, (S_after - first_occ) AS S, count(*) AS n, sum(first_occ) AS n_new
  FROM st2 WHERE pos > 0 GROUP BY 2
  UNION ALL
  SELECT 'A' AS def, (S_after - first_occ) AS S, count(*) AS n, sum(first_occ) AS n_new
  FROM st2 WHERE pos > 0 AND ind != own_from GROUP BY 2
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/pnew_part_7.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

COPY (
  WITH per AS (
    SELECT PERSON_ID, count(*) AS n_steps,
           bool_and(from_ind = to_ind) AS never_switch,
           mode(from_ind) AS modal_ind
    FROM steps GROUP BY 1
  )
  SELECT modal_ind, count(*) AS n_3plus, sum(never_switch::INT) AS n_never
  FROM per WHERE n_steps >= 3 GROUP BY 1
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/immob_part_7.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
DROP TABLE st1; DROP TABLE steps;

-- ============================ shard 8: dated moves ============================
COPY (
  WITH sp AS (
    SELECT PERSON_ID, COMPANY_INDUSTRY AS ind, COMPANY_ID AS co, TITLE_ROLE AS role,
           make_date(left(START_DATE,4)::INT,
             CASE WHEN length(START_DATE)>=7 THEN substr(START_DATE,6,2)::INT ELSE 1 END, 1) AS sd,
           CASE WHEN END_DATE IS NOT NULL AND length(END_DATE)>=4 THEN
             make_date(left(END_DATE,4)::INT,
               CASE WHEN length(END_DATE)>=7 THEN substr(END_DATE,6,2)::INT ELSE 1 END, 1)
           ELSE NULL END AS ed
    FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/01_experience_us/experience_us.parquet')
    WHERE START_DATE IS NOT NULL AND length(START_DATE)>=4
      AND COMPANY_INDUSTRY IS NOT NULL AND COMPANY_ID IS NOT NULL
      AND hash(PERSON_ID) % 10 = 8
  ),
  ordd AS (
    SELECT PERSON_ID, ind, co, role, sd, ed,
      array_agg(struct_pack(ind:=ind, co:=co, role:=role, sd:=sd, ed:=ed))
        OVER (PARTITION BY PERSON_ID ORDER BY sd, ind
              ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prior,
      lead(ind)  OVER w AS j,
      lead(co)   OVER w AS nxt_co,
      lead(role) OVER w AS nxt_role,
      lead(sd)   OVER w AS nxt_sd
    FROM sp
    WINDOW w AS (PARTITION BY PERSON_ID ORDER BY sd, ind)
  )
  SELECT PERSON_ID, ind AS i, j, co AS cur_co, role AS cur_role, sd, ed,
         nxt_co, nxt_role, nxt_sd, prior
  FROM ordd
  WHERE j IS NOT NULL
    AND (j != ind OR (role IS NOT NULL AND nxt_role IS NOT NULL AND nxt_role != role))
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/part_8.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

-- shard 8: traj-universe step table (replicates 50_annual_transitions pairing + 82 filters)
CREATE OR REPLACE TEMP TABLE steps AS (
  WITH sp2 AS (
    SELECT PERSON_ID, COMPANY_INDUSTRY AS ind, TITLE_ROLE AS role,
           CAST(substr(START_DATE,1,4) AS INT) AS yr, START_DATE, ID
    FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/01_experience_us/experience_us.parquet')
    WHERE START_DATE IS NOT NULL AND length(START_DATE)>=4
      AND COMPANY_INDUSTRY IS NOT NULL
      AND CAST(substr(START_DATE,1,4) AS INT) BETWEEN 1995 AND 2025
      AND hash(PERSON_ID) % 10 = 8
  ),
  pairs AS (
    SELECT PERSON_ID, ind AS from_ind, role AS from_role, yr AS from_yr,
           lead(ind) OVER w AS to_ind, lead(yr) OVER w AS to_yr,
           row_number() OVER w AS rn
    FROM sp2 WINDOW w AS (PARTITION BY PERSON_ID ORDER BY START_DATE, ID)
  )
  SELECT PERSON_ID, from_ind, to_ind,
         row_number() OVER (PARTITION BY PERSON_ID ORDER BY from_yr, to_yr, rn) AS k
  FROM pairs
  WHERE to_ind IS NOT NULL AND to_yr BETWEEN 2008 AND 2024 AND from_role IS NOT NULL
);

CREATE OR REPLACE TEMP TABLE st1 AS (
  WITH stream AS (
    SELECT PERSON_ID, 0 AS pos, from_ind AS ind, NULL::VARCHAR AS own_from
    FROM steps WHERE k = 1
    UNION ALL
    SELECT PERSON_ID, k AS pos, to_ind AS ind, from_ind AS own_from FROM steps
  )
  SELECT PERSON_ID, pos, ind, own_from,
         (row_number() OVER (PARTITION BY PERSON_ID, ind ORDER BY pos) = 1)::INT AS first_occ
  FROM stream
);

COPY (
  WITH st2 AS (
    SELECT *, sum(first_occ) OVER (PARTITION BY PERSON_ID ORDER BY pos) AS S_after
    FROM st1
  )
  SELECT 'B' AS def, (S_after - first_occ) AS S, count(*) AS n, sum(first_occ) AS n_new
  FROM st2 WHERE pos > 0 GROUP BY 2
  UNION ALL
  SELECT 'A' AS def, (S_after - first_occ) AS S, count(*) AS n, sum(first_occ) AS n_new
  FROM st2 WHERE pos > 0 AND ind != own_from GROUP BY 2
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/pnew_part_8.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

COPY (
  WITH per AS (
    SELECT PERSON_ID, count(*) AS n_steps,
           bool_and(from_ind = to_ind) AS never_switch,
           mode(from_ind) AS modal_ind
    FROM steps GROUP BY 1
  )
  SELECT modal_ind, count(*) AS n_3plus, sum(never_switch::INT) AS n_never
  FROM per WHERE n_steps >= 3 GROUP BY 1
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/immob_part_8.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
DROP TABLE st1; DROP TABLE steps;

-- ============================ shard 9: dated moves ============================
COPY (
  WITH sp AS (
    SELECT PERSON_ID, COMPANY_INDUSTRY AS ind, COMPANY_ID AS co, TITLE_ROLE AS role,
           make_date(left(START_DATE,4)::INT,
             CASE WHEN length(START_DATE)>=7 THEN substr(START_DATE,6,2)::INT ELSE 1 END, 1) AS sd,
           CASE WHEN END_DATE IS NOT NULL AND length(END_DATE)>=4 THEN
             make_date(left(END_DATE,4)::INT,
               CASE WHEN length(END_DATE)>=7 THEN substr(END_DATE,6,2)::INT ELSE 1 END, 1)
           ELSE NULL END AS ed
    FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/01_experience_us/experience_us.parquet')
    WHERE START_DATE IS NOT NULL AND length(START_DATE)>=4
      AND COMPANY_INDUSTRY IS NOT NULL AND COMPANY_ID IS NOT NULL
      AND hash(PERSON_ID) % 10 = 9
  ),
  ordd AS (
    SELECT PERSON_ID, ind, co, role, sd, ed,
      array_agg(struct_pack(ind:=ind, co:=co, role:=role, sd:=sd, ed:=ed))
        OVER (PARTITION BY PERSON_ID ORDER BY sd, ind
              ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prior,
      lead(ind)  OVER w AS j,
      lead(co)   OVER w AS nxt_co,
      lead(role) OVER w AS nxt_role,
      lead(sd)   OVER w AS nxt_sd
    FROM sp
    WINDOW w AS (PARTITION BY PERSON_ID ORDER BY sd, ind)
  )
  SELECT PERSON_ID, ind AS i, j, co AS cur_co, role AS cur_role, sd, ed,
         nxt_co, nxt_role, nxt_sd, prior
  FROM ordd
  WHERE j IS NOT NULL
    AND (j != ind OR (role IS NOT NULL AND nxt_role IS NOT NULL AND nxt_role != role))
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/part_9.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

-- shard 9: traj-universe step table (replicates 50_annual_transitions pairing + 82 filters)
CREATE OR REPLACE TEMP TABLE steps AS (
  WITH sp2 AS (
    SELECT PERSON_ID, COMPANY_INDUSTRY AS ind, TITLE_ROLE AS role,
           CAST(substr(START_DATE,1,4) AS INT) AS yr, START_DATE, ID
    FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/01_experience_us/experience_us.parquet')
    WHERE START_DATE IS NOT NULL AND length(START_DATE)>=4
      AND COMPANY_INDUSTRY IS NOT NULL
      AND CAST(substr(START_DATE,1,4) AS INT) BETWEEN 1995 AND 2025
      AND hash(PERSON_ID) % 10 = 9
  ),
  pairs AS (
    SELECT PERSON_ID, ind AS from_ind, role AS from_role, yr AS from_yr,
           lead(ind) OVER w AS to_ind, lead(yr) OVER w AS to_yr,
           row_number() OVER w AS rn
    FROM sp2 WINDOW w AS (PARTITION BY PERSON_ID ORDER BY START_DATE, ID)
  )
  SELECT PERSON_ID, from_ind, to_ind,
         row_number() OVER (PARTITION BY PERSON_ID ORDER BY from_yr, to_yr, rn) AS k
  FROM pairs
  WHERE to_ind IS NOT NULL AND to_yr BETWEEN 2008 AND 2024 AND from_role IS NOT NULL
);

CREATE OR REPLACE TEMP TABLE st1 AS (
  WITH stream AS (
    SELECT PERSON_ID, 0 AS pos, from_ind AS ind, NULL::VARCHAR AS own_from
    FROM steps WHERE k = 1
    UNION ALL
    SELECT PERSON_ID, k AS pos, to_ind AS ind, from_ind AS own_from FROM steps
  )
  SELECT PERSON_ID, pos, ind, own_from,
         (row_number() OVER (PARTITION BY PERSON_ID, ind ORDER BY pos) = 1)::INT AS first_occ
  FROM stream
);

COPY (
  WITH st2 AS (
    SELECT *, sum(first_occ) OVER (PARTITION BY PERSON_ID ORDER BY pos) AS S_after
    FROM st1
  )
  SELECT 'B' AS def, (S_after - first_occ) AS S, count(*) AS n, sum(first_occ) AS n_new
  FROM st2 WHERE pos > 0 GROUP BY 2
  UNION ALL
  SELECT 'A' AS def, (S_after - first_occ) AS S, count(*) AS n, sum(first_occ) AS n_new
  FROM st2 WHERE pos > 0 AND ind != own_from GROUP BY 2
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/pnew_part_9.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

COPY (
  WITH per AS (
    SELECT PERSON_ID, count(*) AS n_steps,
           bool_and(from_ind = to_ind) AS never_switch,
           mode(from_ind) AS modal_ind
    FROM steps GROUP BY 1
  )
  SELECT modal_ind, count(*) AS n_3plus, sum(never_switch::INT) AS n_never
  FROM per WHERE n_steps >= 3 GROUP BY 1
) TO '/scratch/USER/shared/job_shared/outputs/95F_dated_full/immob_part_9.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
DROP TABLE st1; DROP TABLE steps;

-- ============================ verify ============================
SELECT count(*) AS moves_full, approx_count_distinct(PERSON_ID) AS persons_full_approx
FROM read_parquet('/scratch/USER/shared/job_shared/outputs/95F_dated_full/part_*.parquet');
SELECT def, sum(n) AS n_moves FROM read_parquet('/scratch/USER/shared/job_shared/outputs/95F_dated_full/pnew_part_*.parquet') GROUP BY 1;
