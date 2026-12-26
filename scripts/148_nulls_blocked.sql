-- 148_nulls_blocked.sql : for one shard of workers, the industries that could not have been recorded as the
-- destination of each switch between stays (used by 148_nulls.sql).
--
-- Rule 1 of 145 merges a job into an earlier stay in the same industry when it starts no later than one month
-- after the latest end among the worker's earlier records there, so such a job is never read as a move into
-- the industry (see 182_blocked_pairs.sql, which lists the same industries for the switches of the samples).
-- Records and their ends are read exactly as in 145_spells.sql / 182_blocked_pairs.sql.
--
-- Placeholders filled by 148_nulls.sh: __SRC__ job records, __SP__ directory of 145's spell tables,
-- __OUT__ output directory, __SHARD__ shard number.
-- Output __OUT__/blk_part_N.parquet, one row per switch with at least one such industry:
--   pid, r      worker and index of the stay that the switch enters (r as built in 148_nulls.sql)
--   nxt_sd, B   start of that stay and the industry the worker leaves
--   blk         the industries other than B that could not be entered at that date

-- stays, as in 148_nulls.sql
CREATE OR REPLACE TEMP TABLE run AS
WITH a AS (
  SELECT PERSON_ID AS pid, k, ind, sd, ed,
         CASE WHEN lag(ind) OVER (PARTITION BY PERSON_ID ORDER BY k) = ind THEN 0 ELSE 1 END AS brk
  FROM read_parquet('__SP__/spells_part___SHARD__.parquet')
),
b AS (
  SELECT *, sum(brk) OVER (PARTITION BY pid ORDER BY k
                           ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS r
  FROM a
)
SELECT pid, r, any_value(ind) AS ind, min(sd) AS sd FROM b GROUP BY pid, r;

-- the records of these workers, with the end that rule 1 uses
CREATE OR REPLACE TEMP TABLE rec AS
WITH raw AS (
  SELECT e.PERSON_ID AS pid, e.ID AS rid, e.COMPANY_INDUSTRY AS ind, coalesce(e.IS_PRIMARY, FALSE) AS prim,
         make_date(left(e.START_DATE,4)::INT,
           CASE WHEN length(e.START_DATE)>=7 THEN substr(e.START_DATE,6,2)::INT ELSE 1 END, 1) AS sd,
         CASE WHEN e.END_DATE IS NOT NULL AND length(e.END_DATE)>=4 THEN
           make_date(left(e.END_DATE,4)::INT,
             CASE WHEN length(e.END_DATE)>=7 THEN substr(e.END_DATE,6,2)::INT ELSE 1 END, 1)
         END AS ed0,
         e.END_DATE IS NOT NULL AND length(e.END_DATE) >= 7 AS ed0_m
  FROM read_parquet('__SRC__') e
  SEMI JOIN (SELECT DISTINCT pid FROM run) p ON e.PERSON_ID = p.pid
  WHERE e.START_DATE IS NOT NULL AND length(e.START_DATE)>=4
    AND e.COMPANY_INDUSTRY IS NOT NULL AND e.COMPANY_ID IS NOT NULL
),
r1 AS (
  SELECT * EXCLUDE (ed0, ed0_m),
         CASE WHEN ed0 >= sd THEN ed0 END AS ed,
         coalesce(ed0 >= sd AND ed0_m, FALSE) AS ed_m
  FROM raw
),
r2 AS (
  SELECT *, lead(sd) OVER (PARTITION BY pid ORDER BY sd, ed NULLS LAST, rid) AS nsd
  FROM r1
)
SELECT pid, ind, sd,
       CASE WHEN ed IS NOT NULL THEN (CASE WHEN ed_m THEN ed ELSE make_date(year(ed), 12, 1) END)
            WHEN prim OR nsd IS NULL THEN DATE '9999-01-01'
            ELSE nsd END AS ue
FROM r2;

COPY (
  WITH t AS (
    SELECT pid, r, sd AS nxt_sd, lag(ind) OVER (PARTITION BY pid ORDER BY r) AS B FROM run
  )
  SELECT t.pid, t.r::BIGINT AS r, any_value(t.nxt_sd) AS nxt_sd, any_value(t.B) AS B,
         list(DISTINCT c.ind ORDER BY c.ind) AS blk
  FROM t JOIN rec c ON c.pid = t.pid AND c.sd < t.nxt_sd AND c.ind != t.B
                   AND t.nxt_sd <= c.ue + INTERVAL 1 MONTH
  WHERE t.B IS NOT NULL
  GROUP BY t.pid, t.r
) TO '__OUT__/blk_part___SHARD__.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

SELECT __SHARD__ AS shard, (SELECT count(*) FROM run) AS stays, (SELECT count(*) FROM rec) AS records,
       count(*) AS switches_with_one, sum(len(blk)) AS industries_that_cannot_be_entered
FROM read_parquet('__OUT__/blk_part___SHARD__.parquet');
