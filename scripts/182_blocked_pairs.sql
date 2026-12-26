-- 182_blocked_pairs.sql : for every switch, the industries a move to which could not be recorded
--
-- Rule 1 of 145 merges a job into an earlier stay in the same industry when it starts no later than one month
-- after the latest end among the worker's earlier records there (a year-only end counts as December; a record
-- without an end runs to the worker's next record, or to the present if it is the current job or the last one).
-- A job that starts within that window is therefore read as part of the earlier stay, never as a move into the
-- industry. This script lists, for every switch of every sample and whatever options a script later offers,
-- each industry other than the origin in which the worker has such a record.
--
-- Input  __KEYS__ : one row per (PERSON_ID, nxt_sd = start of the new job, i = origin industry),
--                   from 182_blocked_pairs_keys.sql
-- Output __OUT__/blocked_pairs.parquet, one row per (switch, industry that cannot be entered):
--   PERSON_ID, nxt_sd, i, k   k = the industry
--   ue_before      latest end, as rule 1 reads it, among the worker's records in k that start before nxt_sd
--   n_rec_before   how many such records
--   ek_last        how the record with that end is dated: rec (recorded end), open (no end; runs to the next
--                  record), cur (current or last job)
-- Placeholders filled by 182_blocked_pairs.slurm: __SRC__ __KEYS__ __OUT__

CREATE OR REPLACE TEMP TABLE keys AS SELECT * FROM read_parquet('__KEYS__');
SELECT count(*) AS switch_keys, count(DISTINCT PERSON_ID) AS workers FROM keys;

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
  SEMI JOIN (SELECT DISTINCT PERSON_ID FROM keys) p ON e.PERSON_ID = p.PERSON_ID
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
       CASE WHEN ed IS NOT NULL THEN 'rec' WHEN prim OR nsd IS NULL THEN 'cur' ELSE 'open' END AS ek,
       CASE WHEN ed IS NOT NULL THEN (CASE WHEN ed_m THEN ed ELSE make_date(year(ed), 12, 1) END)
            WHEN prim OR nsd IS NULL THEN DATE '9999-01-01'
            ELSE nsd END AS ue
FROM r2;
SELECT count(*) AS records, count(DISTINCT pid) AS workers_found FROM rec;

COPY (
  SELECT k.PERSON_ID, k.nxt_sd, k.i, r.ind AS k,
         max(r.ue) AS ue_before,
         count(*) AS n_rec_before,
         arg_max(r.ek, r.ue) AS ek_last
  FROM keys k JOIN rec r ON r.pid = k.PERSON_ID AND r.sd < k.nxt_sd AND r.ind != k.i
  GROUP BY k.PERSON_ID, k.nxt_sd, k.i, r.ind
  HAVING k.nxt_sd <= max(r.ue) + INTERVAL 1 MONTH
  ORDER BY k.PERSON_ID, k.nxt_sd, k.i, r.ind
) TO '__OUT__/blocked_pairs.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

SELECT count(*) AS blocked_pairs, count(DISTINCT (PERSON_ID, nxt_sd, i)) AS switches_with_one,
       count(DISTINCT PERSON_ID) AS workers
FROM read_parquet('__OUT__/blocked_pairs.parquet');
SELECT ek_last, count(*) AS n FROM read_parquet('__OUT__/blocked_pairs.parquet') GROUP BY ek_last ORDER BY ek_last;
