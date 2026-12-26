-- 181_blocked_options.sql : which options of the kernel choice sets can never be chosen as a return
--
-- Rule 1 of 145 merges a job into an earlier stay in the same industry when it starts no later than one month
-- after the latest end among the earlier records there. An industry offered as an alternative at a switch that
-- starts within that window can therefore never be recorded as a return. For a stay that a later job cut short
-- (145, rule 3) the end that counts is the recorded one, which the choice sets do not carry; this script rebuilds
-- it from the same records with the same conventions as 145: a year-only end counts as December, a record without
-- an end runs to the worker's next record, or to the present if it is the current job or the worker's last.
--
-- Input  __KEYS__ : one row per held option (menu, PERSON_ID, k = industry, nxt_sd = start of the new job),
--                   from 181_blocked_options_keys.sql
-- Output __OUT__/option_ue.parquet, one row per held option:
--   ue_before          latest end, as rule 1 reads it, among the worker's records in that industry that start
--                      before the new job; the option cannot be a return if nxt_sd <= ue_before + 1 month
--   n_rec_before       how many such records there are
--   n_rec_same_month   records in that industry that start in the month of the new job
-- Placeholders filled by 181_blocked_options.slurm: __SRC__ __KEYS__ __OUT__

CREATE OR REPLACE TEMP TABLE keys AS SELECT * FROM read_parquet('__KEYS__');
SELECT count(*) AS held_options, count(DISTINCT PERSON_ID) AS workers FROM keys;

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
SELECT pid, rid, ind, sd,
       CASE WHEN ed IS NOT NULL THEN 'rec' WHEN prim OR nsd IS NULL THEN 'cur' ELSE 'open' END AS ek,
       CASE WHEN ed IS NOT NULL THEN (CASE WHEN ed_m THEN ed ELSE make_date(year(ed), 12, 1) END)
            WHEN prim OR nsd IS NULL THEN DATE '9999-01-01'
            ELSE nsd END AS ue
FROM r2;
SELECT count(*) AS records, count(DISTINCT pid) AS workers_found FROM rec;

COPY (
  SELECT k.menu, k.k, k.nxt_sd,
         max(r.ue) FILTER (WHERE r.sd < k.nxt_sd) AS ue_before,
         count(r.rid) FILTER (WHERE r.sd < k.nxt_sd) AS n_rec_before,
         count(r.rid) FILTER (WHERE r.sd = k.nxt_sd) AS n_rec_same_month
  FROM keys k LEFT JOIN rec r ON r.pid = k.PERSON_ID AND r.ind = k.k
  GROUP BY k.menu, k.k, k.nxt_sd
  ORDER BY k.menu, k.k
) TO '__OUT__/option_ue.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

SELECT count(*) AS options,
       sum(CASE WHEN n_rec_before = 0 THEN 1 ELSE 0 END) AS without_earlier_record,
       sum(CASE WHEN nxt_sd <= ue_before + INTERVAL 1 MONTH THEN 1 ELSE 0 END) AS cannot_be_a_return
FROM read_parquet('__OUT__/option_ue.parquet');
