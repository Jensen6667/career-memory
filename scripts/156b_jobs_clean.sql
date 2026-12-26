-- 156b_jobs_clean.sql : the cleaned job records behind 156_dated_clean.sql.
--
-- Step A (exactly 145, rules 1-3): same-industry records that overlap or touch are grouped
--   into a spell; a spell lying inside another spell is dropped; where two spells partly
--   overlap, the earlier one ends when the later one starts.
-- Step B (new here): inside each remaining spell the same two rules are applied to the job
--   records themselves. A record lying inside another record of the spell is dropped; a record
--   that partly overlaps the next one ends when the next one starts; a record that starts
--   after its spell was cut is dropped. The last job of a spell ends when the spell ends.
-- Result: for every worker a chain of jobs that do not overlap. Industry switches are those
-- of 145 by construction; role changes are read between consecutive jobs.
-- This variant (156b) writes the cleaned jobs themselves, one row per job, with the column
-- names of the experience table, so that the scripts that start from job records (98, 99,
-- 121) can be pointed at it unchanged. Ties among duplicate records may be broken
-- differently from the 156 run (a few dozen spells).
-- Placeholders (160_clean_upstream.slurm): __SRC__ __OUT__ __NSHARD__ __SHARD__

-- ---------------------------------------------------------------- records (as 145)
CREATE OR REPLACE TEMP TABLE rec AS
WITH raw AS (
  SELECT PERSON_ID AS pid, ID AS rid, COMPANY_INDUSTRY AS ind, COMPANY_ID AS co, TITLE_ROLE AS role,
         coalesce(IS_PRIMARY, FALSE) AS prim,
         make_date(left(START_DATE,4)::INT,
           CASE WHEN length(START_DATE)>=7 THEN substr(START_DATE,6,2)::INT ELSE 1 END, 1) AS sd,
         length(START_DATE) >= 7 AS sd_m,
         CASE WHEN END_DATE IS NOT NULL AND length(END_DATE)>=4 THEN
           make_date(left(END_DATE,4)::INT,
             CASE WHEN length(END_DATE)>=7 THEN substr(END_DATE,6,2)::INT ELSE 1 END, 1)
         END AS ed0,
         END_DATE IS NOT NULL AND length(END_DATE) >= 7 AS ed0_m
  FROM read_parquet('__SRC__')
  WHERE START_DATE IS NOT NULL AND length(START_DATE)>=4
    AND COMPANY_INDUSTRY IS NOT NULL AND COMPANY_ID IS NOT NULL
    AND hash(PERSON_ID) % __NSHARD__ = __SHARD__
),
r1 AS (
  SELECT * EXCLUDE (ed0, ed0_m),
         CASE WHEN ed0 >= sd THEN ed0 END AS ed,
         coalesce(ed0 >= sd AND ed0_m, FALSE) AS ed_m
  FROM raw
),
r2 AS (
  SELECT *, lead(sd)   OVER (PARTITION BY pid ORDER BY sd, ed NULLS LAST, rid) AS nsd,
            lead(sd_m) OVER (PARTITION BY pid ORDER BY sd, ed NULLS LAST, rid) AS nsd_m
  FROM r1
)
SELECT pid, rid, ind, co, role, prim, sd, sd_m,
       CASE WHEN ed IS NOT NULL THEN ed_m
            WHEN prim OR nsd IS NULL THEN TRUE
            ELSE nsd_m END AS ed_m,
       CASE WHEN ed IS NOT NULL THEN ed
            WHEN prim OR nsd IS NULL THEN DATE '9999-01-01'
            ELSE nsd END AS pe,
       CASE WHEN ed IS NOT NULL THEN 'rec'
            WHEN prim OR nsd IS NULL THEN 'cur'
            ELSE 'open' END AS ek
FROM r2;

-- ---------------------------------------------------------------- step A: spells (as 145)
CREATE OR REPLACE TEMP TABLE ri AS
WITH a AS (
  SELECT *, CASE WHEN ek = 'rec' AND NOT ed_m THEN make_date(year(pe), 12, 1) ELSE pe END AS ue
  FROM rec
),
b AS (
  SELECT *, max(ue) OVER (PARTITION BY pid, ind ORDER BY sd, pe, rid
                          ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prev_ue
  FROM a
)
SELECT * EXCLUDE (prev_ue),
       sum(CASE WHEN prev_ue IS NULL OR sd > prev_ue + INTERVAL 1 MONTH THEN 1 ELSE 0 END)
         OVER (PARTITION BY pid, ind ORDER BY sd, pe, rid
               ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS isl
FROM b;

CREATE OR REPLACE TEMP TABLE isl AS
SELECT pid, ind, isl, min(sd) AS sd, max(pe) AS pe, max(ue) AS ue,
       first(sd_m ORDER BY sd, rid) AS sd_m,
       last(ek ORDER BY pe, (ek = 'rec'), rid) AS ek,
       count(*) AS n_rec
FROM ri
GROUP BY pid, ind, isl;

CREATE OR REPLACE TEMP TABLE cov AS
SELECT *, max(ue) OVER (PARTITION BY pid ORDER BY sd, pe DESC, ind
                        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS cover
FROM isl;

CREATE OR REPLACE TEMP TABLE sp AS
WITH e AS (
  SELECT *, lead(sd)   OVER (PARTITION BY pid ORDER BY sd) AS next_sd,
            lead(sd_m) OVER (PARTITION BY pid ORDER BY sd) AS next_sd_m,
            row_number() OVER (PARTITION BY pid ORDER BY sd) AS k
  FROM cov
  WHERE cover IS NULL OR cover < pe
),
f AS (
  SELECT *, coalesce(next_sd < pe AND NOT (ek = 'rec' AND NOT next_sd_m AND year(next_sd) = year(pe)),
                     FALSE) AS cut
  FROM e
)
SELECT pid, k, ind, isl, sd, CASE WHEN cut THEN next_sd ELSE pe END AS ed, n_rec
FROM f;

-- ---------------------------------------------------------------- step B: jobs inside a spell
CREATE OR REPLACE TEMP TABLE mem AS
WITH m AS (
  SELECT r.pid, s.k, r.rid, r.ind, r.co, r.role, r.sd, r.pe, r.ue, s.ed AS sed
  FROM ri r JOIN sp s ON r.pid = s.pid AND r.ind = s.ind AND r.isl = s.isl
  WHERE r.sd < s.ed OR r.sd = s.sd
),
c AS (
  SELECT *, max(ue) OVER (PARTITION BY pid, k ORDER BY sd, pe DESC, rid
                          ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS cover
  FROM m
)
SELECT * FROM c WHERE cover IS NULL OR cover < pe;

CREATE OR REPLACE TEMP TABLE un AS
WITH a AS (
  SELECT *, lead(sd) OVER (PARTITION BY pid, k ORDER BY sd, pe, rid) AS nsd_in FROM mem
),
b AS (
  SELECT pid, k, rid, ind, co, role, sd,
         CASE WHEN nsd_in IS NOT NULL THEN least(pe, nsd_in) ELSE sed END AS e
  FROM a
)
,
c AS (
  SELECT *, row_number() OVER (PARTITION BY pid ORDER BY k, sd, e, rid) AS u FROM b
)
-- 145 leaves a spell uncut when the next one starts in the same year with no month given;
-- here its last job is still closed at that start, so that no two jobs of the chain overlap
SELECT pid, k, rid, ind, co, role, sd, u,
       CASE WHEN least(e, coalesce(lead(sd) OVER (PARTITION BY pid ORDER BY u), e)) < DATE '9999-01-01'
            THEN greatest(least(e, coalesce(lead(sd) OVER (PARTITION BY pid ORDER BY u), e)), sd) END AS ed
FROM c;

-- ---------------------------------------------------------------- cleaned jobs, experience-table columns
COPY (
  SELECT pid AS PERSON_ID, rid AS ID, ind AS COMPANY_INDUSTRY, co AS COMPANY_ID, role AS TITLE_ROLE,
         strftime(sd, '%Y-%m-%d') AS START_DATE, strftime(ed, '%Y-%m-%d') AS END_DATE,
         (ed IS NULL) AS IS_PRIMARY, k AS spell, u AS job_index
  FROM un
) TO '__OUT__/jobs_part___SHARD__.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
