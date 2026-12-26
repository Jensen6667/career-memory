-- 145_spells.sql : non-overlapping industry spells
--
-- Turns each worker's job records into a sequence of industry spells that do not overlap,
-- then lists every industry switch between consecutive spells with the spells before it.
--   1. Same-industry records that overlap or touch (within a month) are merged into one spell.
--   2. A spell that lies inside another spell is dropped.
--   3. Where two spells partly overlap, the earlier one ends when the later one starts.
-- Records: same universe as 95F (start date, industry and employer id present).
-- End of a record: the recorded end date. Without one, the record runs to the present if it
-- is the current job (IS_PRIMARY) or the worker's last-starting record, and otherwise until
-- the worker's next record starts. An end before the start counts as no end.
-- Dates given only to the year are placed on 1 January. A year-only end may be any month of
-- that year, so in rules 1 and 2 such a record is allowed to reach December; and in rule 3 a
-- year-only start does not cut a spell whose recorded end falls in that same year.
--
-- How a spell ended (ek):
--   rec    at its recorded end date
--   trunc  cut at the start of the next spell; its recorded end is later (rule 3)
--   open   no recorded end; taken to last until the worker's next record
--   cur    ongoing
--
-- Placeholders filled by 145_spells.sh: __SRC__ __OUT__ __NSHARD__ __SHARD__
-- Outputs in __OUT__ (N = shard, persons are hash-sharded so a person is in one part):
--   spells_part_N.parquet  one row per spell
--   switch_part_N.parquet  one row per industry switch, with the list of earlier spells
--   book_part_N.csv        how many records and spells each rule touched
--   pnew_part_N.csv        switches and explorations by window and S
--   ret_part_N.csv         returns by window, years away, exit kind and former employer

-- ---------------------------------------------------------------- records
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
         coalesce(ed0 >= sd AND ed0_m, FALSE) AS ed_m,
         coalesce(ed0 < sd, FALSE) AS bad_end
  FROM raw
),
r2 AS (
  SELECT *, lead(sd)   OVER (PARTITION BY pid ORDER BY sd, ed NULLS LAST, rid) AS nsd,
            lead(sd_m) OVER (PARTITION BY pid ORDER BY sd, ed NULLS LAST, rid) AS nsd_m
  FROM r1
)
SELECT pid, rid, ind, co, role, prim, sd, sd_m, bad_end,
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

-- ---------------------------------------------------------------- rule 1: merge within an industry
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
SELECT pid, ind, isl,
       min(sd) AS sd, max(pe) AS pe, max(ue) AS ue,
       first(sd_m ORDER BY sd, rid) AS sd_m,
       last(ek ORDER BY pe, (ek = 'rec'), rid) AS ek,
       last(ed_m ORDER BY pe, (ek = 'rec'), rid) AS ed_m,
       count(*) AS n_rec, count(DISTINCT co) AS n_co,
       first(co ORDER BY sd, rid) AS co_in, first(role ORDER BY sd, rid) AS role_in,
       last(co ORDER BY pe, sd, rid) AS co_out, last(role ORDER BY pe, sd, rid) AS role_out
FROM ri
GROUP BY pid, ind, isl;

-- ---------------------------------------------------------------- rules 2 and 3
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
-- a year-only start is not taken to precede an end recorded in that same year
f AS (
  SELECT *, coalesce(next_sd < pe AND NOT (ek = 'rec' AND NOT next_sd_m AND year(next_sd) = year(pe)),
                     FALSE) AS cut
  FROM e
)
SELECT pid, k, ind, isl, sd, sd_m,
       CASE WHEN cut THEN next_sd ELSE pe END AS ed,
       CASE WHEN cut AND ek = 'rec' THEN 'trunc' ELSE ek END AS ek,
       CASE WHEN cut THEN next_sd_m ELSE ed_m END AS ed_m,
       CASE WHEN cut AND ek = 'rec' THEN pe END AS ed_rec,
       n_rec, n_co, co_in, role_in, co_out, role_out
FROM f;

-- employers and industries the worker has been seen in, for the two flags on a switch
CREATE OR REPLACE TEMP TABLE emp AS
SELECT r.pid, r.co, min(s.k) AS k0
FROM ri r JOIN sp s ON r.pid = s.pid AND r.ind = s.ind AND r.isl = s.isl
WHERE r.sd <= s.ed
GROUP BY r.pid, r.co;

CREATE OR REPLACE TEMP TABLE drp AS
SELECT pid, ind, min(sd) AS sd0
FROM cov
WHERE cover IS NOT NULL AND cover >= pe
GROUP BY pid, ind;

-- ---------------------------------------------------------------- switches
CREATE OR REPLACE TEMP TABLE sw AS
WITH o AS (
  SELECT pid, k, ind AS i, sd, ed, ek, co_out AS cur_co, role_out AS cur_role,
         lead(ind)     OVER w AS j,
         lead(sd)      OVER w AS nxt_sd,
         lead(sd_m)    OVER w AS nxt_sd_m,
         lead(co_in)   OVER w AS nxt_co,
         lead(role_in) OVER w AS nxt_role,
         array_agg(struct_pack(ind := ind, sd := sd, ed := ed, ek := ek,
                               sd_m := sd_m, ed_m := ed_m, n_rec := n_rec))
           OVER (PARTITION BY pid ORDER BY k
                 ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prior
  FROM sp
  WINDOW w AS (PARTITION BY pid ORDER BY k)
)
SELECT o.pid AS PERSON_ID, o.k, o.i, o.j, o.sd, o.ed, o.ek, o.cur_co, o.cur_role,
       o.nxt_sd, o.nxt_sd_m, year(o.nxt_sd) AS yr, o.nxt_co, o.nxt_role,
       coalesce(e.k0 <= o.k, FALSE) AS ret_fe,
       coalesce(d.sd0 < o.nxt_sd, FALSE) AS seen_drop,
       o.prior
FROM o
LEFT JOIN emp e ON e.pid = o.pid AND e.co = o.nxt_co
LEFT JOIN drp d ON d.pid = o.pid AND d.ind = o.j
WHERE o.j IS NOT NULL AND o.j != o.i;

-- ---------------------------------------------------------------- outputs
COPY (
  SELECT pid AS PERSON_ID, k, ind, sd, ed, ek, sd_m, ed_m, ed_rec, n_rec, n_co,
         co_in, role_in, co_out, role_out
  FROM sp ORDER BY pid, k
) TO '__OUT__/spells_part___SHARD__.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

COPY sw TO '__OUT__/switch_part___SHARD__.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

COPY (
  SELECT __SHARD__ AS shard,
    (SELECT count(*) FROM rec) AS n_rec,
    (SELECT count(DISTINCT pid) FROM rec) AS n_person,
    (SELECT count(*) FROM rec WHERE ek = 'rec') AS rec_end_recorded,
    (SELECT count(*) FROM rec WHERE ek = 'cur') AS rec_end_current,
    (SELECT count(*) FROM rec WHERE ek = 'open') AS rec_end_open,
    (SELECT count(*) FROM rec WHERE bad_end) AS rec_end_before_start,
    (SELECT count(*) FROM isl) AS n_merged_spell,
    (SELECT count(*) FROM isl WHERE n_rec > 1) AS merged_spell_multi_rec,
    (SELECT count(*) FROM cov WHERE cover IS NOT NULL AND cover >= pe) AS spell_nested_dropped,
    (SELECT coalesce(sum(n_rec), 0) FROM cov WHERE cover IS NOT NULL AND cover >= pe) AS rec_nested_dropped,
    (SELECT count(*) FROM sp) AS n_spell,
    (SELECT count(DISTINCT pid) FROM sp) AS n_person_spell,
    (SELECT count(*) FROM sp WHERE ek = 'rec') AS spell_end_rec,
    (SELECT count(*) FROM sp WHERE ek = 'trunc') AS spell_end_trunc,
    (SELECT count(*) FROM sp WHERE ek = 'open') AS spell_end_open,
    (SELECT count(*) FROM sp WHERE ek = 'cur') AS spell_end_cur,
    (SELECT count(*) FROM sw) AS n_switch,
    (SELECT count(*) FROM sw WHERE yr BETWEEN 2008 AND 2024) AS n_switch_0824,
    (SELECT count(DISTINCT PERSON_ID) FROM sw) AS n_person_switch
) TO '__OUT__/book_part___SHARD__.csv' (FORMAT CSV, HEADER);

CREATE OR REPLACE TEMP TABLE swf AS
SELECT yr, j, nxt_sd, ret_fe, seen_drop,
       list_distinct(list_transform(prior, lambda x: x.ind)) AS pi, i,
       list_filter(prior, lambda x: x.ind = j) AS pj
FROM sw;

COPY (
  SELECT CASE WHEN yr BETWEEN 2008 AND 2024 THEN 'win2008_2024' ELSE 'outside' END AS win,
         len(list_distinct(list_append(coalesce(pi, []::VARCHAR[]), i))) AS S,
         count(*) AS n,
         sum(CASE WHEN len(coalesce(pj, [])) = 0 THEN 1 ELSE 0 END) AS n_new,
         sum(CASE WHEN len(coalesce(pj, [])) = 0 AND seen_drop THEN 1 ELSE 0 END) AS n_new_seen_drop
  FROM swf
  GROUP BY 1, 2 ORDER BY 1, 2
) TO '__OUT__/pnew_part___SHARD__.csv' (FORMAT CSV, HEADER);

COPY (
  SELECT CASE WHEN yr BETWEEN 2008 AND 2024 THEN 'win2008_2024' ELSE 'outside' END AS win,
         least(yr - year(pj[-1].ed), 30) AS tau_y,
         pj[-1].ek AS ek_last, ret_fe, count(*) AS n
  FROM swf
  WHERE len(coalesce(pj, [])) > 0
  GROUP BY 1, 2, 3, 4 ORDER BY 1, 2, 3, 4
) TO '__OUT__/ret_part___SHARD__.csv' (FORMAT CSV, HEADER);
