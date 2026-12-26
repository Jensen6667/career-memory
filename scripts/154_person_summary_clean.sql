-- 154_person_summary_clean.sql : the person table of 152 on the non-overlapping spells of 145.
-- Same columns as 152. Switch counts, S, career age and years come from the spells; the role
-- columns, the unknown-end flag and the major still come from the job records (as in 152)
-- until the role tables are redone on the cleaned records.
-- Years: spells do not overlap, so years add up; an ongoing spell is counted to 2026-05.
-- Shards must be those of 145 (same __NSHARD__).
-- Placeholders filled by 153_clean.slurm:
--   __SRC__ __EDU__ __MAJ__ __CIP__ __SP__ __OUT__ __NSHARD__ __SHARD__

CREATE OR REPLACE TEMP TABLE sp AS
SELECT PERSON_ID AS pid, k, ind, sd, least(ed, DATE '2026-05-01') AS pe, n_rec
FROM read_parquet('__SP__/spells_part___SHARD__.parquet');

CREATE OR REPLACE TEMP TABLE sw AS
SELECT PERSON_ID AS pid, k, i, j, nxt_sd, yr BETWEEN 2008 AND 2024 AS win,
       len(list_distinct(list_append(coalesce(list_transform(prior, lambda x: x.ind), []::VARCHAR[]), i))) AS S,
       NOT coalesce(list_contains(list_transform(prior, lambda x: x.ind), j), FALSE) AS is_new,
       ret_fe,
       coalesce(lag(i) OVER (PARTITION BY PERSON_ID ORDER BY k) = j, FALSE) AS ret_recent
FROM read_parquet('__SP__/switch_part___SHARD__.parquet');

CREATE OR REPLACE TEMP TABLE ps AS
SELECT pid, count(*) AS n_switches, sum(is_new::INT) AS n_explore, sum((NOT is_new)::INT) AS n_return,
       sum((NOT is_new AND ret_recent)::INT) AS n_return_most_recent,
       sum((NOT is_new AND ret_fe)::INT) AS n_return_former_employer,
       min(nxt_sd) AS sw_first, max(nxt_sd) AS sw_last, min(S) AS S_start
FROM sw WHERE win GROUP BY 1 HAVING count(*) >= 2;

CREATE OR REPLACE TEMP TABLE yrs AS
WITH g AS (
  SELECT pid, ind, sum(greatest(datediff('month', sd, pe), 0)) / 12.0 AS y_ind FROM sp GROUP BY 1, 2
),
r AS (SELECT *, row_number() OVER (PARTITION BY pid ORDER BY y_ind DESC, ind) AS rk FROM g)
SELECT pid, sum(y_ind) AS years_total, max(y_ind) AS years_top1,
       sum(CASE WHEN rk <= 2 THEN y_ind ELSE 0 END) AS years_top2,
       max(CASE WHEN rk = 1 THEN ind END) AS top1_industry, count(*) AS S_final
FROM r GROUP BY 1;

CREATE OR REPLACE TEMP TABLE pj AS
SELECT pid, sum(n_rec) AS n_jobs, min(sd) AS sd1 FROM sp GROUP BY 1;

-- job records, for the role columns and the unknown-end flag (as 152)
CREATE OR REPLACE TEMP TABLE pr AS
WITH raw AS (
  SELECT PERSON_ID AS pid, ID AS rid, COMPANY_INDUSTRY AS ind, TITLE_ROLE AS role,
         coalesce(IS_PRIMARY, FALSE) AS prim,
         make_date(left(START_DATE,4)::INT,
           CASE WHEN length(START_DATE)>=7 THEN substr(START_DATE,6,2)::INT ELSE 1 END, 1) AS sd,
         CASE WHEN END_DATE IS NOT NULL AND length(END_DATE)>=4 THEN
           make_date(left(END_DATE,4)::INT,
             CASE WHEN length(END_DATE)>=7 THEN substr(END_DATE,6,2)::INT ELSE 1 END, 1)
         END AS ed0
  FROM read_parquet('__SRC__')
  WHERE START_DATE IS NOT NULL AND length(START_DATE)>=4
    AND COMPANY_INDUSTRY IS NOT NULL AND COMPANY_ID IS NOT NULL
    AND hash(PERSON_ID) % __NSHARD__ = __SHARD__
),
o AS (
  SELECT *, row_number() OVER w AS k, lag(role) OVER w AS p_role, lead(sd) OVER w AS nsd
  FROM raw WINDOW w AS (PARTITION BY pid ORDER BY sd, ind, rid)
)
SELECT pid, count(DISTINCT role) AS R_final, arg_min(role, k) AS first_role,
       sum(CASE WHEN k > 1 AND role IS NOT NULL AND p_role IS NOT NULL AND role != p_role
                     AND year(sd) BETWEEN 2008 AND 2024 THEN 1 ELSE 0 END) AS n_role_switches,
       bool_or(NOT coalesce(ed0 >= sd, FALSE) AND NOT prim AND nsd IS NULL) AS last_job_end_unknown
FROM o GROUP BY 1;

CREATE OR REPLACE TEMP TABLE pm AS
SELECT PERSON_ID AS pid, major FROM (
  SELECT e.PERSON_ID, lower(trim(m.MAJOR)) AS major,
         row_number() OVER (PARTITION BY e.PERSON_ID
                            ORDER BY coalesce(e.END_DATE, e.START_DATE, '') DESC, lower(trim(m.MAJOR))) rn
  FROM read_parquet('__MAJ__') m
  JOIN (SELECT ID, PERSON_ID, START_DATE, END_DATE FROM read_parquet('__EDU__')
        WHERE hash(PERSON_ID) % __NSHARD__ = __SHARD__) e
    ON CAST(m.EDUCATION_ID AS VARCHAR) = CAST(e.ID AS VARCHAR)
  WHERE m.MAJOR IS NOT NULL) WHERE rn = 1;

CREATE OR REPLACE TEMP TABLE cip AS
SELECT major, stem FROM read_csv_auto('__CIP__');

COPY (
  SELECT s.pid AS person_id,
         round(datediff('day', j.sd1, s.sw_first) / 365.25, 1) AS career_age_first,
         round(datediff('day', j.sd1, s.sw_last) / 365.25, 1) AS career_age_last,
         CASE WHEN m.major IS NULL THEN 'no major' WHEN c.stem = 1 THEN 'STEM'
              WHEN c.stem = 0 THEN 'non-STEM' ELSE 'other' END AS stem,
         coalesce(p.first_role, 'unknown') AS first_role,
         j.n_jobs::INT AS n_jobs, s.n_switches::INT AS n_switches, y.S_final::INT AS S_final,
         s.n_explore::INT AS n_explore, s.n_return::INT AS n_return,
         s.n_return_most_recent::INT AS n_return_most_recent,
         s.n_return_former_employer::INT AS n_return_former_employer,
         round(y.years_total, 2) AS years_total, round(y.years_top1, 2) AS years_top1,
         round(y.years_top2, 2) AS years_top2, y.top1_industry,
         p.n_role_switches::INT AS n_role_switches, p.R_final::INT AS R_final,
         year(j.sd1)::INT AS first_job_year, s.S_start::INT AS S_start,
         p.last_job_end_unknown::INT AS last_job_end_unknown
  FROM ps s
  JOIN pj j ON j.pid = s.pid
  JOIN yrs y ON y.pid = s.pid
  JOIN pr p ON p.pid = s.pid
  LEFT JOIN pm m ON m.pid = s.pid
  LEFT JOIN cip c ON c.major = m.major
) TO '__OUT__/person_part___SHARD__.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

COPY (
  SELECT S, count(*) AS n, sum(is_new::INT) AS n_new FROM sw WHERE win GROUP BY 1 ORDER BY 1
) TO '__OUT__/pnew_part___SHARD__.csv' (FORMAT CSV, HEADER);

COPY (
  SELECT __SHARD__ AS shard,
    (SELECT count(*) FROM sp) AS n_spell,
    (SELECT count(DISTINCT pid) FROM sp) AS n_person,
    (SELECT count(*) FROM sw) AS n_switch_all_years,
    (SELECT count(*) FROM sw WHERE win) AS n_switch_0824,
    (SELECT count(DISTINCT pid) FROM sw WHERE win) AS n_person_1plus,
    (SELECT count(*) FROM ps) AS n_person_2plus,
    (SELECT coalesce(sum(n_switches), 0) FROM ps) AS n_switch_0824_2plus
) TO '__OUT__/book_part___SHARD__.csv' (FORMAT CSV, HEADER);
