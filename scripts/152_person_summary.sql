-- 152_person_summary.sql : one row per worker, for the results pack
--
-- Records and their order are those of 95F / 1_exploration: job records with a start date, an
-- industry and an employer id, ordered within a worker by start date, then industry.
-- An industry switch is a record whose industry differs from the record before it. Counts of
-- switches use the switches whose destination job starts in 2008-2024; S_final, n_jobs,
-- R_final and the year columns use the whole record.
-- Years: a job runs to its recorded end; without one, to the present (2026-05) if it is the
-- current job or the worker's last record, otherwise to the start of the next record. Time
-- covered by two records at once is counted once.
--
-- Placeholders filled by 152_person_summary.sh:
--   __SRC__ __EDU__ __MAJ__ __CIP__ __OUT__ __NSHARD__ __SHARD__
-- Outputs in __OUT__ (N = shard):
--   person_part_N.parquet  workers with at least two counted switches
--   pnew_part_N.csv        counted switches and explorations by S (check against 125)
--   book_part_N.csv        counts

CREATE OR REPLACE TEMP TABLE rec AS
WITH raw AS (
  SELECT PERSON_ID AS pid, ID AS rid, COMPANY_INDUSTRY AS ind, COMPANY_ID AS co, TITLE_ROLE AS role,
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
  SELECT *, row_number() OVER w AS k, lag(ind) OVER w AS p_ind, lag(role) OVER w AS p_role,
         lead(sd) OVER w AS nsd
  FROM raw
  WINDOW w AS (PARTITION BY pid ORDER BY sd, ind, rid)
),
f AS (
  SELECT pid, k, ind, co, role, sd, p_ind, p_role,
         CASE WHEN ed0 >= sd THEN 'rec' WHEN prim THEN 'cur' WHEN nsd IS NULL THEN 'last' ELSE 'next' END AS ek,
         least(CASE WHEN ed0 >= sd THEN ed0
                    WHEN prim OR nsd IS NULL THEN DATE '2026-05-01'
                    ELSE nsd END, DATE '2026-05-01') AS pe,
         (row_number() OVER (PARTITION BY pid, ind ORDER BY k) = 1) AS first_ind,
         (row_number() OVER (PARTITION BY pid, co ORDER BY k) > 1) AS co_seen
  FROM o
)
SELECT *, sum(first_ind::INT) OVER (PARTITION BY pid ORDER BY k) - first_ind::INT AS S_before
FROM f;

-- industry switches (all years); left_ind = the industry of the last earlier job outside the origin industry
CREATE OR REPLACE TEMP TABLE sw AS
SELECT pid, k, sd, ind AS j, p_ind AS i, S_before AS S, first_ind AS is_new,
       (NOT first_ind AND co_seen) AS ret_fe,
       coalesce(lag(p_ind) OVER (PARTITION BY pid ORDER BY k) = ind, FALSE) AS ret_recent,
       year(sd) BETWEEN 2008 AND 2024 AS win
FROM rec
WHERE k > 1 AND ind != p_ind;

-- years by industry, overlap counted once (months added by each record beyond what earlier
-- records already cover); top two = time in either of the worker's two longest-held industries
CREATE OR REPLACE TEMP TABLE yi AS
WITH d AS (
  SELECT pid, ind, sd, pe,
         max(pe) OVER (PARTITION BY pid, ind ORDER BY sd, pe
                       ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS cov_i,
         max(pe) OVER (PARTITION BY pid ORDER BY sd, pe
                       ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS cov_p
  FROM rec
),
g AS (
  SELECT pid, ind,
         sum(greatest(datediff('month', greatest(sd, coalesce(cov_i, sd)), pe), 0)) / 12.0 AS y_ind,
         sum(greatest(datediff('month', greatest(sd, coalesce(cov_p, sd)), pe), 0)) / 12.0 AS y_tot
  FROM d GROUP BY 1, 2
)
SELECT *, row_number() OVER (PARTITION BY pid ORDER BY y_ind DESC, ind) AS rk FROM g;

CREATE OR REPLACE TEMP TABLE y2 AS
WITH d AS (
  SELECT r.pid, r.sd, r.pe,
         max(r.pe) OVER (PARTITION BY r.pid ORDER BY r.sd, r.pe
                         ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS cov
  FROM rec r JOIN yi ON yi.pid = r.pid AND yi.ind = r.ind AND yi.rk <= 2
)
SELECT pid, sum(greatest(datediff('month', greatest(sd, coalesce(cov, sd)), pe), 0)) / 12.0 AS years_top2
FROM d GROUP BY 1;

CREATE OR REPLACE TEMP TABLE yrs AS
SELECT yi.pid, sum(y_tot) AS years_total, max(y_ind) AS years_top1,
       max(CASE WHEN rk = 1 THEN ind END) AS top1_industry, any_value(y2.years_top2) AS years_top2
FROM yi JOIN y2 ON y2.pid = yi.pid GROUP BY 1;

CREATE OR REPLACE TEMP TABLE pr AS
SELECT pid, count(*) AS n_jobs, sum(first_ind::INT) AS S_final, count(DISTINCT role) AS R_final,
       arg_min(role, k) AS first_role, min(sd) AS sd1,
       sum(CASE WHEN k > 1 AND role IS NOT NULL AND p_role IS NOT NULL AND role != p_role
                     AND year(sd) BETWEEN 2008 AND 2024 THEN 1 ELSE 0 END) AS n_role_switches,
       bool_or(ek = 'last') AS last_job_end_unknown
FROM rec GROUP BY 1;

CREATE OR REPLACE TEMP TABLE ps AS
SELECT pid, count(*) AS n_switches, sum(is_new::INT) AS n_explore,
       sum((NOT is_new)::INT) AS n_return,
       sum((NOT is_new AND ret_recent)::INT) AS n_return_most_recent,
       sum(ret_fe::INT) AS n_return_former_employer,
       min(sd) AS sw_first, max(sd) AS sw_last, min(S) AS S_start
FROM sw WHERE win GROUP BY 1;

-- one major per person, exactly as 135: the major of the latest education record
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
         round(datediff('day', p.sd1, s.sw_first) / 365.25, 1) AS career_age_first,
         round(datediff('day', p.sd1, s.sw_last) / 365.25, 1) AS career_age_last,
         CASE WHEN m.major IS NULL THEN 'no major' WHEN c.stem = 1 THEN 'STEM'
              WHEN c.stem = 0 THEN 'non-STEM' ELSE 'other' END AS stem,
         coalesce(p.first_role, 'unknown') AS first_role,
         p.n_jobs::INT AS n_jobs, s.n_switches::INT AS n_switches, p.S_final::INT AS S_final,
         s.n_explore::INT AS n_explore, s.n_return::INT AS n_return,
         s.n_return_most_recent::INT AS n_return_most_recent,
         s.n_return_former_employer::INT AS n_return_former_employer,
         round(y.years_total, 2) AS years_total, round(y.years_top1, 2) AS years_top1,
         round(y.years_top2, 2) AS years_top2, y.top1_industry,
         p.n_role_switches::INT AS n_role_switches, p.R_final::INT AS R_final,
         year(p.sd1)::INT AS first_job_year, s.S_start::INT AS S_start,
         p.last_job_end_unknown::INT AS last_job_end_unknown
  FROM ps s
  JOIN pr p ON p.pid = s.pid
  JOIN yrs y ON y.pid = s.pid
  LEFT JOIN pm m ON m.pid = s.pid
  LEFT JOIN cip c ON c.major = m.major
  WHERE s.n_switches >= 2
) TO '__OUT__/person_part___SHARD__.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

COPY (
  SELECT S, count(*) AS n, sum(is_new::INT) AS n_new FROM sw WHERE win GROUP BY 1 ORDER BY 1
) TO '__OUT__/pnew_part___SHARD__.csv' (FORMAT CSV, HEADER);

COPY (
  SELECT __SHARD__ AS shard,
    (SELECT count(*) FROM rec) AS n_rec,
    (SELECT count(*) FROM pr) AS n_person,
    (SELECT count(*) FROM sw) AS n_switch_all_years,
    (SELECT count(*) FROM sw WHERE win) AS n_switch_0824,
    (SELECT count(*) FROM ps) AS n_person_1plus,
    (SELECT count(*) FROM ps WHERE n_switches >= 2) AS n_person_2plus,
    (SELECT coalesce(sum(n_switches), 0) FROM ps WHERE n_switches >= 2) AS n_switch_0824_2plus,
    (SELECT count(*) FROM rec WHERE ek = 'rec') AS rec_end_recorded,
    (SELECT count(*) FROM rec WHERE ek = 'cur') AS rec_end_current,
    (SELECT count(*) FROM rec WHERE ek = 'last') AS rec_end_last_unknown,
    (SELECT count(*) FROM rec WHERE ek = 'next') AS rec_end_next_start
) TO '__OUT__/book_part___SHARD__.csv' (FORMAT CSV, HEADER);
