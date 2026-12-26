-- 99: person-year risk panel for the 3-layer career simulator (hazard -> switch -> destination).
-- 20% person sample hash(PERSON_ID)%5=0 (same panel/sample as 98_yearly_tensors).
-- Spell table staged once to a scratch parquet (96F/98 convention); submit_99.slurm removes _*.parquet.
--
-- ============================ definitions ============================
-- Spell   : one experience row with valid START_DATE, COMPANY_INDUSTRY, COMPANY_ID.
--           Dates parsed as in 95F/96F/98: YYYY-MM -> first of month, YYYY -> Jan 1;
--           END_DATE NULL = open (never filled with "today").
-- Order   : per person, spells ordered by (sd, ind) -- the tie rule of 95F/96F/98's
--           lead() windows. `ord` materializes this order so later windows are deterministic.
-- Industry run ("industry spell"): maximal block of consecutive spells (in `ord` order) with
--           the same ind. run_sd = sd of the run's first spell. A person switching companies
--           within the same industry stays in the same run.
-- At risk in year t: person has >=1 spell active on d = Dec-31 of (t-1)
--           (sd <= d AND (ed IS NULL OR ed > d)). Their current spell at d is the active
--           spell with row_number() ORDER BY sd DESC, ind = 1 (98's M-tensor `cur` rule),
--           and their current run is that spell's run.
-- tenure  : (d - run_sd)/365.25 years, i.e. time in the current industry run, not the
--           current company. Bands: 0-1 / 1-2 / 2-3 / 3-5 / 5-10 / 10+.
-- is_home : the run's industry was already held before this run started, i.e. the person
--           has a spell with the same ind strictly earlier in `ord` order than the run's
--           first spell (min over the run of the per-(person,ind) occurrence rank > 1).
-- Left in year t (n_left / switched): the current run has a next run and that next run's
--           first spell starts in calendar year t:  year(nxt_run_sd) = t.
--           This is "the person has an industry switch event (95F/96F/98 pair rule
--           j != ind) with year(nxt_sd) = t" for the switch that closes the current run.
--           Edge cases:
--           * year(nxt_run_sd) < t  (overlap boomerang: a later-industry spell started and
--             ended before d, so the current spell still belongs to the older run):
--             counted as stayed -- the switch event was already counted in the year it
--             happened, when the person was at risk for that year.
--           * multiple switches within t: the panel row records switched=1 and
--             dest_industry = the first next run's industry.
--           * switch events by persons not active at the prior Dec-31 (job started and
--             switched within the same year, after a gap) exist in the 98 F-tensor but have
--             no risk row here -- so sum(n_left) < sum(F). flows_at_risk quantifies this.
-- eval_sample S_distinct_held: distinct industries with a spell starting on or before d
--           (includes the current industry). prior_inds = the other held industries,
--           most-recently-started first (NULL when none, i.e. S=1). Strictly t-1 info.
--
-- Outputs (outputs/99_person_year/):
--   hazard_cells.parquet        : (year 2006-2024, tenure_band, is_home) n_at_risk, n_left.
--   hazard_cells_by_ind.parquet : same + cur_industry i -- lets 100_simulate_eval build
--                                 per-industry predicted outflows O_i and the last-rate
--                                 baseline at 20% scale instead of from the noisy 1% sample.
--   flows_at_risk.parquet       : (year, i, j, F_ar) switches by at-risk persons -- the
--                                 flow matrix in the same universe as the hazard
--                                 (actuals for the L3 chain).
--   eval_sample.parquet         : person-year rows, hash(PERSON_ID)%100=0 (1%), years
--                                 2018-2024 (2018-19 = train tail for person-level EPR
--                                 params + last-rate warm-up; 2020-24 = test).
PRAGMA memory_limit='150GB';
PRAGMA threads=16;
PRAGMA temp_directory='/scratch/USER/shared/job_shared/.duckdb_tmp';

-- ============ stage the 20% spell table once (95F/96F/98 date conventions) ============
COPY (
  SELECT PERSON_ID, COMPANY_INDUSTRY AS ind, COMPANY_ID AS co,
         make_date(left(START_DATE,4)::INT,
           CASE WHEN length(START_DATE)>=7 THEN substr(START_DATE,6,2)::INT ELSE 1 END, 1) AS sd,
         CASE WHEN END_DATE IS NOT NULL AND length(END_DATE)>=4 THEN
           make_date(left(END_DATE,4)::INT,
             CASE WHEN length(END_DATE)>=7 THEN substr(END_DATE,6,2)::INT ELSE 1 END, 1)
         ELSE NULL END AS ed
  FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/01_experience_us/experience_us.parquet')
  WHERE START_DATE IS NOT NULL AND length(START_DATE)>=4
    AND COMPANY_INDUSTRY IS NOT NULL AND COMPANY_ID IS NOT NULL
    AND hash(PERSON_ID) % 5 = 0
) TO '/scratch/USER/shared/job_shared/outputs/99_person_year/_sp20_tmp.parquet'
  (FORMAT PARQUET, COMPRESSION ZSTD);

-- ============ spells + industry-run ids ============
-- ord materializes the (sd, ind) order once so the two stacked windows (lag -> cumsum)
-- see the same order even across sd ties. rn_same_ind = occurrence rank of this ind for
-- this person (min over a run > 1  <=>  the run's industry was held before => is_home).
COPY (
  SELECT PERSON_ID, ind, sd, ed, ord, rn_same_ind,
         sum(new_run) OVER (PARTITION BY PERSON_ID ORDER BY ord
                            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS run_id
  FROM (
    SELECT *, CASE WHEN lag(ind) OVER (PARTITION BY PERSON_ID ORDER BY ord)
                        IS DISTINCT FROM ind THEN 1 ELSE 0 END AS new_run
    FROM (
      SELECT PERSON_ID, ind, sd, ed,
             row_number() OVER (PARTITION BY PERSON_ID ORDER BY sd, ind) AS ord,
             row_number() OVER (PARTITION BY PERSON_ID, ind ORDER BY sd) AS rn_same_ind
      FROM read_parquet('/scratch/USER/shared/job_shared/outputs/99_person_year/_sp20_tmp.parquet')
    )
  )
) TO '/scratch/USER/shared/job_shared/outputs/99_person_year/_spr_tmp.parquet'
  (FORMAT PARQUET, COMPRESSION ZSTD);

-- ============ run table: one row per industry run ============
COPY (
  SELECT PERSON_ID, run_id, ind, run_sd, (min_rn > 1) AS is_home,
         lead(run_sd) OVER w AS nxt_run_sd,
         lead(ind)    OVER w AS nxt_ind
  FROM (
    SELECT PERSON_ID, run_id, ind, min(sd) AS run_sd, min(rn_same_ind) AS min_rn
    FROM read_parquet('/scratch/USER/shared/job_shared/outputs/99_person_year/_spr_tmp.parquet')
    GROUP BY 1, 2, 3
  )
  WINDOW w AS (PARTITION BY PERSON_ID ORDER BY run_id)
) TO '/scratch/USER/shared/job_shared/outputs/99_person_year/_runs_tmp.parquet'
  (FORMAT PARQUET, COMPRESSION ZSTD);

-- ============ person-year risk panel (years 2006-2024, at-risk at Dec-31 of year-1) ============
COPY (
  WITH years AS (
    SELECT y + 1 AS year, make_date(y, 12, 31) AS d
    FROM (SELECT unnest(generate_series(2005, 2023)) AS y)
  ),
  active AS (
    SELECT s.PERSON_ID, y.year, y.d, s.run_id,
           row_number() OVER (PARTITION BY s.PERSON_ID, y.year
                              ORDER BY s.sd DESC, s.ind) AS rn
    FROM read_parquet('/scratch/USER/shared/job_shared/outputs/99_person_year/_spr_tmp.parquet') s
    JOIN years y ON s.sd <= y.d AND (s.ed IS NULL OR s.ed > y.d)
  ),
  cur AS (SELECT PERSON_ID, year, d, run_id FROM active WHERE rn = 1)
  SELECT c.PERSON_ID, c.year, c.d,
         r.ind AS cur_industry,
         date_diff('day', r.run_sd, c.d) / 365.25 AS tenure_years,
         CASE WHEN date_diff('day', r.run_sd, c.d) / 365.25 < 1  THEN '0-1'
              WHEN date_diff('day', r.run_sd, c.d) / 365.25 < 2  THEN '1-2'
              WHEN date_diff('day', r.run_sd, c.d) / 365.25 < 3  THEN '2-3'
              WHEN date_diff('day', r.run_sd, c.d) / 365.25 < 5  THEN '3-5'
              WHEN date_diff('day', r.run_sd, c.d) / 365.25 < 10 THEN '5-10'
              ELSE '10+' END AS tenure_band,
         r.is_home,
         (r.nxt_run_sd IS NOT NULL AND year(r.nxt_run_sd) = c.year) AS switched,
         CASE WHEN r.nxt_run_sd IS NOT NULL AND year(r.nxt_run_sd) = c.year
              THEN r.nxt_ind END AS dest_industry
  FROM cur c
  JOIN read_parquet('/scratch/USER/shared/job_shared/outputs/99_person_year/_runs_tmp.parquet') r
    USING (PERSON_ID, run_id)
) TO '/scratch/USER/shared/job_shared/outputs/99_person_year/_risk_tmp.parquet'
  (FORMAT PARQUET, COMPRESSION ZSTD);

-- ============ (a) hazard cells: year x tenure_band x is_home ============
COPY (
  SELECT year, tenure_band, is_home,
         count(*) AS n_at_risk, sum(switched::INT) AS n_left
  FROM read_parquet('/scratch/USER/shared/job_shared/outputs/99_person_year/_risk_tmp.parquet')
  GROUP BY 1, 2, 3 ORDER BY 1, 2, 3
) TO '/scratch/USER/shared/job_shared/outputs/99_person_year/hazard_cells.parquet'
  (FORMAT PARQUET, COMPRESSION ZSTD);

-- ============ (c) hazard cells by current industry ============
COPY (
  SELECT year, cur_industry AS i, tenure_band, is_home,
         count(*) AS n_at_risk, sum(switched::INT) AS n_left
  FROM read_parquet('/scratch/USER/shared/job_shared/outputs/99_person_year/_risk_tmp.parquet')
  GROUP BY 1, 2, 3, 4 ORDER BY 1, 2, 3, 4
) TO '/scratch/USER/shared/job_shared/outputs/99_person_year/hazard_cells_by_ind.parquet'
  (FORMAT PARQUET, COMPRESSION ZSTD);

-- ============ (d) flows by at-risk switchers (actuals for the L3 chain) ============
COPY (
  SELECT year, cur_industry AS i, dest_industry AS j, count(*) AS F_ar
  FROM read_parquet('/scratch/USER/shared/job_shared/outputs/99_person_year/_risk_tmp.parquet')
  WHERE switched
  GROUP BY 1, 2, 3 ORDER BY 1, 2, 3
) TO '/scratch/USER/shared/job_shared/outputs/99_person_year/flows_at_risk.parquet'
  (FORMAT PARQUET, COMPRESSION ZSTD);

-- ============ (b) eval_sample: 1% persons, years 2018-2024, + held-history ============
COPY (
  WITH ev AS (
    SELECT * FROM read_parquet('/scratch/USER/shared/job_shared/outputs/99_person_year/_risk_tmp.parquet')
    WHERE hash(PERSON_ID) % 100 = 0 AND year BETWEEN 2018 AND 2024
  ),
  hist AS (          -- distinct industries held up to d (start on/before d), with recency
    SELECT e.PERSON_ID, e.year, e.cur_industry, s.ind, max(s.sd) AS last_sd
    FROM ev e
    JOIN (SELECT PERSON_ID, ind, sd
          FROM read_parquet('/scratch/USER/shared/job_shared/outputs/99_person_year/_spr_tmp.parquet')
          WHERE hash(PERSON_ID) % 100 = 0) s
      ON s.PERSON_ID = e.PERSON_ID AND s.sd <= e.d
    GROUP BY 1, 2, 3, 4
  ),
  hagg AS (
    SELECT PERSON_ID, year,
           count(*) AS S_distinct_held,
           array_agg(ind ORDER BY last_sd DESC) FILTER (WHERE ind != cur_industry) AS prior_inds
    FROM hist GROUP BY 1, 2
  )
  SELECT e.PERSON_ID, e.year, e.cur_industry, e.tenure_years, e.tenure_band, e.is_home,
         g.S_distinct_held, g.prior_inds,          -- prior_inds NULL <=> S=1
         e.switched::INT AS switched, e.dest_industry
  FROM ev e JOIN hagg g USING (PERSON_ID, year)
) TO '/scratch/USER/shared/job_shared/outputs/99_person_year/eval_sample.parquet'
  (FORMAT PARQUET, COMPRESSION ZSTD);

-- ============ verify ============
SELECT year, sum(n_at_risk) AS at_risk, sum(n_left) AS left_, sum(n_left)::DOUBLE/sum(n_at_risk) AS switch_rate
FROM read_parquet('/scratch/USER/shared/job_shared/outputs/99_person_year/hazard_cells.parquet')
GROUP BY 1 ORDER BY 1;
SELECT tenure_band, is_home, sum(n_left)::DOUBLE/sum(n_at_risk) AS hazard_train_pooled
FROM read_parquet('/scratch/USER/shared/job_shared/outputs/99_person_year/hazard_cells.parquet')
WHERE year <= 2019 GROUP BY 1, 2 ORDER BY 1, 2;
SELECT (SELECT sum(F_ar) FROM read_parquet('/scratch/USER/shared/job_shared/outputs/99_person_year/flows_at_risk.parquet') WHERE year BETWEEN 2006 AND 2024) AS f_at_risk_total,
       (SELECT count(*)  FROM read_parquet('/scratch/USER/shared/job_shared/outputs/99_person_year/eval_sample.parquet')) AS eval_rows,
       (SELECT count(*)  FROM read_parquet('/scratch/USER/shared/job_shared/outputs/99_person_year/eval_sample.parquet') WHERE switched=1 AND dest_industry IS NULL) AS eval_bad_dest;
