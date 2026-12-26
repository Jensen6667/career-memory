-- 98: yearly tensors for the out-of-time forecasting model, 20% person sample.
-- Sample: hash(PERSON_ID) % 5 = 0 (same filter for all three tensors, consistent panel).
-- The spell table is staged to a scratch parquet once (like 96F) so the ~86M-row
-- intermediate lives on disk, not RAM; all three tensors reuse it. submit_98.slurm
-- removes _sp20_tmp.parquet afterwards.
--
-- Outputs (outputs/98_yearly_tensors/):
--   n_by_year.parquet : (year,i,N)   N = distinct persons with a spell in industry i
--                       active on Dec 31 of year (sd <= d AND (ed IS NULL OR ed > d)),
--                       years 2005-2024.
--   f_by_year.parquet : (year,i,j,F) industry switches: consecutive spells per person
--                       (ORDER BY sd, ind - same tie rule as 95F/96F), j != i, counted
--                       in year(nxt_sd), years 2005-2024.
--   m_by_year.parquet : (year,i,j,M) memory stock at year-end: persons active in i on
--                       Dec 31 of year with a prior spell in j (j != i, different
--                       company, sd strictly before that Dec 31) - 96F stock logic
--                       evaluated at 20 year-end dates, years 2004-2023
--                       (stock at end of y predicts flows in y+1).
-- Deviation from 96F: the current-spell row_number adds ", ind" as a deterministic
-- tie-break (96F ordered by sd DESC only).
PRAGMA memory_limit='150GB';
PRAGMA threads=16;
PRAGMA temp_directory='/scratch/USER/shared/job_shared/.duckdb_tmp';

-- ============ stage the 20% spell table once (reused by N, F, M) ============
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
) TO '/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet'
  (FORMAT PARQUET, COMPRESSION ZSTD);

-- ============ N_i(t): active headcount on Dec 31, years 2005-2024 ============
COPY (
  WITH years AS (
    SELECT y AS year, make_date(y, 12, 31) AS d
    FROM (SELECT unnest(generate_series(2005, 2024)) AS y)
  )
  SELECT yr.year, s.ind AS i, count(DISTINCT s.PERSON_ID) AS N
  FROM read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet') s
  JOIN years yr
    ON s.sd <= yr.d AND (s.ed IS NULL OR s.ed > yr.d)
  GROUP BY 1, 2
  ORDER BY 1, 2
) TO '/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/n_by_year.parquet'
  (FORMAT PARQUET, COMPRESSION ZSTD);

-- ============ F_ij(t): industry switches, counted in year(nxt_sd) ============
COPY (
  WITH ordd AS (
    SELECT ind, lead(ind) OVER w AS j, lead(sd) OVER w AS nxt_sd
    FROM read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet')
    WINDOW w AS (PARTITION BY PERSON_ID ORDER BY sd, ind)
  )
  SELECT year(nxt_sd) AS year, ind AS i, j, count(*) AS F
  FROM ordd
  WHERE j IS NOT NULL AND j != ind
    AND year(nxt_sd) BETWEEN 2005 AND 2024
  GROUP BY 1, 2, 3
  ORDER BY 1, 2, 3
) TO '/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/f_by_year.parquet'
  (FORMAT PARQUET, COMPRESSION ZSTD);

-- ============ M_ij(t): 96F stock logic at year-end, 20 INSERT passes ============
CREATE OR REPLACE TABLE m_acc (year INTEGER, i VARCHAR, j VARCHAR, M BIGINT);

-- ---- M stock at 2004-12-31 ----
INSERT INTO m_acc
WITH cur AS (
  SELECT * FROM (
    SELECT PERSON_ID, ind AS i, co,
           row_number() OVER (PARTITION BY PERSON_ID ORDER BY sd DESC, ind) AS rn
    FROM read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet')
    WHERE sd <= DATE '2004-12-31' AND (ed IS NULL OR ed > DATE '2004-12-31')
  ) WHERE rn = 1
)
SELECT 2004 AS year, c.i, p.ind AS j, count(DISTINCT c.PERSON_ID) AS M
FROM cur c
JOIN read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet') p
  ON p.PERSON_ID = c.PERSON_ID
 AND p.sd < DATE '2004-12-31' AND p.ind != c.i AND p.co != c.co
GROUP BY 2, 3;

-- ---- M stock at 2005-12-31 ----
INSERT INTO m_acc
WITH cur AS (
  SELECT * FROM (
    SELECT PERSON_ID, ind AS i, co,
           row_number() OVER (PARTITION BY PERSON_ID ORDER BY sd DESC, ind) AS rn
    FROM read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet')
    WHERE sd <= DATE '2005-12-31' AND (ed IS NULL OR ed > DATE '2005-12-31')
  ) WHERE rn = 1
)
SELECT 2005 AS year, c.i, p.ind AS j, count(DISTINCT c.PERSON_ID) AS M
FROM cur c
JOIN read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet') p
  ON p.PERSON_ID = c.PERSON_ID
 AND p.sd < DATE '2005-12-31' AND p.ind != c.i AND p.co != c.co
GROUP BY 2, 3;

-- ---- M stock at 2006-12-31 ----
INSERT INTO m_acc
WITH cur AS (
  SELECT * FROM (
    SELECT PERSON_ID, ind AS i, co,
           row_number() OVER (PARTITION BY PERSON_ID ORDER BY sd DESC, ind) AS rn
    FROM read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet')
    WHERE sd <= DATE '2006-12-31' AND (ed IS NULL OR ed > DATE '2006-12-31')
  ) WHERE rn = 1
)
SELECT 2006 AS year, c.i, p.ind AS j, count(DISTINCT c.PERSON_ID) AS M
FROM cur c
JOIN read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet') p
  ON p.PERSON_ID = c.PERSON_ID
 AND p.sd < DATE '2006-12-31' AND p.ind != c.i AND p.co != c.co
GROUP BY 2, 3;

-- ---- M stock at 2007-12-31 ----
INSERT INTO m_acc
WITH cur AS (
  SELECT * FROM (
    SELECT PERSON_ID, ind AS i, co,
           row_number() OVER (PARTITION BY PERSON_ID ORDER BY sd DESC, ind) AS rn
    FROM read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet')
    WHERE sd <= DATE '2007-12-31' AND (ed IS NULL OR ed > DATE '2007-12-31')
  ) WHERE rn = 1
)
SELECT 2007 AS year, c.i, p.ind AS j, count(DISTINCT c.PERSON_ID) AS M
FROM cur c
JOIN read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet') p
  ON p.PERSON_ID = c.PERSON_ID
 AND p.sd < DATE '2007-12-31' AND p.ind != c.i AND p.co != c.co
GROUP BY 2, 3;

-- ---- M stock at 2008-12-31 ----
INSERT INTO m_acc
WITH cur AS (
  SELECT * FROM (
    SELECT PERSON_ID, ind AS i, co,
           row_number() OVER (PARTITION BY PERSON_ID ORDER BY sd DESC, ind) AS rn
    FROM read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet')
    WHERE sd <= DATE '2008-12-31' AND (ed IS NULL OR ed > DATE '2008-12-31')
  ) WHERE rn = 1
)
SELECT 2008 AS year, c.i, p.ind AS j, count(DISTINCT c.PERSON_ID) AS M
FROM cur c
JOIN read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet') p
  ON p.PERSON_ID = c.PERSON_ID
 AND p.sd < DATE '2008-12-31' AND p.ind != c.i AND p.co != c.co
GROUP BY 2, 3;

-- ---- M stock at 2009-12-31 ----
INSERT INTO m_acc
WITH cur AS (
  SELECT * FROM (
    SELECT PERSON_ID, ind AS i, co,
           row_number() OVER (PARTITION BY PERSON_ID ORDER BY sd DESC, ind) AS rn
    FROM read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet')
    WHERE sd <= DATE '2009-12-31' AND (ed IS NULL OR ed > DATE '2009-12-31')
  ) WHERE rn = 1
)
SELECT 2009 AS year, c.i, p.ind AS j, count(DISTINCT c.PERSON_ID) AS M
FROM cur c
JOIN read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet') p
  ON p.PERSON_ID = c.PERSON_ID
 AND p.sd < DATE '2009-12-31' AND p.ind != c.i AND p.co != c.co
GROUP BY 2, 3;

-- ---- M stock at 2010-12-31 ----
INSERT INTO m_acc
WITH cur AS (
  SELECT * FROM (
    SELECT PERSON_ID, ind AS i, co,
           row_number() OVER (PARTITION BY PERSON_ID ORDER BY sd DESC, ind) AS rn
    FROM read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet')
    WHERE sd <= DATE '2010-12-31' AND (ed IS NULL OR ed > DATE '2010-12-31')
  ) WHERE rn = 1
)
SELECT 2010 AS year, c.i, p.ind AS j, count(DISTINCT c.PERSON_ID) AS M
FROM cur c
JOIN read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet') p
  ON p.PERSON_ID = c.PERSON_ID
 AND p.sd < DATE '2010-12-31' AND p.ind != c.i AND p.co != c.co
GROUP BY 2, 3;

-- ---- M stock at 2011-12-31 ----
INSERT INTO m_acc
WITH cur AS (
  SELECT * FROM (
    SELECT PERSON_ID, ind AS i, co,
           row_number() OVER (PARTITION BY PERSON_ID ORDER BY sd DESC, ind) AS rn
    FROM read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet')
    WHERE sd <= DATE '2011-12-31' AND (ed IS NULL OR ed > DATE '2011-12-31')
  ) WHERE rn = 1
)
SELECT 2011 AS year, c.i, p.ind AS j, count(DISTINCT c.PERSON_ID) AS M
FROM cur c
JOIN read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet') p
  ON p.PERSON_ID = c.PERSON_ID
 AND p.sd < DATE '2011-12-31' AND p.ind != c.i AND p.co != c.co
GROUP BY 2, 3;

-- ---- M stock at 2012-12-31 ----
INSERT INTO m_acc
WITH cur AS (
  SELECT * FROM (
    SELECT PERSON_ID, ind AS i, co,
           row_number() OVER (PARTITION BY PERSON_ID ORDER BY sd DESC, ind) AS rn
    FROM read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet')
    WHERE sd <= DATE '2012-12-31' AND (ed IS NULL OR ed > DATE '2012-12-31')
  ) WHERE rn = 1
)
SELECT 2012 AS year, c.i, p.ind AS j, count(DISTINCT c.PERSON_ID) AS M
FROM cur c
JOIN read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet') p
  ON p.PERSON_ID = c.PERSON_ID
 AND p.sd < DATE '2012-12-31' AND p.ind != c.i AND p.co != c.co
GROUP BY 2, 3;

-- ---- M stock at 2013-12-31 ----
INSERT INTO m_acc
WITH cur AS (
  SELECT * FROM (
    SELECT PERSON_ID, ind AS i, co,
           row_number() OVER (PARTITION BY PERSON_ID ORDER BY sd DESC, ind) AS rn
    FROM read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet')
    WHERE sd <= DATE '2013-12-31' AND (ed IS NULL OR ed > DATE '2013-12-31')
  ) WHERE rn = 1
)
SELECT 2013 AS year, c.i, p.ind AS j, count(DISTINCT c.PERSON_ID) AS M
FROM cur c
JOIN read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet') p
  ON p.PERSON_ID = c.PERSON_ID
 AND p.sd < DATE '2013-12-31' AND p.ind != c.i AND p.co != c.co
GROUP BY 2, 3;

-- ---- M stock at 2014-12-31 ----
INSERT INTO m_acc
WITH cur AS (
  SELECT * FROM (
    SELECT PERSON_ID, ind AS i, co,
           row_number() OVER (PARTITION BY PERSON_ID ORDER BY sd DESC, ind) AS rn
    FROM read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet')
    WHERE sd <= DATE '2014-12-31' AND (ed IS NULL OR ed > DATE '2014-12-31')
  ) WHERE rn = 1
)
SELECT 2014 AS year, c.i, p.ind AS j, count(DISTINCT c.PERSON_ID) AS M
FROM cur c
JOIN read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet') p
  ON p.PERSON_ID = c.PERSON_ID
 AND p.sd < DATE '2014-12-31' AND p.ind != c.i AND p.co != c.co
GROUP BY 2, 3;

-- ---- M stock at 2015-12-31 ----
INSERT INTO m_acc
WITH cur AS (
  SELECT * FROM (
    SELECT PERSON_ID, ind AS i, co,
           row_number() OVER (PARTITION BY PERSON_ID ORDER BY sd DESC, ind) AS rn
    FROM read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet')
    WHERE sd <= DATE '2015-12-31' AND (ed IS NULL OR ed > DATE '2015-12-31')
  ) WHERE rn = 1
)
SELECT 2015 AS year, c.i, p.ind AS j, count(DISTINCT c.PERSON_ID) AS M
FROM cur c
JOIN read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet') p
  ON p.PERSON_ID = c.PERSON_ID
 AND p.sd < DATE '2015-12-31' AND p.ind != c.i AND p.co != c.co
GROUP BY 2, 3;

-- ---- M stock at 2016-12-31 ----
INSERT INTO m_acc
WITH cur AS (
  SELECT * FROM (
    SELECT PERSON_ID, ind AS i, co,
           row_number() OVER (PARTITION BY PERSON_ID ORDER BY sd DESC, ind) AS rn
    FROM read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet')
    WHERE sd <= DATE '2016-12-31' AND (ed IS NULL OR ed > DATE '2016-12-31')
  ) WHERE rn = 1
)
SELECT 2016 AS year, c.i, p.ind AS j, count(DISTINCT c.PERSON_ID) AS M
FROM cur c
JOIN read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet') p
  ON p.PERSON_ID = c.PERSON_ID
 AND p.sd < DATE '2016-12-31' AND p.ind != c.i AND p.co != c.co
GROUP BY 2, 3;

-- ---- M stock at 2017-12-31 ----
INSERT INTO m_acc
WITH cur AS (
  SELECT * FROM (
    SELECT PERSON_ID, ind AS i, co,
           row_number() OVER (PARTITION BY PERSON_ID ORDER BY sd DESC, ind) AS rn
    FROM read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet')
    WHERE sd <= DATE '2017-12-31' AND (ed IS NULL OR ed > DATE '2017-12-31')
  ) WHERE rn = 1
)
SELECT 2017 AS year, c.i, p.ind AS j, count(DISTINCT c.PERSON_ID) AS M
FROM cur c
JOIN read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet') p
  ON p.PERSON_ID = c.PERSON_ID
 AND p.sd < DATE '2017-12-31' AND p.ind != c.i AND p.co != c.co
GROUP BY 2, 3;

-- ---- M stock at 2018-12-31 ----
INSERT INTO m_acc
WITH cur AS (
  SELECT * FROM (
    SELECT PERSON_ID, ind AS i, co,
           row_number() OVER (PARTITION BY PERSON_ID ORDER BY sd DESC, ind) AS rn
    FROM read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet')
    WHERE sd <= DATE '2018-12-31' AND (ed IS NULL OR ed > DATE '2018-12-31')
  ) WHERE rn = 1
)
SELECT 2018 AS year, c.i, p.ind AS j, count(DISTINCT c.PERSON_ID) AS M
FROM cur c
JOIN read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet') p
  ON p.PERSON_ID = c.PERSON_ID
 AND p.sd < DATE '2018-12-31' AND p.ind != c.i AND p.co != c.co
GROUP BY 2, 3;

-- ---- M stock at 2019-12-31 ----
INSERT INTO m_acc
WITH cur AS (
  SELECT * FROM (
    SELECT PERSON_ID, ind AS i, co,
           row_number() OVER (PARTITION BY PERSON_ID ORDER BY sd DESC, ind) AS rn
    FROM read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet')
    WHERE sd <= DATE '2019-12-31' AND (ed IS NULL OR ed > DATE '2019-12-31')
  ) WHERE rn = 1
)
SELECT 2019 AS year, c.i, p.ind AS j, count(DISTINCT c.PERSON_ID) AS M
FROM cur c
JOIN read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet') p
  ON p.PERSON_ID = c.PERSON_ID
 AND p.sd < DATE '2019-12-31' AND p.ind != c.i AND p.co != c.co
GROUP BY 2, 3;

-- ---- M stock at 2020-12-31 ----
INSERT INTO m_acc
WITH cur AS (
  SELECT * FROM (
    SELECT PERSON_ID, ind AS i, co,
           row_number() OVER (PARTITION BY PERSON_ID ORDER BY sd DESC, ind) AS rn
    FROM read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet')
    WHERE sd <= DATE '2020-12-31' AND (ed IS NULL OR ed > DATE '2020-12-31')
  ) WHERE rn = 1
)
SELECT 2020 AS year, c.i, p.ind AS j, count(DISTINCT c.PERSON_ID) AS M
FROM cur c
JOIN read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet') p
  ON p.PERSON_ID = c.PERSON_ID
 AND p.sd < DATE '2020-12-31' AND p.ind != c.i AND p.co != c.co
GROUP BY 2, 3;

-- ---- M stock at 2021-12-31 ----
INSERT INTO m_acc
WITH cur AS (
  SELECT * FROM (
    SELECT PERSON_ID, ind AS i, co,
           row_number() OVER (PARTITION BY PERSON_ID ORDER BY sd DESC, ind) AS rn
    FROM read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet')
    WHERE sd <= DATE '2021-12-31' AND (ed IS NULL OR ed > DATE '2021-12-31')
  ) WHERE rn = 1
)
SELECT 2021 AS year, c.i, p.ind AS j, count(DISTINCT c.PERSON_ID) AS M
FROM cur c
JOIN read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet') p
  ON p.PERSON_ID = c.PERSON_ID
 AND p.sd < DATE '2021-12-31' AND p.ind != c.i AND p.co != c.co
GROUP BY 2, 3;

-- ---- M stock at 2022-12-31 ----
INSERT INTO m_acc
WITH cur AS (
  SELECT * FROM (
    SELECT PERSON_ID, ind AS i, co,
           row_number() OVER (PARTITION BY PERSON_ID ORDER BY sd DESC, ind) AS rn
    FROM read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet')
    WHERE sd <= DATE '2022-12-31' AND (ed IS NULL OR ed > DATE '2022-12-31')
  ) WHERE rn = 1
)
SELECT 2022 AS year, c.i, p.ind AS j, count(DISTINCT c.PERSON_ID) AS M
FROM cur c
JOIN read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet') p
  ON p.PERSON_ID = c.PERSON_ID
 AND p.sd < DATE '2022-12-31' AND p.ind != c.i AND p.co != c.co
GROUP BY 2, 3;

-- ---- M stock at 2023-12-31 ----
INSERT INTO m_acc
WITH cur AS (
  SELECT * FROM (
    SELECT PERSON_ID, ind AS i, co,
           row_number() OVER (PARTITION BY PERSON_ID ORDER BY sd DESC, ind) AS rn
    FROM read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet')
    WHERE sd <= DATE '2023-12-31' AND (ed IS NULL OR ed > DATE '2023-12-31')
  ) WHERE rn = 1
)
SELECT 2023 AS year, c.i, p.ind AS j, count(DISTINCT c.PERSON_ID) AS M
FROM cur c
JOIN read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/_sp20_tmp.parquet') p
  ON p.PERSON_ID = c.PERSON_ID
 AND p.sd < DATE '2023-12-31' AND p.ind != c.i AND p.co != c.co
GROUP BY 2, 3;

COPY (SELECT * FROM m_acc ORDER BY year, i, j)
  TO '/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/m_by_year.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
DROP TABLE m_acc;

-- ============ verify ============
SELECT 'N' AS tensor, count(*) AS cells, count(DISTINCT year) AS n_years,
       min(year) AS y0, max(year) AS y1, sum(N) AS total
FROM read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/n_by_year.parquet')
UNION ALL
SELECT 'F', count(*), count(DISTINCT year), min(year), max(year), sum(F)
FROM read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/f_by_year.parquet')
UNION ALL
SELECT 'M', count(*), count(DISTINCT year), min(year), max(year), sum(M)
FROM read_parquet('/scratch/USER/shared/job_shared/outputs/98_yearly_tensors/m_by_year.parquet');
