-- 96: "career diaspora" stock for memory-augmented gravity (20% persons).
-- M_ij = persons whose spell is active on 2018-01-01 in industry i and who previously
-- held industry j at a different company (stock predetermined w.r.t. post-2018 flows).
-- F_ij = post-2018 switch flows on the same sample. Local step: PPML + FE + log(1+M).
PRAGMA memory_limit='100GB';
PRAGMA threads=16;
CREATE TEMP TABLE sp AS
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
    AND hash(PERSON_ID) % 5 = 0;

CREATE TEMP TABLE cur AS
  SELECT * FROM (
    SELECT PERSON_ID, ind AS i, co,
           row_number() OVER (PARTITION BY PERSON_ID ORDER BY sd DESC) AS rn
    FROM sp
    WHERE sd <= DATE '2018-01-01' AND (ed IS NULL OR ed > DATE '2018-01-01')
  ) WHERE rn = 1;

COPY (
  SELECT c.i, p.ind AS j, count(DISTINCT c.PERSON_ID) AS M
  FROM cur c
  JOIN sp p ON p.PERSON_ID = c.PERSON_ID
           AND p.sd < DATE '2018-01-01' AND p.ind != c.i AND p.co != c.co
  GROUP BY 1, 2
) TO '/scratch/USER/shared/job_shared/outputs/96_mij/mij.parquet'
  (FORMAT PARQUET, COMPRESSION ZSTD);

COPY (
  WITH ordd AS (
    SELECT ind, lead(ind) OVER w AS j, lead(sd) OVER w AS nxt_sd
    FROM sp WINDOW w AS (PARTITION BY PERSON_ID ORDER BY sd, ind)
  )
  SELECT ind AS i, j, count(*) AS F
  FROM ordd
  WHERE j IS NOT NULL AND j != ind AND nxt_sd >= DATE '2018-01-01'
  GROUP BY 1, 2
) TO '/scratch/USER/shared/job_shared/outputs/96_mij/fpost.parquet'
  (FORMAT PARQUET, COMPRESSION ZSTD);
