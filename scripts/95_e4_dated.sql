-- 95: dated choice-set rebuild (5% persons). Adds START/END dates + role to each move
-- and a STRUCT array of strictly-prior spells.
PRAGMA memory_limit='100GB';
PRAGMA threads=16;
CREATE TEMP TABLE mv AS (
  WITH sp AS (
    SELECT PERSON_ID, COMPANY_INDUSTRY AS ind, COMPANY_ID AS co, TITLE_ROLE AS role,
           make_date(left(START_DATE,4)::INT,
             CASE WHEN length(START_DATE)>=7 THEN substr(START_DATE,6,2)::INT ELSE 1 END, 1) AS sd,
           CASE WHEN END_DATE IS NOT NULL AND length(END_DATE)>=4 THEN
             make_date(left(END_DATE,4)::INT,
               CASE WHEN length(END_DATE)>=7 THEN substr(END_DATE,6,2)::INT ELSE 1 END, 1)
           ELSE NULL END AS ed
    FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/01_experience_us/experience_us.parquet')
    WHERE START_DATE IS NOT NULL AND length(START_DATE)>=4
      AND COMPANY_INDUSTRY IS NOT NULL AND COMPANY_ID IS NOT NULL
      AND hash(PERSON_ID) % 20 = 0
  ),
  ordd AS (
    SELECT PERSON_ID, ind, co, role, sd, ed,
      array_agg(struct_pack(ind:=ind, co:=co, role:=role, sd:=sd, ed:=ed))
        OVER (PARTITION BY PERSON_ID ORDER BY sd, ind
              ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prior,
      lead(ind)  OVER w AS j,
      lead(co)   OVER w AS nxt_co,
      lead(role) OVER w AS nxt_role,
      lead(sd)   OVER w AS nxt_sd
    FROM sp
    WINDOW w AS (PARTITION BY PERSON_ID ORDER BY sd, ind)
  )
  SELECT PERSON_ID, ind AS i, j, co AS cur_co, role AS cur_role, sd, ed,
         nxt_co, nxt_role, nxt_sd, prior
  FROM ordd
  WHERE j IS NOT NULL
    AND (j != ind OR (role IS NOT NULL AND nxt_role IS NOT NULL AND nxt_role != role))
);
SELECT count(*) AS moves, count(DISTINCT PERSON_ID) AS persons FROM mv;
COPY (SELECT * FROM mv)
  TO '/scratch/USER/shared/job_shared/outputs/95_e4_dated/moves_dated.parquet'
  (FORMAT PARQUET, COMPRESSION ZSTD);
