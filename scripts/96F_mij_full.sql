-- 96F: "career diaspora" stock M_ij + post-2018 flows F_ij at full population (100%).
-- The spell table is materialized to a scratch parquet (instead of a TEMP TABLE) so the
-- 432M-row intermediate lives on disk, not in RAM; joins/windows spill via temp_directory.
-- The slurm script removes _sp_tmp.parquet afterwards.
PRAGMA memory_limit='150GB';
PRAGMA threads=16;
PRAGMA temp_directory='/scratch/USER/shared/job_shared/.duckdb_tmp';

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
) TO '/scratch/USER/shared/job_shared/outputs/96F_mij_full/_sp_tmp.parquet'
  (FORMAT PARQUET, COMPRESSION ZSTD);

-- stock: persons active in i on 2018-01-01 who previously held j at a different company
COPY (
  WITH cur AS (
    SELECT * FROM (
      SELECT PERSON_ID, ind AS i, co,
             row_number() OVER (PARTITION BY PERSON_ID ORDER BY sd DESC) AS rn
      FROM read_parquet('/scratch/USER/shared/job_shared/outputs/96F_mij_full/_sp_tmp.parquet')
      WHERE sd <= DATE '2018-01-01' AND (ed IS NULL OR ed > DATE '2018-01-01')
    ) WHERE rn = 1
  )
  SELECT c.i, p.ind AS j, count(DISTINCT c.PERSON_ID) AS M
  FROM cur c
  JOIN read_parquet('/scratch/USER/shared/job_shared/outputs/96F_mij_full/_sp_tmp.parquet') p
    ON p.PERSON_ID = c.PERSON_ID
   AND p.sd < DATE '2018-01-01' AND p.ind != c.i AND p.co != c.co
  GROUP BY 1, 2
) TO '/scratch/USER/shared/job_shared/outputs/96F_mij_full/mij.parquet'
  (FORMAT PARQUET, COMPRESSION ZSTD);

-- flows: post-2018 industry switches on the same (now full) sample
COPY (
  WITH ordd AS (
    SELECT ind, lead(ind) OVER w AS j, lead(sd) OVER w AS nxt_sd
    FROM read_parquet('/scratch/USER/shared/job_shared/outputs/96F_mij_full/_sp_tmp.parquet')
    WINDOW w AS (PARTITION BY PERSON_ID ORDER BY sd, ind)
  )
  SELECT ind AS i, j, count(*) AS F
  FROM ordd
  WHERE j IS NOT NULL AND j != ind AND nxt_sd >= DATE '2018-01-01'
  GROUP BY 1, 2
) TO '/scratch/USER/shared/job_shared/outputs/96F_mij_full/fpost.parquet'
  (FORMAT PARQUET, COMPRESSION ZSTD);

SELECT (SELECT count(*) FROM read_parquet('/scratch/USER/shared/job_shared/outputs/96F_mij_full/mij.parquet'))   AS mij_cells,
       (SELECT sum(M)    FROM read_parquet('/scratch/USER/shared/job_shared/outputs/96F_mij_full/mij.parquet'))   AS mij_total,
       (SELECT count(*) FROM read_parquet('/scratch/USER/shared/job_shared/outputs/96F_mij_full/fpost.parquet')) AS fpost_cells,
       (SELECT sum(F)    FROM read_parquet('/scratch/USER/shared/job_shared/outputs/96F_mij_full/fpost.parquet')) AS fpost_total;
