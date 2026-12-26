-- person -> one field of study, for the 5% sampled persons. Light enough for a compute node.
PRAGMA memory_limit='110GB';
PRAGMA threads=16;
COPY (
  SELECT PERSON_ID, any_value(major) AS major
  FROM (
    SELECT ed.PERSON_ID, lower(trim(mj.MAJOR)) AS major
    FROM (SELECT CAST(ID AS VARCHAR) AS eid, PERSON_ID
          FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/03_education_us/*.parquet')
          WHERE hash(PERSON_ID) % 20 = 0) ed
    JOIN (SELECT CAST(EDUCATION_ID AS VARCHAR) AS eid, MAJOR
          FROM read_parquet('/scratch/USER/shared/job_shared/data/interim/04_major_us/*.parquet')
          WHERE MAJOR IS NOT NULL) mj USING (eid)
  )
  GROUP BY PERSON_ID
) TO '/scratch/USER/shared/job_shared/outputs/83_person_major/pm.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
