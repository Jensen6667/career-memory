-- 173: how each earlier spell ended, for the workers of the cleaned destination-choice sample.
-- Used by 173_recorded_exit_fit.py to refit the return odds ratio when an earlier industry
-- counts only if the worker's last spell there has a recorded end date.
-- Spells and their end kind (ek) come from 145_spells.sql:
--   rec    ended at its recorded end date
--   trunc  recorded end is later than the start of the next spell; cut there (rule 3)
--   open   no recorded end; taken to last until the worker's next record
--   cur    ongoing
-- Run on a compute node from the project root:  duckdb < scripts/173_recorded_exit.sql
SET threads = 8;
SET memory_limit = '24GB';

CREATE OR REPLACE TEMP TABLE s AS
SELECT DISTINCT PERSON_ID FROM read_parquet('outputs/107_canonical_clean/moves20.parquet');

COPY (
  SELECT sp.PERSON_ID, sp.k, sp.ind, sp.sd, sp.ed, sp.ek, sp.ed_rec
  FROM read_parquet('outputs/145_spells/spells_part_*.parquet') sp
  WHERE sp.PERSON_ID IN (SELECT PERSON_ID FROM s)
  ORDER BY sp.PERSON_ID, sp.k
) TO 'outputs/173_recorded_exit/spells_sample.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

SELECT ek, count(*) AS n_spells, count(DISTINCT PERSON_ID) AS n_workers
FROM read_parquet('outputs/173_recorded_exit/spells_sample.parquet') GROUP BY ek ORDER BY ek;
