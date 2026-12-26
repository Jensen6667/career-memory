-- 131: flow tables for the results pack:
--   industry-to-industry switch matrix (pooled 2008-2024 and by year), and role
--   composition / role flows by destination year and by career stage.
-- Universe: 95F dated full-population parts = consecutive job pairs that change
-- industry or role; destination start year 2008-2024. stage = jobs recorded before
-- the origin job (9 = 9+). Run on the cluster: sbatch scripts/131_flow_tables.slurm
PRAGMA memory_limit='120GB';
PRAGMA threads=16;
PRAGMA temp_directory='/scratch/USER/shared/job_shared/.duckdb_tmp';

CREATE OR REPLACE TEMP TABLE mv AS
SELECT i, j, cur_role, nxt_role, year(nxt_sd) AS yr,
       LEAST(COALESCE(len(prior), 0), 9) AS stage
FROM read_parquet('/scratch/USER/shared/job_shared/outputs/95F_dated_full/part_*.parquet')
WHERE nxt_sd IS NOT NULL AND year(nxt_sd) BETWEEN 2008 AND 2024;

COPY (
  WITH f AS (SELECT i, j, count(*) AS F FROM mv WHERE i != j GROUP BY 1, 2)
  SELECT i AS origin_industry, j AS destination_industry, F AS n_switches,
         F / sum(F) OVER (PARTITION BY i) AS p_destination_given_origin
  FROM f ORDER BY 1, 2
) TO '/scratch/USER/shared/job_shared/outputs/131_flow_tables/industry_switch_matrix_2008_2024.csv' (FORMAT CSV, HEADER);

COPY (
  SELECT yr AS destination_year, i AS origin_industry, j AS destination_industry, count(*) AS n_switches
  FROM mv WHERE i != j GROUP BY 1, 2, 3 ORDER BY 1, 2, 3
) TO '/scratch/USER/shared/job_shared/outputs/131_flow_tables/industry_switch_matrix_by_year.csv' (FORMAT CSV, HEADER);

COPY (
  SELECT yr AS destination_year, nxt_role AS role, count(*) AS n,
         count(*) / sum(count(*)) OVER (PARTITION BY yr) AS share
  FROM mv WHERE nxt_role IS NOT NULL GROUP BY 1, 2 ORDER BY 1, 2
) TO '/scratch/USER/shared/job_shared/outputs/131_flow_tables/role_share_by_year.csv' (FORMAT CSV, HEADER);

COPY (
  SELECT stage AS career_stage, cur_role AS role, count(*) AS n,
         count(*) / sum(count(*)) OVER (PARTITION BY stage) AS share
  FROM mv WHERE cur_role IS NOT NULL GROUP BY 1, 2 ORDER BY 1, 2
) TO '/scratch/USER/shared/job_shared/outputs/131_flow_tables/role_share_by_stage.csv' (FORMAT CSV, HEADER);

COPY (
  SELECT yr AS destination_year, cur_role AS origin_role, nxt_role AS destination_role, count(*) AS n
  FROM mv WHERE cur_role IS NOT NULL AND nxt_role IS NOT NULL AND cur_role != nxt_role
  GROUP BY 1, 2, 3 ORDER BY 1, 2, 3
) TO '/scratch/USER/shared/job_shared/outputs/131_flow_tables/role_flows_by_year.csv' (FORMAT CSV, HEADER);

COPY (
  SELECT stage AS career_stage, cur_role AS origin_role, nxt_role AS destination_role, count(*) AS n
  FROM mv WHERE cur_role IS NOT NULL AND nxt_role IS NOT NULL AND cur_role != nxt_role
  GROUP BY 1, 2, 3 ORDER BY 1, 2, 3
) TO '/scratch/USER/shared/job_shared/outputs/131_flow_tables/role_flows_by_stage.csv' (FORMAT CSV, HEADER);

SELECT 'rows' AS what, count(*) FROM mv;
