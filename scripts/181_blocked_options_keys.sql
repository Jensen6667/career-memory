-- 181_blocked_options_keys.sql : input for 181_blocked_options.sql, written on the local machine
-- One row per held option of the kernel choice sets (147): choice set (= row of switch20), worker, industry,
-- start of the new job.
-- usage (from the project root): mkdir -p outputs/181_blocked_options && duckdb < scripts/181_blocked_options_keys.sql
COPY (
  SELECT m.menu, s.PERSON_ID, m.k, s.nxt_sd
  FROM read_parquet('outputs/147_kernel_empirical/menus.parquet') m
  JOIN (SELECT file_row_number AS menu, PERSON_ID, nxt_sd
        FROM read_parquet('outputs/145_spells/switch20.parquet', file_row_number = true)) s USING (menu)
  WHERE m.ret = 1
  ORDER BY m.menu, m.k
) TO 'outputs/181_blocked_options/keys.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
SELECT count(*) AS held_options, count(DISTINCT menu) AS switches, count(DISTINCT PERSON_ID) AS workers
FROM read_parquet('outputs/181_blocked_options/keys.parquet');
