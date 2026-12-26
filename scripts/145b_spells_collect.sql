-- 145b: collect the per-shard outputs of 145 into the files the local fits need.
-- Run from the project root after all shards of 145 exist. Mirrors 107:
--   switch20.parquet  about 2% of the industry switches of 2008-2024: persons of parts 0-1
--                     (20% of persons), one switch in ten, with the list of earlier spells
--   flows_0824.csv    2008-2024 switch counts between industries on the same 20% of persons
--   pnew.csv, ret.csv, book.csv   the shard tables added up (all persons)
-- Placeholder filled by the caller: __OUT__
COPY (
  SELECT *
  FROM read_parquet(['__OUT__/switch_part_0.parquet', '__OUT__/switch_part_1.parquet'])
  WHERE yr BETWEEN 2008 AND 2024
    AND hash(PERSON_ID || strftime(nxt_sd, '%Y%m%d') || j) % 10 = 0
) TO '__OUT__/switch20.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

COPY (
  SELECT i, j, count(*) AS F
  FROM read_parquet(['__OUT__/switch_part_0.parquet', '__OUT__/switch_part_1.parquet'])
  WHERE yr BETWEEN 2008 AND 2024
  GROUP BY 1, 2
) TO '__OUT__/flows_0824.csv' (FORMAT CSV, HEADER);

COPY (
  SELECT win, S, sum(n) AS n, sum(n_new) AS n_new, sum(n_new_seen_drop) AS n_new_seen_drop
  FROM read_csv('__OUT__/pnew_part_*.csv')
  GROUP BY 1, 2 ORDER BY 1, 2
) TO '__OUT__/pnew.csv' (FORMAT CSV, HEADER);

COPY (
  SELECT win, tau_y, ek_last, ret_fe, sum(n) AS n
  FROM read_csv('__OUT__/ret_part_*.csv')
  GROUP BY 1, 2, 3, 4 ORDER BY 1, 2, 3, 4
) TO '__OUT__/ret.csv' (FORMAT CSV, HEADER);

COPY (
  SELECT * FROM read_csv('__OUT__/book_part_*.csv') ORDER BY shard
) TO '__OUT__/book.csv' (FORMAT CSV, HEADER);

SELECT (SELECT count(*) FROM read_parquet('__OUT__/switch20.parquet')) AS sampled_switches,
       (SELECT count(DISTINCT PERSON_ID) FROM read_parquet('__OUT__/switch20.parquet')) AS sampled_workers,
       (SELECT sum(n_switch_0824) FROM read_csv('__OUT__/book.csv')) AS switches_0824_all,
       (SELECT sum(n_spell) FROM read_csv('__OUT__/book.csv')) AS spells_all;
