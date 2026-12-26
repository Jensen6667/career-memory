-- 175_text_counts.sql
-- Whole-cohort counts quoted in the main text, on the cleaned records (read only).
-- Input : outputs/95G_dated_clean/part_*.parquet (transitions between cleaned jobs, script 156)
-- Output: outputs/175_text_counts/{persons.csv, returns.csv}
-- Run from the project root on a compute node:  duckdb < scripts/175_text_counts.sql
SET threads = 8;
SET memory_limit = '40GB';
SET temp_directory = 'tmp/duck_175';

-- 1. workers and their numbers of transitions and industry switches
CREATE TEMP TABLE p AS
SELECT PERSON_ID,
       count(*) AS n_tr,
       count(*) FILTER (WHERE year(nxt_sd) BETWEEN 2008 AND 2024) AS n_tr_0824,
       count(*) FILTER (WHERE j != i) AS n_sw,
       count(*) FILTER (WHERE j != i AND year(nxt_sd) BETWEEN 2008 AND 2024) AS n_sw_0824
FROM read_parquet('outputs/95G_dated_clean/part_*.parquet')
GROUP BY 1;

COPY (
  SELECT count(*) AS workers_with_transition,
         sum(n_tr) AS transitions,
         count(*) FILTER (WHERE n_tr_0824 >= 1) AS workers_with_transition_0824,
         sum(n_tr_0824) AS transitions_0824,
         sum(n_sw) AS switches,
         count(*) FILTER (WHERE n_sw >= 1) AS workers_with_switch,
         count(*) FILTER (WHERE n_sw >= 2) AS workers_with_2plus_switches,
         median(n_sw) FILTER (WHERE n_sw >= 1) AS median_switches,
         avg(n_sw) FILTER (WHERE n_sw >= 1) AS mean_switches,
         sum(n_sw_0824) AS switches_0824,
         count(*) FILTER (WHERE n_sw_0824 >= 1) AS workers_with_switch_0824,
         count(*) FILTER (WHERE n_sw_0824 >= 2) AS workers_with_2plus_switches_0824,
         median(n_sw_0824) FILTER (WHERE n_sw_0824 >= 1) AS median_switches_0824,
         avg(n_sw_0824) FILTER (WHERE n_sw_0824 >= 1) AS mean_switches_0824
  FROM p
) TO 'outputs/175_text_counts/persons.csv' (FORMAT CSV, HEADER);

-- 2. returns, and returns to an employer the worker had before in the destination industry
COPY (
  WITH s AS (
    SELECT (year(nxt_sd) BETWEEN 2008 AND 2024) AS in_0824,
           len(list_filter(prior, x -> x.ind != i)) > 0 AS could_return,
           len(list_filter(prior, x -> x.ind = j)) > 0 AS is_return,
           len(list_filter(prior, x -> x.ind = j AND x.co = nxt_co)) > 0 AS same_employer
    FROM read_parquet('outputs/95G_dated_clean/part_*.parquet')
    WHERE j != i
  )
  SELECT 'all years' AS years, count(*) AS switches,
         count(*) FILTER (WHERE could_return) AS switches_return_possible,
         count(*) FILTER (WHERE is_return) AS returns,
         count(*) FILTER (WHERE same_employer) AS returns_same_employer
  FROM s
  UNION ALL
  SELECT '2008-2024', count(*),
         count(*) FILTER (WHERE could_return),
         count(*) FILTER (WHERE is_return),
         count(*) FILTER (WHERE same_employer)
  FROM s WHERE in_0824
) TO 'outputs/175_text_counts/returns.csv' (FORMAT CSV, HEADER);
