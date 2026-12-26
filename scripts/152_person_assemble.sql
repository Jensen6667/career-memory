-- 152_person_assemble.sql : put the shards of 152_person_summary.sql together.
-- Run from the project root after 152_person_summary.sh (see 152_person_summary.slurm).
--   person_summary_full.parquet  every worker with at least two counted switches
--   person_summary.csv           2,000,000 of them drawn at random (order of md5(person_id || ':152'))
--   pnew.csv, book.csv           the checks, summed over shards

COPY (
  SELECT * FROM read_parquet('outputs/152_person_summary/person_part_*.parquet')
) TO 'outputs/152_person_summary/person_summary_full.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

COPY (
  SELECT * FROM read_parquet('outputs/152_person_summary/person_summary_full.parquet')
  ORDER BY md5(person_id || ':152') LIMIT 2000000
) TO 'outputs/152_person_summary/person_summary.csv' (FORMAT CSV, HEADER);

COPY (
  SELECT S, sum(n)::BIGINT AS n, sum(n_new)::BIGINT AS n_new
  FROM read_csv_auto('outputs/152_person_summary/pnew_part_*.csv') GROUP BY 1 ORDER BY 1
) TO 'outputs/152_person_summary/pnew.csv' (FORMAT CSV, HEADER);

COPY (
  SELECT sum(n_rec)::BIGINT AS n_rec, sum(n_person)::BIGINT AS n_person,
         sum(n_switch_all_years)::BIGINT AS n_switch_all_years, sum(n_switch_0824)::BIGINT AS n_switch_0824,
         sum(n_person_1plus)::BIGINT AS n_person_1plus, sum(n_person_2plus)::BIGINT AS n_person_2plus,
         sum(n_switch_0824_2plus)::BIGINT AS n_switch_0824_2plus,
         sum(rec_end_recorded)::BIGINT AS rec_end_recorded, sum(rec_end_current)::BIGINT AS rec_end_current,
         sum(rec_end_last_unknown)::BIGINT AS rec_end_last_unknown, sum(rec_end_next_start)::BIGINT AS rec_end_next_start
  FROM read_csv_auto('outputs/152_person_summary/book_part_*.csv')
) TO 'outputs/152_person_summary/book.csv' (FORMAT CSV, HEADER);

SELECT * FROM read_csv_auto('outputs/152_person_summary/book.csv');
SELECT count(*) AS persons, sum(n_switches) AS switches, avg(n_switches) AS mean_switches,
       avg(S_final) AS mean_S, sum(n_return) / sum(n_switches) AS return_share,
       sum(n_return_most_recent) / sum(n_return) AS most_recent_of_returns,
       sum(n_return_former_employer) / sum(n_return) AS former_employer_of_returns,
       avg(years_total) AS mean_years, avg(years_top1 / nullif(years_total, 0)) AS top1_share,
       avg(years_top2 / nullif(years_total, 0)) AS top2_share, avg(last_job_end_unknown) AS last_end_unknown
FROM read_parquet('outputs/152_person_summary/person_summary_full.parquet');
SELECT stem, count(*) AS n FROM read_parquet('outputs/152_person_summary/person_summary_full.parquet') GROUP BY 1 ORDER BY 2 DESC;
