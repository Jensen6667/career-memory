-- 154_person_assemble.sql : put the shards of 154_person_summary_clean.sql together (as 152_person_assemble.sql).

COPY (
  SELECT * FROM read_parquet('outputs/154_person_summary_clean/person_part_*.parquet')
) TO 'outputs/154_person_summary_clean/person_summary_full.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

COPY (
  SELECT * FROM read_parquet('outputs/154_person_summary_clean/person_summary_full.parquet')
  ORDER BY md5(person_id || ':152') LIMIT 2000000
) TO 'outputs/154_person_summary_clean/person_summary.csv' (FORMAT CSV, HEADER);

COPY (
  SELECT S, sum(n)::BIGINT AS n, sum(n_new)::BIGINT AS n_new
  FROM read_csv_auto('outputs/154_person_summary_clean/pnew_part_*.csv') GROUP BY 1 ORDER BY 1
) TO 'outputs/154_person_summary_clean/pnew.csv' (FORMAT CSV, HEADER);

COPY (
  SELECT sum(n_spell)::BIGINT AS n_spell, sum(n_person)::BIGINT AS n_person,
         sum(n_switch_all_years)::BIGINT AS n_switch_all_years, sum(n_switch_0824)::BIGINT AS n_switch_0824,
         sum(n_person_1plus)::BIGINT AS n_person_1plus, sum(n_person_2plus)::BIGINT AS n_person_2plus,
         sum(n_switch_0824_2plus)::BIGINT AS n_switch_0824_2plus
  FROM read_csv_auto('outputs/154_person_summary_clean/book_part_*.csv')
) TO 'outputs/154_person_summary_clean/book.csv' (FORMAT CSV, HEADER);

SELECT * FROM read_csv_auto('outputs/154_person_summary_clean/book.csv');
SELECT count(*) AS persons, sum(n_switches) AS switches, avg(n_switches) AS mean_switches,
       avg(S_final) AS mean_S, sum(n_return) / sum(n_switches) AS return_share,
       sum(n_return_most_recent) / sum(n_return) AS most_recent_of_returns,
       sum(n_return_former_employer) / sum(n_return) AS former_employer_of_returns,
       avg(years_total) AS mean_years, avg(years_top1 / nullif(years_total, 0)) AS top1_share,
       avg(years_top2 / nullif(years_total, 0)) AS top2_share, avg(last_job_end_unknown) AS last_end_unknown
FROM read_parquet('outputs/154_person_summary_clean/person_summary_full.parquet');
