-- 125: P_new(S) with S = distinct industries in the full recorded history (prior spells
-- + origin industry), the same S the simulator (120) and frozen eval (100) use.
-- In the 95F pnew tables S restarts at the first 2008-2024 transition.
-- Universe: industry switches of the dated build (start date + industry + employer id),
-- split by destination-start year inside / outside the 2008-2024 evaluation window.
-- Placeholders __SRC__ / __OUT__ are filled by 125_pnew_fullhist.sh (same SQL runs on
-- the local 5% / 2% files and on the HPC 95F full-population parts).
COPY (
  WITH m AS (
    SELECT list_distinct(list_transform(prior, x -> x.ind)) AS pi, i, j,
           year(nxt_sd) AS yr
    FROM read_parquet('__SRC__')
    WHERE i IS NOT NULL AND j IS NOT NULL AND i != j AND nxt_sd IS NOT NULL
  ),
  f AS (
    SELECT len(list_distinct(list_append(coalesce(pi, []::VARCHAR[]), i))) AS S,
           CASE WHEN coalesce(list_contains(pi, j), FALSE) THEN 0 ELSE 1 END AS is_new,
           CASE WHEN yr BETWEEN 2008 AND 2024 THEN 'win2008_2024' ELSE 'outside' END AS win
    FROM m
  )
  SELECT win, S, count(*) AS n, sum(is_new) AS n_new
  FROM f
  WHERE S BETWEEN 1 AND 30
  GROUP BY 1, 2
  ORDER BY 1, 2
) TO '__OUT__' (FORMAT CSV, HEADER);
