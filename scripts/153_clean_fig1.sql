-- 153_clean_fig1.sql : the tables behind Fig. 1, recomputed on the non-overlapping spells of 145.
-- Same logic and output columns as the scripts they replace:
--   industry switch matrix, pooled and by year   (131)
--   exploration counts by group and S            (135; fitted locally by 135_heterogeneity_fit.py)
--   distinct industries after n switches         (133, part d; here on all workers, not the 5% extract)
-- Universe: every industry switch between consecutive spells (outputs/145_spells/switch_part_*).
-- Run on the cluster from the project root: sbatch scripts/153_clean.slurm

CREATE OR REPLACE TEMP TABLE mv AS
SELECT PERSON_ID, k, i, j, cur_co, cur_role, nxt_sd, yr,
       len(list_distinct(list_append(coalesce(list_transform(prior, lambda x: x.ind), []::VARCHAR[]), i))) AS S,
       len(list_distinct(list_concat(coalesce(list_transform(prior, lambda x: x.ind), []::VARCHAR[]), [i, j]))) AS S_after,
       CASE WHEN coalesce(list_contains(list_transform(prior, lambda x: x.ind), j), FALSE) THEN 0 ELSE 1 END AS is_new,
       least(coalesce(list_min(list_transform(prior, lambda x: x.sd)), sd), sd) AS sd1
FROM read_parquet('outputs/145_spells/switch_part_*.parquet');

-- ---------------------------------------------------------------- matrix (131)
COPY (
  WITH f AS (SELECT i, j, count(*) AS F FROM mv WHERE yr BETWEEN 2008 AND 2024 GROUP BY 1, 2)
  SELECT i AS origin_industry, j AS destination_industry, F AS n_switches,
         F / sum(F) OVER (PARTITION BY i) AS p_destination_given_origin
  FROM f ORDER BY 1, 2
) TO 'outputs/153_clean_fig1/industry_switch_matrix_2008_2024.csv' (FORMAT CSV, HEADER);

COPY (
  SELECT yr AS destination_year, i AS origin_industry, j AS destination_industry, count(*) AS n_switches
  FROM mv WHERE yr BETWEEN 2008 AND 2024 GROUP BY 1, 2, 3 ORDER BY 1, 2, 3
) TO 'outputs/153_clean_fig1/industry_switch_matrix_by_year.csv' (FORMAT CSV, HEADER);

-- ---------------------------------------------------------------- S after n switches (133 d)
COPY (
  WITH sw AS (SELECT PERSON_ID, S_after, row_number() OVER (PARTITION BY PERSON_ID ORDER BY k) AS n FROM mv),
       mx AS (SELECT PERSON_ID, max(n) AS nmax FROM sw GROUP BY 1)
  SELECT '>=8 switches' AS population, n, count(*) AS persons, avg(S_after) AS mean_S
  FROM sw JOIN mx USING (PERSON_ID) WHERE nmax >= 8 AND n <= 8 GROUP BY 2
  UNION ALL
  SELECT '>=12 switches', n, count(*), avg(S_after)
  FROM sw JOIN mx USING (PERSON_ID) WHERE nmax >= 12 AND n <= 12 GROUP BY 2
  ORDER BY 1, 2
) TO 'outputs/153_clean_fig1/S_of_n_counts.csv' (FORMAT CSV, HEADER);

-- ---------------------------------------------------------------- groups (135)
CREATE OR REPLACE TEMP TABLE comp_naics AS
SELECT COMPANY_ID, substr(NAICS_CODE, 1, 2) AS naics2 FROM (
  SELECT COMPANY_ID, NAICS_CODE,
         row_number() OVER (PARTITION BY COMPANY_ID ORDER BY length(NAICS_CODE) DESC, NAICS_CODE) rn
  FROM read_parquet('data/raw/company/naics/*.parquet')
  WHERE NAICS_CODE IS NOT NULL) WHERE rn = 1;

CREATE OR REPLACE TEMP TABLE comp_attr AS
SELECT COMPANY_ID, mode(COMPANY_SIZE) AS size_band, mode(COMPANY_LOCATION_REGION) AS region
FROM read_parquet('data/interim/01_experience_us/experience_us.parquet')
WHERE COMPANY_ID IS NOT NULL GROUP BY 1;

CREATE OR REPLACE TEMP TABLE person_major AS
SELECT PERSON_ID, major FROM (
  SELECT e.PERSON_ID, lower(trim(m.MAJOR)) AS major,
         row_number() OVER (PARTITION BY e.PERSON_ID
                            ORDER BY coalesce(e.END_DATE, e.START_DATE, '') DESC, lower(trim(m.MAJOR))) rn
  FROM read_parquet('data/interim/04_major_us/major_us.parquet') m
  JOIN read_parquet('data/interim/03_education_us/education_us.parquet') e
    ON CAST(m.EDUCATION_ID AS VARCHAR) = CAST(e.ID AS VARCHAR)
  WHERE m.MAJOR IS NOT NULL) WHERE rn = 1;

CREATE OR REPLACE TEMP TABLE cip AS
SELECT major, cip_family, stem FROM read_csv_auto('docs/major_to_cip.csv');

CREATE OR REPLACE TEMP TABLE lab AS
WITH m AS (
  SELECT *, year(sd1) AS first_year, date_diff('day', sd1, nxt_sd) / 365.25 AS career_age
  FROM mv WHERE yr BETWEEN 2008 AND 2024
)
SELECT m.S, m.is_new, m.PERSON_ID,
  CASE WHEN m.career_age < 2 THEN '0-2' WHEN m.career_age < 5 THEN '2-5' WHEN m.career_age < 10 THEN '5-10'
       WHEN m.career_age < 15 THEN '10-15' WHEN m.career_age < 20 THEN '15-20' ELSE '20+' END AS career_age,
  CASE WHEN first_year < 1995 THEN '<1995' WHEN first_year < 2005 THEN '1995-2004'
       WHEN first_year < 2015 THEN '2005-2014' ELSE '2015+' END AS cohort,
  CASE WHEN yr <= 2011 THEN '2008-2011' WHEN yr <= 2015 THEN '2012-2015' WHEN yr <= 2019 THEN '2016-2019'
       WHEN yr <= 2021 THEN '2020-2021' ELSE '2022-2024' END AS period,
  CASE WHEN n.naics2 IS NULL THEN 'unknown'
       WHEN n.naics2 IN ('31','32','33') THEN '31-33' WHEN n.naics2 IN ('44','45') THEN '44-45'
       WHEN n.naics2 IN ('48','49') THEN '48-49' ELSE n.naics2 END AS origin_naics,
  coalesce(m.cur_role, 'unknown') AS origin_role,
  coalesce(a.size_band, 'unknown') AS employer_size,
  CASE WHEN a.region IN ('connecticut','maine','massachusetts','new hampshire','rhode island','vermont','new jersey','new york','pennsylvania') THEN 'Northeast'
       WHEN a.region IN ('illinois','indiana','michigan','ohio','wisconsin','iowa','kansas','minnesota','missouri','nebraska','north dakota','south dakota') THEN 'Midwest'
       WHEN a.region IN ('delaware','florida','georgia','maryland','north carolina','south carolina','virginia','district of columbia','west virginia','alabama','kentucky','mississippi','tennessee','arkansas','louisiana','oklahoma','texas') THEN 'South'
       WHEN a.region IN ('arizona','colorado','idaho','montana','nevada','new mexico','utah','wyoming','alaska','california','hawaii','oregon','washington') THEN 'West'
       WHEN a.region IS NULL THEN 'unknown' ELSE 'other' END AS region,
  coalesce(c.cip_family, CASE WHEN pm.major IS NULL THEN 'no major' ELSE 'other' END) AS cip_family,
  CASE WHEN pm.major IS NULL THEN 'no major' WHEN c.stem = 1 THEN 'STEM' WHEN c.stem = 0 THEN 'non-STEM' ELSE 'other' END AS stem
FROM m
LEFT JOIN comp_naics n ON m.cur_co = n.COMPANY_ID
LEFT JOIN comp_attr a ON m.cur_co = a.COMPANY_ID
LEFT JOIN person_major pm ON m.PERSON_ID = pm.PERSON_ID
LEFT JOIN cip c ON pm.major = c.major;

COPY (
  SELECT 'career_age' AS group_var, career_age AS grp, S, count(*) AS n, sum(is_new) AS n_new FROM lab WHERE S <= 15 GROUP BY 2, 3
  UNION ALL SELECT 'cohort', cohort, S, count(*), sum(is_new) FROM lab WHERE S <= 15 GROUP BY 2, 3
  UNION ALL SELECT 'period', period, S, count(*), sum(is_new) FROM lab WHERE S <= 15 GROUP BY 2, 3
  UNION ALL SELECT 'origin_naics', origin_naics, S, count(*), sum(is_new) FROM lab WHERE S <= 15 GROUP BY 2, 3
  UNION ALL SELECT 'origin_role', origin_role, S, count(*), sum(is_new) FROM lab WHERE S <= 15 GROUP BY 2, 3
  UNION ALL SELECT 'employer_size', employer_size, S, count(*), sum(is_new) FROM lab WHERE S <= 15 GROUP BY 2, 3
  UNION ALL SELECT 'region', region, S, count(*), sum(is_new) FROM lab WHERE S <= 15 GROUP BY 2, 3
  UNION ALL SELECT 'cip_family', cip_family, S, count(*), sum(is_new) FROM lab WHERE S <= 15 GROUP BY 2, 3
  UNION ALL SELECT 'stem', stem, S, count(*), sum(is_new) FROM lab WHERE S <= 15 GROUP BY 2, 3
  ORDER BY 1, 2, 3
) TO 'outputs/153_clean_fig1/pnew_by_group.csv' (FORMAT CSV, HEADER);

COPY (
  WITH elig AS (SELECT PERSON_ID FROM lab GROUP BY 1 HAVING count(*) >= 8)
  SELECT 'persons_8plus_switches' AS group_var, 'all' AS grp, S, count(*) AS n, sum(is_new) AS n_new
  FROM lab WHERE PERSON_ID IN (SELECT PERSON_ID FROM elig) AND S <= 15 GROUP BY 3 ORDER BY 3
) TO 'outputs/153_clean_fig1/pnew_fixed_population.csv' (FORMAT CSV, HEADER);

COPY (
  SELECT 'switches_all_years' AS what, count(*) AS n FROM mv
  UNION ALL SELECT 'switches_0824', count(*) FROM lab
  UNION ALL SELECT 'new_0824', sum(is_new) FROM lab
  UNION ALL SELECT 'with_naics', count(*) FROM lab WHERE origin_naics != 'unknown'
  UNION ALL SELECT 'with_major', count(*) FROM lab WHERE cip_family NOT IN ('no major')
  UNION ALL SELECT 'with_region', count(*) FROM lab WHERE region NOT IN ('unknown', 'other')
) TO 'outputs/153_clean_fig1/book.csv' (FORMAT CSV, HEADER);
SELECT * FROM read_csv_auto('outputs/153_clean_fig1/book.csv');
