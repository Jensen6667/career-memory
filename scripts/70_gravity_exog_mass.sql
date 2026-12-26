-- 70_gravity_exog_mass.sql
--   Build a regression-ready industry-level gravity table to test whether the
--   gravity law holds with an exogenous mass (BLS employment) instead of the
--   endogenous PageRank/own-flow mass.
--
--   Flows pooled over 2015-2024 (high-coverage window). Industry = PDL V1 (147).
--   mass_exog_i  = BLS national employment of the industry's modal NAICS (2015-24 mean)
--   mass_pdl_i   = PDL distinct workers entering industry i over the window (endogenous baseline)
--   d_asym(i->j), d_sym(i,j) = fixed pooled skill distances (overlap decomposition)
--
-- Output: outputs/70_gravity_exog/gravity_table.csv  (i, j, flow, mass_exog_i/j, mass_pdl_i/j, d_asym, d_sym)

SET threads TO 16;

-- 1) one NAICS per company (most specific)
CREATE TEMP TABLE comp1 AS
SELECT COMPANY_ID, NAICS_CODE FROM (
  SELECT COMPANY_ID, NAICS_CODE,
         ROW_NUMBER() OVER (PARTITION BY COMPANY_ID ORDER BY length(NAICS_CODE) DESC, NAICS_CODE) rn
  FROM read_parquet('data/raw/company/naics/*.parquet') WHERE NAICS_CODE IS NOT NULL
) WHERE rn = 1;

-- 2) modal NAICS per V1 industry (by PDL worker-job count, 2015-2024 job-starts)
CREATE TEMP TABLE ind_naics AS
SELECT industry, NAICS_CODE FROM (
  SELECT e.COMPANY_INDUSTRY AS industry, c.NAICS_CODE, COUNT(*) cnt,
         ROW_NUMBER() OVER (PARTITION BY e.COMPANY_INDUSTRY ORDER BY COUNT(*) DESC) rn
  FROM read_parquet('data/interim/01_experience_us/experience_us.parquet') e
  JOIN comp1 c ON e.COMPANY_ID = c.COMPANY_ID
  WHERE e.COMPANY_INDUSTRY IS NOT NULL AND e.START_DATE IS NOT NULL AND length(e.START_DATE)>=4
    AND CAST(substr(e.START_DATE,1,4) AS INT) BETWEEN 2015 AND 2024
  GROUP BY 1,2
) WHERE rn = 1;

-- 3) exogenous mass = BLS employment of modal NAICS (2015-2024 mean)
CREATE TEMP TABLE mass_exog AS
SELECT n.industry, AVG(b.employment) AS mass_exog
FROM ind_naics n
JOIN read_parquet('data/external/bls/bls_qcew_national_2005_2024.parquet') b
  ON n.NAICS_CODE = b.naics_code AND b.year BETWEEN 2015 AND 2024
GROUP BY n.industry;

-- 4) PDL-count mass = distinct workers with a job-start in industry i, 2015-2024
CREATE TEMP TABLE mass_pdl AS
SELECT COMPANY_INDUSTRY AS industry, approx_count_distinct(PERSON_ID) AS mass_pdl
FROM read_parquet('data/interim/01_experience_us/experience_us.parquet')
WHERE COMPANY_INDUSTRY IS NOT NULL AND START_DATE IS NOT NULL AND length(START_DATE)>=4
  AND CAST(substr(START_DATE,1,4) AS INT) BETWEEN 2015 AND 2024
GROUP BY 1;

-- 5) flows F_ij, off-diagonal, pooled 2015-2024
CREATE TEMP TABLE flows AS
SELECT from_industry AS i, to_industry AS j, COUNT(*) AS flow
FROM read_parquet('data/interim/50_transitions/transitions.parquet')
WHERE to_year BETWEEN 2015 AND 2024 AND from_industry <> to_industry
  AND from_industry IS NOT NULL AND to_industry IS NOT NULL
GROUP BY 1,2;

-- 6) fixed skill distances (pooled profiles, overlap decomposition)
CREATE TEMP TABLE skill_pool AS
SELECT industry, skill, SUM(n_persons) cnt
FROM read_parquet('data/interim/40_industry_year_skill/iys.parquet') GROUP BY 1,2;
CREATE TEMP TABLE idf AS
SELECT skill, ln(147.0/(1+COUNT(DISTINCT industry))) idf
FROM skill_pool GROUP BY skill HAVING SUM(cnt) >= 100;
CREATE TEMP TABLE prof AS
SELECT sp.industry, sp.skill, i.idf,
       sp.cnt::DOUBLE/SUM(sp.cnt) OVER (PARTITION BY sp.industry) p
FROM skill_pool sp JOIN idf i ON sp.skill=i.skill;
CREATE TEMP TABLE spec AS SELECT industry, SUM(p*idf) spec FROM prof GROUP BY industry;
CREATE TEMP TABLE overlap AS
SELECT a.industry i, b.industry j, SUM(a.idf*LEAST(a.p,b.p)) ov
FROM prof a JOIN prof b ON a.skill=b.skill GROUP BY a.industry, b.industry;
CREATE TEMP TABLE dist AS
SELECT o.i, o.j, sj.spec-o.ov AS d_asym, si.spec+sj.spec-2*o.ov AS d_sym
FROM overlap o JOIN spec si ON o.i=si.industry JOIN spec sj ON o.j=sj.industry;

-- 7) assemble regression table
.mode csv
.once outputs/70_gravity_exog/gravity_table.csv
SELECT f.i, f.j, f.flow,
       me_i.mass_exog AS mass_exog_i, me_j.mass_exog AS mass_exog_j,
       mp_i.mass_pdl  AS mass_pdl_i,  mp_j.mass_pdl  AS mass_pdl_j,
       d.d_asym, d.d_sym
FROM flows f
JOIN mass_exog me_i ON f.i = me_i.industry
JOIN mass_exog me_j ON f.j = me_j.industry
JOIN mass_pdl  mp_i ON f.i = mp_i.industry
JOIN mass_pdl  mp_j ON f.j = mp_j.industry
JOIN dist d ON f.i = d.i AND f.j = d.j
WHERE f.flow > 0 AND me_i.mass_exog > 0 AND me_j.mass_exog > 0
      AND d.d_sym > 0;
