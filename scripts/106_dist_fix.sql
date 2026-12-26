-- 106_dist_fix.sql
--   Skill distances with a non-negative IDF. idf = ln(147/(1+df)) is negative for
--   ubiquitous skills (df >= 146), which puts generic-profile industries (retail,
--   government administration, wholesale, ...) at d_asym <= 0; downstream ln(d)
--   filters then drop them.
--   Fixed formula: idf_new = ln(148/(1+df)) >= 0 by construction, so
--   d_asym = sum idf*max(0, p_j - p_i) >= 0 always.
--   Both variants are computed in one pass, for comparison.
--
-- Output: outputs/106_dist_fix/dist_fixed.csv      (i, j, d_asym_old/new, d_sym_old/new)
--         outputs/106_dist_fix/idf_diagnostics.csv (df, n_skills, weight share, idf old/new)

SET threads TO 16;

CREATE TEMP TABLE skill_pool AS
SELECT industry, skill, SUM(n_persons) cnt
FROM read_parquet('data/interim/40_industry_year_skill/iys.parquet') GROUP BY 1,2;

CREATE TEMP TABLE idf AS
SELECT skill,
       COUNT(DISTINCT industry) AS df,
       SUM(cnt) AS w,
       ln(147.0/(1+COUNT(DISTINCT industry))) AS idf_old,
       ln(148.0/(1+COUNT(DISTINCT industry))) AS idf_new
FROM skill_pool GROUP BY skill HAVING SUM(cnt) >= 100;

.mode csv
.once outputs/106_dist_fix/idf_diagnostics.csv
SELECT df, COUNT(*) AS n_skills, SUM(w) AS total_weight,
       MIN(idf_old) AS idf_old_min, MAX(idf_old) AS idf_old_max,
       MIN(idf_new) AS idf_new
FROM idf GROUP BY df ORDER BY df;

CREATE TEMP TABLE prof AS
SELECT sp.industry, sp.skill, i.idf_old, i.idf_new,
       sp.cnt::DOUBLE/SUM(sp.cnt) OVER (PARTITION BY sp.industry) p
FROM skill_pool sp JOIN idf i ON sp.skill=i.skill;

CREATE TEMP TABLE spec AS
SELECT industry, SUM(p*idf_old) spec_old, SUM(p*idf_new) spec_new FROM prof GROUP BY industry;

CREATE TEMP TABLE overlap AS
SELECT a.industry i, b.industry j,
       SUM(a.idf_old*LEAST(a.p,b.p)) ov_old,
       SUM(a.idf_new*LEAST(a.p,b.p)) ov_new
FROM prof a JOIN prof b ON a.skill=b.skill GROUP BY a.industry, b.industry;

.once outputs/106_dist_fix/dist_fixed.csv
SELECT o.i, o.j,
       sj.spec_old-o.ov_old AS d_asym_old, si.spec_old+sj.spec_old-2*o.ov_old AS d_sym_old,
       sj.spec_new-o.ov_new AS d_asym_new, si.spec_new+sj.spec_new-2*o.ov_new AS d_sym_new
FROM overlap o JOIN spec si ON o.i=si.industry JOIN spec sj ON o.j=sj.industry
WHERE o.i <> o.j;

SELECT COUNT(*) AS pairs,
       SUM((d_asym_old <= 0)::INT) AS nonpos_old,
       SUM((d_asym_new <= 0)::INT) AS nonpos_new,
       SUM((d_asym_new < 0)::INT)  AS neg_new
FROM (SELECT sj.spec_old-o.ov_old d_asym_old, sj.spec_new-o.ov_new d_asym_new
      FROM overlap o JOIN spec si ON o.i=si.industry JOIN spec sj ON o.j=sj.industry
      WHERE o.i <> o.j);
