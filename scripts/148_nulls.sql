-- 148: inputs for the two null tests, one shard of workers.
-- Run from the project root; __SP__ = directory of 145's spell tables, __OUT__ = output
-- directory, __SHARD__ = shard number (see 148_nulls.sh).
--
-- A "stay" is a run of consecutive spells in the same industry (two spells in one industry
-- with a gap between them count as one stay), so consecutive stays always differ.
-- (b) every three consecutive stays A, B, next with next starting in 2008-2024:
--     did the worker go back to A, by years spent in B. Two placebos, both industries the
--     worker had not held before next:
--       pop : the one whose flow out of B is closest to the flow from B to A (as attractive
--             as A for someone leaving B, but never held)
--       nb  : the one closest to A in skill distance (symmetric distance; with the asymmetric
--             one "executive office" is the nearest neighbour of most industries)
-- (a) the order of industries of every worker with four or more stays, for the shuffle
--     (done in 148_nulls.py).
--
-- Switches at which a return to one of the worker's earlier industries could not have
-- been recorded (__OUT__/blk_part_N.parquet, written by 148_nulls_blocked.sql) are left out of (b), and
-- flagged in the sequences of (a) so that 148_nulls.py leaves them out of the observed and of the shuffled
-- order alike; a placebo industry must be one that could be entered. 148_nulls.sh writes an empty
-- blk_part file unless JOB_RECORDS is set, and nothing is then left out.

CREATE OR REPLACE TEMP TABLE blk AS
SELECT pid, r, blk FROM read_parquet('__OUT__/blk_part___SHARD__.parquet');

CREATE OR REPLACE TEMP TABLE run AS
WITH a AS (
  SELECT PERSON_ID AS pid, k, ind, sd, ed,
         CASE WHEN lag(ind) OVER (PARTITION BY PERSON_ID ORDER BY k) = ind THEN 0 ELSE 1 END AS brk
  FROM read_parquet('__SP__/spells_part___SHARD__.parquet')
),
b AS (
  SELECT *, sum(brk) OVER (PARTITION BY pid ORDER BY k
                           ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS r
  FROM a
)
SELECT pid, r, any_value(ind) AS ind, min(sd) AS sd, max(ed) AS ed, count(*) AS n_sp,
       count(*) OVER (PARTITION BY pid) AS m          -- stays of this worker
FROM b GROUP BY pid, r;

-- skill neighbours of every industry, nearest first (25 are enough: nobody holds that many)
CREATE OR REPLACE TEMP TABLE nb AS
SELECT i, list(j ORDER BY d_sym_new, j)[1:25] AS lst
FROM read_csv('outputs/106_dist_fix/dist_fixed.csv') WHERE i != j GROUP BY i;

-- for every pair (B, A): the other destinations of B, closest in flow to A first
CREATE OR REPLACE TEMP TABLE pm AS
WITH f AS (SELECT i, j, ln(F) AS lf FROM read_csv('outputs/145_spells/flows_0824.csv') WHERE F > 0 AND i != j)
SELECT a.i AS B, a.j AS A, list(c.j ORDER BY abs(c.lf - a.lf), c.j)[1:25] AS lst
FROM f a JOIN f c ON c.i = a.i AND c.j != a.j
GROUP BY a.i, a.j;

CREATE OR REPLACE TEMP TABLE tri_all AS
WITH t AS (
  SELECT pid, r, ind AS nxt, sd AS nxt_sd,
         lag(ind, 1) OVER w AS B, lag(sd, 1) OVER w AS b_sd, lag(ed, 1) OVER w AS b_ed,
         lag(ind, 2) OVER w AS A,
         array_agg(ind) OVER (PARTITION BY pid ORDER BY r
                              ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS held
  FROM run WHERE m >= 3 WINDOW w AS (PARTITION BY pid ORDER BY r)
),
u AS (
  SELECT t.*, greatest(datediff('month', b_sd, least(b_ed, nxt_sd)), 0) / 12.0 AS yrs_b,
         k.blk IS NOT NULL AND list_has_any(t.held, k.blk) AS x,
         list_filter(pm.lst, lambda x: NOT list_contains(t.held, x)
                                       AND NOT list_contains(coalesce(k.blk, []::VARCHAR[]), x))[1] AS p_pop,
         list_filter(nb.lst, lambda x: x != t.B AND NOT list_contains(t.held, x)
                                       AND NOT list_contains(coalesce(k.blk, []::VARCHAR[]), x))[1] AS p_nb
  FROM t LEFT JOIN nb ON nb.i = t.A
         LEFT JOIN pm ON pm.B = t.B AND pm.A = t.A
         LEFT JOIN blk k ON k.pid = t.pid AND k.r = t.r
  WHERE t.A IS NOT NULL AND year(t.nxt_sd) BETWEEN 2008 AND 2024
)
SELECT pid, r, A, B, nxt, yrs_b, x,
       CASE WHEN yrs_b < 1 THEN 0 WHEN yrs_b < 2 THEN 1 WHEN yrs_b < 3 THEN 2 WHEN yrs_b < 4 THEN 3
            WHEN yrs_b < 5 THEN 4 WHEN yrs_b < 7 THEN 5 WHEN yrs_b < 10 THEN 6 WHEN yrs_b < 15 THEN 7
            ELSE 8 END AS bin,
       (nxt = A)::INT AS y_ret,
       coalesce(nxt = p_pop, FALSE)::INT AS y_pop, coalesce(nxt = p_nb, FALSE)::INT AS y_nb,
       (p_pop IS NULL)::INT AS no_pop, (p_nb IS NULL)::INT AS no_nb,
       (NOT list_contains(held, nxt))::INT AS y_new,
       len(list_distinct(held)) AS n_held
FROM u;

-- x: one of the earlier industries (the origin B is never in blk) could not have been entered at this switch
CREATE OR REPLACE TEMP TABLE tri AS SELECT * EXCLUDE (x) FROM tri_all WHERE NOT x;

-- (b) counts by A, B and years in B
COPY (
  SELECT A, B, bin, count(*) AS n, sum(y_ret) AS n_ret, sum(y_pop) AS n_pop, sum(y_nb) AS n_nb,
         sum(y_new) AS n_new, sum(yrs_b) AS sum_yrs_b, sum(no_pop) AS n_no_pop, sum(no_nb) AS n_no_nb
  FROM tri GROUP BY A, B, bin
) TO '__OUT__/ab_part___SHARD__.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

-- (b) within workers: workers with two or more such triples. Each triple is coded
-- bin * 8 + back to A * 4 + to the flow-matched placebo * 2 + to the skill neighbour;
-- workers with the same set of codes are counted together.
COPY (
  WITH w AS (
    SELECT pid, list_sort(list(bin * 8 + y_ret * 4 + y_pop * 2 + y_nb)) AS pat
    FROM tri GROUP BY pid HAVING count(*) >= 2
  )
  SELECT pat, count(*) AS n_workers FROM w GROUP BY pat
) TO '__OUT__/pat_part___SHARD__.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

-- (a) observed side, for a cross-check of the python: returns by number of industries held
-- before (the origin B included), how many went to the one left most recently (= A), and
-- what choosing among the earlier industries at random would give
COPY (
  SELECT n_held, count(*) AS n, sum(1 - y_new) AS n_return, sum(y_ret) AS n_to_A,
         sum((1 - y_new) * 1.0 / (n_held - 1)) AS n_to_A_random
  FROM tri GROUP BY n_held ORDER BY n_held
) TO '__OUT__/rec_part___SHARD__.csv' (HEADER, DELIMITER ',');

-- (a) the order of industries, the start year of every stay and how long it lasted
-- (same bins as years in B above; the last stay is never a "B", its bin is not used)
COPY (
  WITH s AS (
    SELECT pid, r, ind, year(sd) AS y,
           greatest(datediff('month', sd, least(ed, coalesce(lead(sd) OVER (PARTITION BY pid ORDER BY r), ed))), 0) / 12.0 AS d,
           array_agg(ind) OVER (PARTITION BY pid ORDER BY r
                                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS held
    FROM run WHERE m >= 4
  )
  SELECT list(s.ind ORDER BY s.r) AS inds, list(s.y ORDER BY s.r) AS yrs,
         list(CASE WHEN d < 1 THEN 0 WHEN d < 2 THEN 1 WHEN d < 3 THEN 2 WHEN d < 4 THEN 3
                   WHEN d < 5 THEN 4 WHEN d < 7 THEN 5 WHEN d < 10 THEN 6 WHEN d < 15 THEN 7
                   ELSE 8 END ORDER BY s.r) AS dbin,
         -- 1 = the switch into this stay is left out (see the note at the top)
         list(coalesce(list_has_any(s.held, k.blk), FALSE)::TINYINT ORDER BY s.r) AS xb
  FROM s LEFT JOIN blk k ON k.pid = s.pid AND k.r = s.r GROUP BY s.pid
) TO '__OUT__/seq_part___SHARD__.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

COPY (
  SELECT __SHARD__ AS shard,
         (SELECT count(DISTINCT pid) FROM run) AS n_person,
         (SELECT count(*) FROM run) AS n_stay,
         (SELECT sum(n_sp) FROM run) AS n_spell,
         (SELECT count(DISTINCT pid) FROM run WHERE m >= 4) AS n_person_4stays,
         (SELECT count(*) FROM tri) AS n_triple,
         (SELECT count(*) FROM tri_all WHERE x) AS n_triple_left_out,
         (SELECT count(DISTINCT pid) FROM tri) AS n_person_triple,
         (SELECT count(*) FROM (SELECT pid FROM tri GROUP BY pid HAVING count(*) >= 2)) AS n_person_2triples,
         (SELECT sum(y_ret) FROM tri) AS n_back_to_A,
         (SELECT sum(y_pop) FROM tri) AS n_to_pop,
         (SELECT sum(y_nb) FROM tri) AS n_to_nb,
         (SELECT sum(no_pop) FROM tri) AS n_no_pop,
         (SELECT sum(no_nb) FROM tri) AS n_no_nb
) TO '__OUT__/book_part___SHARD__.csv' (HEADER, DELIMITER ',');
