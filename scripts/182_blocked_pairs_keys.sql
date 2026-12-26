-- 182_blocked_pairs_keys.sql : input for 182_blocked_pairs.sql, written on the local machine
-- One row per (worker, start of the new job, origin industry) over every switch sample the paper uses:
--   outputs_clean/107_canonical{,_b1,_b2,_b3}/moves20.parquet   returns (108, 126, 128, 142, 173) and the three further samples
--   outputs/145_spells/switch20.parquet                         memory kernel (147 and everything built on it)
--   outputs_clean/95_e4_dated/moves_dated.parquet               5% dated extract (169, same-role returns)
-- usage (from the project root): mkdir -p outputs/182_blocked_pairs && duckdb < scripts/182_blocked_pairs_keys.sql
COPY (
  SELECT DISTINCT PERSON_ID, nxt_sd, i FROM (
    SELECT PERSON_ID, nxt_sd, i FROM read_parquet('outputs_clean/107_canonical/moves20.parquet')
    UNION ALL SELECT PERSON_ID, nxt_sd, i FROM read_parquet('outputs_clean/107_canonical_b1/moves20.parquet')
    UNION ALL SELECT PERSON_ID, nxt_sd, i FROM read_parquet('outputs_clean/107_canonical_b2/moves20.parquet')
    UNION ALL SELECT PERSON_ID, nxt_sd, i FROM read_parquet('outputs_clean/107_canonical_b3/moves20.parquet')
    UNION ALL SELECT PERSON_ID, nxt_sd, i FROM read_parquet('outputs/145_spells/switch20.parquet')
    UNION ALL SELECT PERSON_ID, nxt_sd, i FROM read_parquet('outputs_clean/95_e4_dated/moves_dated.parquet')
              WHERE j != i AND nxt_sd IS NOT NULL
  )
  ORDER BY PERSON_ID, nxt_sd
) TO 'outputs/182_blocked_pairs/keys.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
SELECT count(*) AS switch_keys, count(DISTINCT PERSON_ID) AS workers
FROM read_parquet('outputs/182_blocked_pairs/keys.parquet');
