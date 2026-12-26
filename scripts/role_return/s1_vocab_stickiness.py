import sys; sys.stdout.reconfigure(encoding='utf-8')
import duckdb, pandas as pd

con = duckdb.connect()
MV = "read_parquet('C:/job_shared/outputs/95_e4_dated/moves_dated.parquet')"
TF = "read_parquet('C:/job_shared/slides/data/traj_features.parquet')"

# ---------- role vocabulary ----------
vocab = con.execute(f"""
WITH m AS (SELECT cur_role, nxt_role, i, j FROM {MV})
SELECT role,
       SUM(n_origin) AS n_origin, SUM(n_dest) AS n_dest, SUM(n_dest_switch) AS n_dest_switch
FROM (
  SELECT cur_role AS role, COUNT(*) AS n_origin, 0 AS n_dest, 0 AS n_dest_switch
  FROM m WHERE cur_role IS NOT NULL GROUP BY 1
  UNION ALL
  SELECT nxt_role, 0, COUNT(*), 0 FROM m WHERE nxt_role IS NOT NULL GROUP BY 1
  UNION ALL
  SELECT nxt_role, 0, 0, COUNT(*) FROM m
  WHERE nxt_role IS NOT NULL AND cur_role IS NOT NULL AND nxt_role != cur_role GROUP BY 1
) GROUP BY role ORDER BY n_dest_switch DESC
""").df()
vocab['share_dest_switch'] = vocab['n_dest_switch'] / vocab['n_dest_switch'].sum()
vocab['share_dest_all'] = vocab['n_dest'] / vocab['n_dest'].sum()
print("=== ROLE VOCABULARY (n=%d roles) ===" % len(vocab))
print(vocab.to_string(index=False))
vocab.to_csv('C:/job_shared/outputs/102_role/role_vocab.csv', index=False)

# null shares
nulls = con.execute(f"""
SELECT COUNT(*) AS n_rows,
       SUM(CASE WHEN cur_role IS NULL THEN 1 ELSE 0 END) AS cur_null,
       SUM(CASE WHEN nxt_role IS NULL THEN 1 ELSE 0 END) AS nxt_null,
       SUM(CASE WHEN cur_role IS NULL OR nxt_role IS NULL THEN 1 ELSE 0 END) AS any_null
FROM {MV}""").df()
print("\n=== NULL ROLES in moves_dated ===")
print(nulls.to_string(index=False))

# ---------- (a) stickiness ----------
stick = con.execute(f"""
WITH m AS (SELECT i, j, cur_role, nxt_role FROM {MV}
           WHERE cur_role IS NOT NULL AND nxt_role IS NOT NULL)
SELECT
  COUNT(*) AS n_nonnull,
  SUM(CASE WHEN j != i THEN 1 ELSE 0 END) AS n_ind_switch,
  SUM(CASE WHEN j != i AND nxt_role = cur_role THEN 1 ELSE 0 END) AS n_ind_switch_role_keep,
  SUM(CASE WHEN nxt_role != cur_role THEN 1 ELSE 0 END) AS n_role_switch,
  SUM(CASE WHEN nxt_role != cur_role AND j = i THEN 1 ELSE 0 END) AS n_role_switch_ind_keep,
  SUM(CASE WHEN j != i AND nxt_role != cur_role THEN 1 ELSE 0 END) AS n_both_switch,
  SUM(CASE WHEN j = i AND nxt_role != cur_role THEN 1 ELSE 0 END) AS n_role_only,
  SUM(CASE WHEN j != i AND nxt_role = cur_role THEN 1 ELSE 0 END) AS n_ind_only
FROM m""").df()
print("\n=== STICKINESS (moves_dated, non-null roles) ===")
print(stick.to_string(index=False))
r = stick.iloc[0]
p_keep_role_given_ind = r['n_ind_switch_role_keep'] / r['n_ind_switch']
p_keep_ind_given_role = r['n_role_switch_ind_keep'] / r['n_role_switch']
print(f"\nP(keep role | industry switch) = {p_keep_role_given_ind:.4f}  (n={int(r['n_ind_switch'])})")
print(f"P(keep industry | role switch) = {p_keep_ind_given_role:.4f}  (n={int(r['n_role_switch'])})")

# industry stay share from traj_features (includes same-industry moves)
tfs = con.execute(f"""
SELECT COUNT(*) AS n,
       AVG(CASE WHEN to_industry = from_industry THEN 1.0 ELSE 0.0 END) AS p_stay_ind
FROM {TF} WHERE to_industry IS NOT NULL AND from_industry IS NOT NULL""").df()
print("\n=== traj_features industry stay (all consecutive pairs incl. same-industry) ===")
print(tfs.to_string(index=False))

pd.DataFrame([{
 'p_keep_role_given_ind_switch': p_keep_role_given_ind,
 'n_ind_switch': int(r['n_ind_switch']),
 'p_keep_ind_given_role_switch': p_keep_ind_given_role,
 'n_role_switch': int(r['n_role_switch']),
 'p_stay_industry_all_pairs_tf': tfs.iloc[0]['p_stay_ind'],
 'n_tf_pairs': int(tfs.iloc[0]['n']),
}]).to_csv('C:/job_shared/outputs/102_role/stickiness.csv', index=False)
print("\nsaved stickiness.csv, role_vocab.csv")
