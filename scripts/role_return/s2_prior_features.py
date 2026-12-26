import sys; sys.stdout.reconfigure(encoding='utf-8')
import duckdb

con = duckdb.connect()
con.execute("SET threads TO 8")
MV = "read_parquet('C:/job_shared/outputs/95_e4_dated/moves_dated.parquet')"

# Role-switch rows with prior-derived features
con.execute(f"""
CREATE TABLE rs AS
SELECT cur_role, nxt_role,
  list_distinct(list_append([x.role FOR x IN prior IF x.role IS NOT NULL], cur_role)) AS held_roles,
  list_distinct([x.role FOR x IN prior
                 IF x.role IS NOT NULL AND x.co IS DISTINCT FROM cur_co
                    AND x.ed IS NOT NULL AND x.ed < sd]) AS gated_roles
FROM {MV}
WHERE cur_role IS NOT NULL AND nxt_role IS NOT NULL AND nxt_role != cur_role
""")
n = con.execute("SELECT COUNT(*) FROM rs").fetchone()[0]
print("role-switch rows:", n)

# (c) exploration curve aggregate: P(new role) by R = # distinct held roles
con.execute("""
COPY (
  SELECT len(held_roles) AS R,
         COUNT(*) AS n_moves,
         AVG(CASE WHEN list_contains(held_roles, nxt_role) THEN 0.0 ELSE 1.0 END) AS p_new
  FROM rs GROUP BY 1 ORDER BY 1
) TO 'C:/job_shared/outputs/102_role/role_pnew_by_R.csv' (HEADER)
""")
print("saved role_pnew_by_R.csv")

# (b) clogit sample: 100k menus
con.execute("""
COPY (
  SELECT cur_role, nxt_role, gated_roles
  FROM rs USING SAMPLE reservoir(100000 ROWS) REPEATABLE (42)
) TO 'C:/job_shared/outputs/102_role/clogit_sample.parquet' (FORMAT PARQUET)
""")
print("saved clogit_sample.parquet")

# gated-return incidence overall
print(con.execute("""
SELECT AVG(CASE WHEN len(gated_roles) > 0 THEN 1.0 ELSE 0.0 END) AS share_any_gated,
       AVG(CASE WHEN list_contains(gated_roles, nxt_role) THEN 1.0 ELSE 0.0 END) AS share_chosen_is_gated_return
FROM rs""").df().to_string(index=False))
