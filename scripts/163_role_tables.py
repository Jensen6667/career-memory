# -*- coding: utf-8 -*-
"""163: the role tables that had no archived script (102_role/v4_hierarchy.csv; fig3_data/
lifecycle_stage.csv), rebuilt from the 5% dated extract following the archived definitions.
With the default OUTPUTS the script only compares its numbers with the archived tables (nothing
is overwritten). With JOB_OUTPUTS_DIR=outputs_clean it writes the tables for the cleaned records.
  v4: potential = weighted least squares of log(F_ij / F_ji) on s_j - s_i, weights F_ij + F_ji
      (with and without 'unemployed'); volume = role changes into plus out of the role;
      growth = slope of log yearly volume, 2000-2023; stage shares = share of each role among the
      origin roles of role changes, by number of earlier jobs (0-2, 3-5, 6+)."""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import ROOT, OUTPUTS

import duckdb
import numpy as np
import pandas as pd

CLEAN = OUTPUTS.name != 'outputs'
SRC = (OUTPUTS / '95_e4_dated/moves_dated.parquet').as_posix()
con = duckdb.connect()


def potential(F, roles):
    rx = {r: k for k, r in enumerate(roles)}
    A, y, w = [], [], []
    for (a, b), n in F.items():
        if a in rx and b in rx and a < b and (b, a) in F:
            row = np.zeros(len(roles)); row[rx[b]] = 1; row[rx[a]] = -1
            A.append(row); y.append(np.log(n / F[(b, a)])); w.append(n + F[(b, a)])
    A, y, w = np.array(A), np.array(y), np.sqrt(np.array(w, float))
    s = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
    return dict(zip(roles, s - s.mean()))


rc = con.execute(f"""
  SELECT cur_role, nxt_role, year(nxt_sd) AS yr, least(coalesce(len(prior), 0), 99) AS stage, count(*) AS n
  FROM read_parquet('{SRC}')
  WHERE cur_role IS NOT NULL AND nxt_role IS NOT NULL AND cur_role != nxt_role
  GROUP BY 1, 2, 3, 4""").df()
print(f'role changes: {int(rc.n.sum()):,}')
f = rc.groupby(['cur_role', 'nxt_role']).n.sum()
F = {k: int(v) for k, v in f.items()}
roles = sorted(set(rc.cur_role) | set(rc.nxt_role))
pot = potential(F, roles)
pot_ex = potential(F, [r for r in roles if r != 'unemployed'])
out_n, in_n = rc.groupby('cur_role').n.sum(), rc.groupby('nxt_role').n.sum()
vol = (out_n.reindex(roles).fillna(0) + in_n.reindex(roles).fillna(0))
net = (in_n.reindex(roles).fillna(0) - out_n.reindex(roles).fillna(0))
yr = rc[rc.yr.between(2000, 2023)]
vy = (yr.groupby(['cur_role', 'yr']).n.sum().rename_axis(['role', 'yr']).add(
      yr.groupby(['nxt_role', 'yr']).n.sum().rename_axis(['role', 'yr']), fill_value=0)).reset_index(name='v')
slope = {r: np.polyfit(g.yr, np.log(g.v), 1)[0] for r, g in vy.groupby('role')}
# stage shares: every transition of the extract with a recorded origin role and at least one earlier
# job, by the number of earlier jobs (the archived table's "0-2" band holds 1 and 2)
st = con.execute(f"""
  SELECT CASE WHEN len(prior) <= 2 THEN 'share_stage_0_2' WHEN len(prior) <= 5 THEN 'share_stage_3_5'
              ELSE 'share_stage_6p' END AS band, cur_role, count(*) AS n
  FROM read_parquet('{SRC}') WHERE cur_role IS NOT NULL AND len(prior) >= 1 GROUP BY 1, 2""").df()
sh = st.groupby(['band', 'cur_role']).n.sum().unstack(0).reindex(roles).fillna(0)
sh = sh / sh.sum()
v4 = pd.DataFrame({'role': roles, 'potential': [pot[r] for r in roles],
                   'potential_exUnemp': [pot_ex.get(r, np.nan) for r in roles],
                   'volume_total': vol.to_numpy(float), 'net_inflow': net.to_numpy(float),
                   'net_inflow_rate': (net / vol).to_numpy(), 'growth_slope_2000_2023': [slope.get(r, np.nan) for r in roles],
                   'share_stage_0_2': sh.share_stage_0_2.to_numpy(), 'share_stage_3_5': sh.share_stage_3_5.to_numpy(),
                   'share_stage_6p': sh.share_stage_6p.to_numpy()})
v4['stage_gain_log'] = np.log(v4.share_stage_6p / v4.share_stage_0_2)
v4['monotone_up'] = (v4.share_stage_0_2 < v4.share_stage_3_5) & (v4.share_stage_3_5 < v4.share_stage_6p)
v4['monotone_down'] = (v4.share_stage_0_2 > v4.share_stage_3_5) & (v4.share_stage_3_5 > v4.share_stage_6p)

# lifecycle by stage: x = number of earlier jobs at the switch (1..8, 9 = 9+; at least one); fresh share over all
# industry switches, return share over the switches where a return is possible
life = con.execute(f"""
  WITH m AS (
    SELECT least(len(prior), 9) AS stage,
           list_distinct(list_transform(prior, lambda x: x.ind)) AS pi, i, j
    FROM read_parquet('{SRC}') WHERE i != j AND len(prior) >= 1
  ),
  f AS (SELECT stage, NOT coalesce(list_contains(pi, j), FALSE) AS fresh,
               len(list_filter(coalesce(pi, []::VARCHAR[]), lambda x: x != i)) > 0 AS elig FROM m)
  SELECT stage, count(*) AS n, avg(fresh::INT) AS fresh_share,
         sum((NOT fresh AND elig)::INT) / nullif(sum(elig::INT), 0) AS ret_among_elig
  FROM f GROUP BY 1 ORDER BY 1""").df()

old4 = pd.read_csv(ROOT / 'outputs/102_role/v4_hierarchy.csv')
if not CLEAN:
    m = old4.merge(v4, on='role', suffixes=('_old', '_new'))
    for c in ['potential', 'potential_exUnemp', 'volume_total', 'net_inflow', 'growth_slope_2000_2023',
              'share_stage_0_2', 'share_stage_3_5', 'share_stage_6p', 'stage_gain_log']:
        print(f'  {c:26s} max |new - archived| = {(m[c + "_new"] - m[c + "_old"]).abs().max():.6f}')
    ol = pd.read_csv(ROOT / 'outputs/fig3_data/lifecycle_stage.csv')
    ml = ol.merge(life, on='stage', suffixes=('_old', '_new'))
    print('  lifecycle: rows', len(ol), len(life), 'max |diff| n %d, fresh %.6f, return %.6f' % (
        (ml.n_old - ml.n_new).abs().max(), (ml.fresh_share_old - ml.fresh_share_new).abs().max(),
        (ml.ret_among_elig_old - ml.ret_among_elig_new).abs().max()))
else:
    v4['wage_proxy'] = v4.role.map(dict(zip(old4.role, old4.wage_proxy)))      # industry-level proxy, not recomputed
    (OUTPUTS / '102_role').mkdir(parents=True, exist_ok=True)
    (OUTPUTS / 'fig3_data').mkdir(parents=True, exist_ok=True)
    v4.to_csv(OUTPUTS / '102_role/v4_hierarchy.csv', index=False)
    life.to_csv(OUTPUTS / 'fig3_data/lifecycle_stage.csv', index=False)
    m = old4.merge(v4, on='role', suffixes=('_old', '_new'))
    ex = m[m.role != 'unemployed']
    print('cleaned vs archived score (excl. unemployed): Pearson %.4f, Spearman %.4f, max |diff| %.3f' % (
        ex.potential_exUnemp_old.corr(ex.potential_exUnemp_new),
        ex.potential_exUnemp_old.corr(ex.potential_exUnemp_new, method='spearman'),
        (ex.potential_exUnemp_old - ex.potential_exUnemp_new).abs().max()))
    print(v4.sort_values('potential_exUnemp', ascending=False)[['role', 'potential_exUnemp', 'volume_total', 'stage_gain_log']].round(3).to_string(index=False))
    print(life.round(4).to_string(index=False))
