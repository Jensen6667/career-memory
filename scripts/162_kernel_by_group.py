# -*- coding: utf-8 -*-
"""162: does the memory kernel keep its shape within groups of workers and switches?
The ratio form of 149,  odds ratio = k * ((1+T)/(1+tau))^d,  is refitted inside every group
of the nine grouping variables of 135 (career age, cohort, period, origin sector, origin role,
employer size, region, major family, STEM), on the menus of 147. Group labels are built for
each switch exactly as in 135_heterogeneity.sql (employer attributes from 161).
A group is fitted when it has at least MIN_MENUS menus and MIN_RET chosen returns.
Outputs: outputs/162_kernel_by_group/{by_group.csv, summary.csv, by_group.png}"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import ROOT, OUTPUTS
from utils.clogit import clogit

import duckdb
import numpy as np
import pandas as pd

OUT = OUTPUTS / '162_kernel_by_group'
OUT.mkdir(parents=True, exist_ok=True)
MIN_MENUS, MIN_RET = 5000, 300
SW = (OUTPUTS / '145_spells/switch20.parquet').as_posix()
CO = (OUTPUTS / '135_heterogeneity_clean/company_attr_p01.parquet').as_posix()
MJ = (ROOT / 'outputs/114_gates/person_major20.parquet').as_posix()
CIP = (ROOT / 'docs/major_to_cip.csv').as_posix()

lab = duckdb.sql(f"""
WITH m AS (
  SELECT file_row_number AS menu, PERSON_ID, cur_co, cur_role, yr, nxt_sd,       -- 147: menu = row of switch20
         least(coalesce(list_min(list_transform(prior, lambda x: x.sd)), sd), sd) AS sd1
  FROM read_parquet('{SW}', file_row_number = true)
),
n AS (SELECT *, year(sd1) AS first_year, date_diff('day', sd1, nxt_sd) / 365.25 AS ca FROM m)
SELECT n.menu,
  CASE WHEN ca < 2 THEN '0-2' WHEN ca < 5 THEN '2-5' WHEN ca < 10 THEN '5-10'
       WHEN ca < 15 THEN '10-15' WHEN ca < 20 THEN '15-20' ELSE '20+' END AS career_age,
  CASE WHEN first_year < 1995 THEN '<1995' WHEN first_year < 2005 THEN '1995-2004'
       WHEN first_year < 2015 THEN '2005-2014' ELSE '2015+' END AS cohort,
  CASE WHEN yr <= 2011 THEN '2008-2011' WHEN yr <= 2015 THEN '2012-2015' WHEN yr <= 2019 THEN '2016-2019'
       WHEN yr <= 2021 THEN '2020-2021' ELSE '2022-2024' END AS period,
  CASE WHEN a.naics2 IS NULL THEN 'unknown'
       WHEN a.naics2 IN ('31','32','33') THEN '31-33' WHEN a.naics2 IN ('44','45') THEN '44-45'
       WHEN a.naics2 IN ('48','49') THEN '48-49' ELSE a.naics2 END AS origin_naics,
  coalesce(n.cur_role, 'unknown') AS origin_role,
  coalesce(a.size_band, 'unknown') AS employer_size,
  CASE WHEN a.region IN ('connecticut','maine','massachusetts','new hampshire','rhode island','vermont','new jersey','new york','pennsylvania') THEN 'Northeast'
       WHEN a.region IN ('illinois','indiana','michigan','ohio','wisconsin','iowa','kansas','minnesota','missouri','nebraska','north dakota','south dakota') THEN 'Midwest'
       WHEN a.region IN ('delaware','florida','georgia','maryland','north carolina','south carolina','virginia','district of columbia','west virginia','alabama','kentucky','mississippi','tennessee','arkansas','louisiana','oklahoma','texas') THEN 'South'
       WHEN a.region IN ('arizona','colorado','idaho','montana','nevada','new mexico','utah','wyoming','alaska','california','hawaii','oregon','washington') THEN 'West'
       WHEN a.region IS NULL THEN 'unknown' ELSE 'other' END AS region,
  coalesce(c.cip_family, CASE WHEN pm.major IS NULL THEN 'no major' ELSE 'other' END) AS cip_family,
  CASE WHEN pm.major IS NULL THEN 'no major' WHEN c.stem = 1 THEN 'STEM' WHEN c.stem = 0 THEN 'non-STEM' ELSE 'other' END AS stem
FROM n
LEFT JOIN read_parquet('{CO}') a ON n.cur_co = a.COMPANY_ID
LEFT JOIN read_parquet('{MJ}') pm ON n.PERSON_ID = pm.PERSON_ID
LEFT JOIN read_csv_auto('{CIP}') c ON pm.major = c.major
ORDER BY n.menu
""").df()
GV = ['career_age', 'cohort', 'period', 'origin_naics', 'origin_role', 'employer_size', 'region', 'cip_family', 'stem']
print('switches labelled', len(lab), flush=True)

men = pd.read_parquet(OUTPUTS / '147_kernel_empirical/menus.parquet',
                      columns=['menu', 'person', 'chosen', 'ret', 'ld_c', 'lpop', 'years_away', 'years_spent'])
has = men.ret.to_numpy() == 1
men['x'] = np.where(has, np.log1p(np.nan_to_num(men.years_spent.to_numpy()))
                    - np.log1p(np.nan_to_num(men.years_away.to_numpy())), 0.0)
FE = ['ret', 'x', 'ld_c', 'lpop']
th, se = clogit(men, FE)
pooled = {'a': th[0], 'd': th[1], 'd_se': se[1]}
print(f"pooled: a = {th[0]:.3f}, d = {th[1]:.3f} (se {se[1]:.4f})", flush=True)

rows = []
for gv in GV:
    g = lab[gv].to_numpy()[men.menu.to_numpy()]
    for name in pd.unique(g):
        d = men[g == name]
        nm, nr = d.menu.nunique(), int(((d.chosen == 1) & (d.ret == 1)).sum())
        if nm < MIN_MENUS or nr < MIN_RET:
            continue
        try:
            t, s = clogit(d, FE)
        except Exception as e:
            print('  failed', gv, name, repr(e)[:80]); continue
        rows.append({'group_var': gv, 'group': name, 'menus': nm, 'chosen_returns': nr,
                     'a': t[0], 'a_se': s[0], 'k': np.exp(t[0]), 'd': t[1], 'd_se': s[1],
                     'd_lo': t[1] - 1.96 * s[1], 'd_hi': t[1] + 1.96 * s[1]})
    print(gv, 'done', flush=True)
res = pd.DataFrame(rows)
res.to_csv(OUT / 'by_group.csv', index=False)
w = 1 / res.d_se ** 2
big = res[res.menus >= 20000]
summ = pd.DataFrame([{
    'groups_fitted': len(res), 'pooled_a': pooled['a'], 'pooled_d': pooled['d'], 'pooled_d_se': pooled['d_se'],
    'd_min': res.d.min(), 'd_max': res.d.max(), 'd_median': res.d.median(),
    'd_p10': res.d.quantile(0.1), 'd_p90': res.d.quantile(0.9),
    'share_d_positive': (res.d > 0).mean(), 'share_interval_excludes_zero': (res.d_lo > 0).mean(),
    'share_within_0p1_of_pooled': ((res.d - pooled['d']).abs() <= 0.1).mean(),
    'groups_20k_menus': len(big), 'd_min_20k': big.d.min(), 'd_max_20k': big.d.max(),
    'k_min_20k': big.k.min(), 'k_max_20k': big.k.max()}])
summ.to_csv(OUT / 'summary.csv', index=False)
print(summ.T.to_string(header=False, float_format=lambda v: f'{v:.3f}'))
print(res.sort_values(['group_var', 'd']).to_string(index=False, float_format=lambda v: f'{v:.3f}'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r = res.sort_values(['group_var', 'd']).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7.5, 0.16 * len(r) + 1.2), dpi=150)
col = {g: c for g, c in zip(GV, ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9', '#000000', '#7f7f7f', '#8c564b'])}
for n, x in r.iterrows():
    ax.plot([x.d_lo, x.d_hi], [n, n], color=col[x.group_var], lw=1)
    ax.plot(x.d, n, 'o', color=col[x.group_var], ms=3)
ax.axvline(pooled['d'], color='black', lw=0.8, ls='--')
ax.axvline(0, color='#bbbbbb', lw=0.8)
ax.set_yticks(range(len(r))); ax.set_yticklabels([f'{a}: {b}' for a, b in zip(r.group_var, r.group)], fontsize=4.5)
ax.set_xlabel('exponent d of the ratio form, by group (95% interval); dashed = all switches')
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / 'by_group.png')
print('\nDONE ->', OUT)
