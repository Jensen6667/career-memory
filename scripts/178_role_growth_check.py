# -*- coding: utf-8 -*-
"""178: is the role hierarchy a by-product of uneven growth?
Reports the correlation of the role scores with the trend in each role's yearly number of role
changes for several windows of years, and adds two checks:
  (a) how much of the pairwise flow imbalance, log(F_ab / F_ba), differences in growth account for
      (weighted as in the fit of the scores), next to the share the scores account for;
      also with growth measured as the change between an earlier and a later part of the
      period (log ratio of the numbers of changes), for three choices of the two parts (growth_by_split.csv);
  (b) scores fitted separately to 2008-2013, 2014-2019 and 2020-2024 (year of the destination job):
      their correlations, and the share of a period's net flow that runs in the direction of scores
      fitted elsewhere.
The same is done for industries, with scores built in the same way.
Input: OUTPUTS/95_e4_dated/moves_dated.parquet (5% of workers; run with JOB_OUTPUTS_DIR=outputs_clean).
Outputs: OUTPUTS/178_role_growth_check/{growth_by_window.csv, growth_by_split.csv, stability_by_period.csv, scores_by_period.csv}"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import OUTPUTS

import duckdb
import numpy as np
import pandas as pd

assert OUTPUTS.name != 'outputs', 'run with JOB_OUTPUTS_DIR=outputs_clean'
SRC = (OUTPUTS / '95_e4_dated/moves_dated.parquet').as_posix()
OUT = OUTPUTS / '178_role_growth_check'
OUT.mkdir(parents=True, exist_ok=True)
WINDOWS = ((2000, 2023), (2005, 2023), (2008, 2024), (2010, 2019), (2012, 2022))
PERIODS = ((2008, 2013), (2014, 2019), (2020, 2024))
SPLITS = (((2008, 2015), (2016, 2024)), ((2008, 2013), (2020, 2024)), ((2000, 2011), (2012, 2023)))   # (earlier, later) years
con = duckdb.connect()


def potential(F, items):
    """as in 163: weighted least squares of log(F_ab / F_ba) on score differences."""
    rx = {r: k for k, r in enumerate(items)}
    A, y, w = [], [], []
    for (a, b), n in F.items():
        if a in rx and b in rx and a < b and (b, a) in F:
            row = np.zeros(len(items)); row[rx[b]] = 1; row[rx[a]] = -1
            A.append(row); y.append(np.log(n / F[(b, a)])); w.append(n + F[(b, a)])
    A, y, w = np.array(A), np.array(y), np.sqrt(np.array(w, float))
    s = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
    return pd.Series(dict(zip(items, s - s.mean())))


def pairs(F, items):
    out = [(a, b, np.log(n / F[(b, a)]), n + F[(b, a)], n - F[(b, a)]) for (a, b), n in F.items() if a in items and b in items and a < b and (b, a) in F]
    return pd.DataFrame(out, columns=['a', 'b', 'y', 'w', 'net'])


def r2(y, d, w):
    """weighted share of the variation of y that one difference d accounts for (no intercept: y flips sign with the pair)."""
    beta = np.sum(w * d * y) / np.sum(w * d * d)
    return 1 - np.sum(w * (y - beta * d) ** 2) / np.sum(w * y ** 2)


def direction(P, d):
    return np.sum(np.abs(P.net.values) * (np.sign(P.net.values) == np.sign(d))) / np.sum(np.abs(P.net.values))


def growth(tab, ko, ki, a, b):
    yr = tab[tab.yr.between(a, b)]
    vy = (yr.groupby([ko, 'yr']).n.sum().rename_axis(['k', 'yr']).add(yr.groupby([ki, 'yr']).n.sum().rename_axis(['k', 'yr']), fill_value=0)).reset_index(name='v')
    return pd.Series({k: np.polyfit(g.yr, np.log(g.v), 1)[0] for k, g in vy.groupby('k') if len(g) >= 5 and (g.v > 0).all()})


def change(tab, ko, ki, early, late):
    """log ratio of an item's number of changes (out of it or into it) in the later years to that in the earlier years."""
    def vol(a, b):
        yr = tab[tab.yr.between(a, b)]
        return yr.groupby(ko).n.sum().rename_axis('k').add(yr.groupby(ki).n.sum().rename_axis('k'), fill_value=0)
    e, l = vol(*early), vol(*late)
    k = e.index.intersection(l.index)
    return np.log(l[k] / e[k])


def flows(tab, ko, ki):
    return {k: int(v) for k, v in tab.groupby([ko, ki]).n.sum().items()}


G, H, S, SC = [], [], [], []
for space, ko, ki, drop, where in (('roles', 'cur_role', 'nxt_role', ('unemployed',), 'cur_role IS NOT NULL AND nxt_role IS NOT NULL AND cur_role != nxt_role'),
                                   ('industries', 'i', 'j', (), 'i IS NOT NULL AND j IS NOT NULL AND i != j')):
    tab = con.execute(f"SELECT {ko}, {ki}, year(nxt_sd) AS yr, count(*) AS n FROM read_parquet('{SRC}') WHERE {where} GROUP BY 1, 2, 3").df()
    items = sorted((set(tab[ko]) | set(tab[ki])) - set(drop))
    Fall = flows(tab, ko, ki); s_all = potential(Fall, items); P = pairs(Fall, set(items))
    d_s = s_all.reindex(P.b).values - s_all.reindex(P.a).values
    r2_s = r2(P.y.values, d_s, P.w.values)
    print(f'{space}: {len(items)} items, {len(P)} pairs, {int(tab.n.sum()):,} changes; scores account for {100 * r2_s:.1f}% of the imbalance, direction {100 * direction(P, d_s):.1f}%')
    if space == 'roles':                                # the all-years scores must be those of 163
        v4 = pd.read_csv(OUTPUTS / '102_role/v4_hierarchy.csv').set_index('role').potential_exUnemp.reindex(items)
        assert np.allclose(v4.values, s_all.values, atol=1e-9), 'scores differ from 102_role/v4_hierarchy.csv'
    sc = pd.DataFrame({'space': space, 'item': items, 'score_all_years': s_all.values})
    for a, b in WINDOWS:
        g = growth(tab, ko, ki, a, b).reindex(items); ok = g.notna().values
        d_g = g.reindex(P.b).values - g.reindex(P.a).values; m = ~np.isnan(d_g)
        G.append({'space': space, 'window': f'{a}-{b}', 'items': int(ok.sum()), 'pearson_score_growth': np.corrcoef(s_all.values[ok], g.values[ok])[0, 1],
                  'spearman_score_growth': s_all[ok].corr(g[ok], method='spearman'), 'share_of_imbalance_from_growth_differences': r2(P.y.values[m], d_g[m], P.w.values[m]),
                  'share_of_imbalance_from_score_differences': r2(P.y.values[m], d_s[m], P.w.values[m])})
        sc[f'growth_{a}_{b}'] = g.values
    for early, late in SPLITS:
        g = change(tab, ko, ki, early, late).reindex(items); ok = g.notna().values
        d_g = g.reindex(P.b).values - g.reindex(P.a).values; m = ~np.isnan(d_g)
        H.append({'space': space, 'earlier': f'{early[0]}-{early[1]}', 'later': f'{late[0]}-{late[1]}', 'items': int(ok.sum()),
                  'pearson_score_growth': np.corrcoef(s_all.values[ok], g.values[ok])[0, 1], 'spearman_score_growth': s_all[ok].corr(g[ok], method='spearman'),
                  'share_of_imbalance_from_growth_differences': r2(P.y.values[m], d_g[m], P.w.values[m]),
                  'share_of_imbalance_from_score_differences': r2(P.y.values[m], d_s[m], P.w.values[m])})
    per, Pp = {}, {}
    for a, b in PERIODS:
        sub = tab[tab.yr.between(a, b)]; Fp = flows(sub, ko, ki)
        per[(a, b)] = potential(Fp, items); Pp[(a, b)] = pairs(Fp, set(items))
        sc[f'score_{a}_{b}'] = per[(a, b)].values
        d_o = s_all.reindex(Pp[(a, b)].b).values - s_all.reindex(Pp[(a, b)].a).values
        S.append({'space': space, 'scores_from': 'all years', 'applied_to': f'{a}-{b}', 'changes_in_period': int(sub.n.sum()), 'pearson': np.corrcoef(per[(a, b)], s_all)[0, 1],
                  'spearman': per[(a, b)].corr(s_all, method='spearman'), 'share_of_net_flow_in_score_direction': direction(Pp[(a, b)], d_o),
                  'share_of_imbalance_accounted_for': r2(Pp[(a, b)].y.values, d_o, Pp[(a, b)].w.values)})
    for p1 in PERIODS:
        for p2 in PERIODS:
            if p1 == p2: continue
            d_o = per[p1].reindex(Pp[p2].b).values - per[p1].reindex(Pp[p2].a).values
            S.append({'space': space, 'scores_from': f'{p1[0]}-{p1[1]}', 'applied_to': f'{p2[0]}-{p2[1]}', 'changes_in_period': int(tab[tab.yr.between(*p2)].n.sum()),
                      'pearson': np.corrcoef(per[p1], per[p2])[0, 1], 'spearman': per[p1].corr(per[p2], method='spearman'),
                      'share_of_net_flow_in_score_direction': direction(Pp[p2], d_o), 'share_of_imbalance_accounted_for': r2(Pp[p2].y.values, d_o, Pp[p2].w.values)})
    SC.append(sc)
G, H, S = pd.DataFrame(G), pd.DataFrame(H), pd.DataFrame(S)
G.to_csv(OUT / 'growth_by_window.csv', index=False); H.to_csv(OUT / 'growth_by_split.csv', index=False); S.to_csv(OUT / 'stability_by_period.csv', index=False)
pd.concat(SC, ignore_index=True).to_csv(OUT / 'scores_by_period.csv', index=False)
pd.set_option('display.width', 250)
print(G.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
print(H.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
print(S.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
print('\nDONE ->', OUT)
