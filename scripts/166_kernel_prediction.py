# -*- coding: utf-8 -*-
"""166: how well does each form of the history term predict where a switch goes?
Out of time: parameters are those of 149 (fitted on choices through 2019); the switches scored
are those of 2020-2024 in 145's sample. For every switch the model ranks all destinations
observed from the origin industry (not the ten sampled options), with
    score_k = exp(b_dist ln d(i,k) + b_size ln(size_k + 1)) * K_k,   K_k = 1 if k was never held.
Forms: no history; single indicator; rank rule (most recently left / left earlier); ratio form;
the kernel; kernel + floor. Reported: share of switches whose actual destination is ranked
first / in the top 3 / top 5, for all switches, for returns, and for explorations; and, for
returns, how often the model picks the right one among the industries the worker held before.
Outputs: outputs/166_kernel_prediction/{hits.csv, by_years_away.csv}"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import OUTPUTS
from utils.blocked import blocked_sets

import numpy as np
import pandas as pd

SRC = OUTPUTS / '145_spells'
OUT = OUTPUTS / '166_kernel_prediction'
OUT.mkdir(parents=True, exist_ok=True)
EPS = 0.5 / 12
F = pd.read_csv(OUTPUTS / '149_kernel_fit/forms.csv').set_index('form')
FORMS = ['no history', 'indicator', 'rank rule', 'ratio', 'kernel', 'kernel + floor']
mv = pd.read_parquet(SRC / 'switch20.parquet')
mv = mv[mv.yr >= 2020]
flows = pd.read_csv(SRC / 'flows_0824.csv')
dist = pd.read_csv(OUTPUTS / '106_dist_fix/dist_fixed.csv')[['i', 'j', 'd_asym_new']]
g = flows.merge(dist, on=['i', 'j'])
g = g[(g.i != g.j) & (g.F > 0) & (g.d_asym_new > 0)]
g['lsize'] = g.j.map(np.log(g.groupby('j').F.sum() + 1))
g['ld'] = np.log(g.d_asym_new)
IDX, W = {}, {f: {} for f in FORMS}
for i, sub in g.groupby('i'):
    IDX[i] = {k: n for n, k in enumerate(sub.j)}
    for f in FORMS:
        W[f][i] = np.exp(F.b_dist[f] * sub.ld.to_numpy() + F.b_size[f] * sub.lsize.to_numpy())


def K_of(f, ya, yt, A, recent):
    if f == 'indicator':
        return np.exp(F.b[f])
    if f == 'rank rule':
        return np.exp(F.b_recent[f] if recent else F.b_older[f])
    if f == 'ratio':
        return np.exp(F.a[f]) * ((1 + yt) / (1 + ya)) ** F.d_ratio[f]
    return 1 + F.c[f] + F.kappa[f] * A[f]


def act(d, t, T):
    return np.log((t + T) / t) if abs(d - 1) < 1e-9 else ((t + T) ** (1 - d) - t ** (1 - d)) / (1 - d)


blk = blocked_sets(mv.PERSON_ID.to_numpy(), mv.nxt_sd.to_numpy(), mv.i.to_numpy())   # empty unless JOB_DROP_BLOCKED=1
rows = []
for r, bset in zip(mv.itertuples(), blk):
    i, j = r.i, r.j
    if i not in IDX or j not in IDX[i]:
        continue
    ix = IDX[i]
    h = {}                                   # held industry -> [years away, years spent, activations]
    for p in (r.prior if r.prior is not None else []):
        k = p['ind']
        if k == i:
            continue
        ya = max((r.nxt_sd - p['ed']).days, 0) / 365.25
        yt = max((p['ed'] - p['sd']).days, 0) / 365.25
        A = {f: act(F.d[f], max(ya, EPS), max(yt, EPS)) for f in ('kernel', 'kernel + floor')}
        if k in h:
            h[k][0] = ya; h[k][1] += yt
            for f in A:
                h[k][2][f] += A[f]
        else:
            h[k] = [ya, yt, A]
    for k in bset:                           # cannot be entered at this date: not a candidate
        h.pop(k, None)
    held = [k for k in h if k in ix]
    recent = min(held, key=lambda k: h[k][0]) if held else None
    is_ret = j in h
    out = [r.yr, int(is_ret), len(held), h[j][0] if is_ret else np.nan, int(is_ret and j == recent)]
    for f in FORMS:
        s = W[f][i].copy()
        for k in bset:
            if k in ix:
                s[ix[k]] = 0.0
        if f != 'no history':
            for k in held:
                s[ix[k]] *= K_of(f, h[k][0], h[k][1], h[k][2], k == recent)
        out.append(int((s > s[ix[j]]).sum()) + 1)                       # rank among all destinations
        if is_ret:
            out.append(int(sum(s[ix[k]] > s[ix[j]] for k in held)) + 1)  # rank among held industries
        else:
            out.append(0)
    rows.append(out)
cols = ['yr', 'ret', 'n_held', 'years_away', 'to_recent']
for f in FORMS:
    cols += [f'rank|{f}', f'rank_held|{f}']
d = pd.DataFrame(rows, columns=cols)
print(f'switches scored {len(d):,} of {len(mv):,}; returns {d.ret.mean():.3f}; candidates per origin: median {int(np.median([len(v) for v in IDX.values()]))}')

res = []
for f in FORMS:
    rk = d[f'rank|{f}']
    row = {'form': f}
    for nm, m in (('all', np.ones(len(d), bool)), ('returns', d.ret == 1), ('explorations', d.ret == 0)):
        for k in (1, 3, 5):
            row[f'top{k}_{nm}'] = (rk[m] <= k).mean()
    m2 = (d.ret == 1) & (d.n_held >= 2)
    row['right_held_industry_2plus'] = (d.loc[m2, f'rank_held|{f}'] == 1).mean()
    res.append(row)
res = pd.DataFrame(res)
m2 = (d.ret == 1) & (d.n_held >= 2)
print(f'returns with at least two held industries: {int(m2.sum()):,}; share going to the most recently left one {d.loc[m2, "to_recent"].mean():.3f}; '
      f'mean number held {d.loc[m2, "n_held"].mean():.2f}')
res.to_csv(OUT / 'hits.csv', index=False)
print(res.round(4).to_string(index=False))

d['band'] = pd.cut(d.years_away, [0, 2, 5, 10, 100], right=False, labels=['0-2', '2-5', '5-10', '10+'])
by = d[d.ret == 1].groupby('band', observed=True).apply(
    lambda t: pd.Series({'n': len(t), **{f: (t[f'rank|{f}'] <= 1).mean() for f in FORMS}})).reset_index()
by.to_csv(OUT / 'by_years_away.csv', index=False)
print('\ntop-1 among returns, by years since leaving the destination:')
print(by.round(4).to_string(index=False))
print('\nDONE ->', OUT)
