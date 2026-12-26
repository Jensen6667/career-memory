# -*- coding: utf-8 -*-
"""151: does the kernel give the exploration law?
For every switch of 145's sample, the probability of reaching a never-held industry is the
weight of the never-held destinations over the total weight, over all destinations of the origin
(not the nine sampled ones), with the parameters of 149 (fitted on choices through 2019; nothing
is fitted to the exploration curve):
    P_new = sum_{k not held} w_k / [ sum_{k not held} w_k + sum_{k held} w_k K_k ]
    w_k = exp(b_dist ln d(i,k) + b_size ln(size_k + 1)),  K_k = the form's odds ratio.
Forms: single indicator (K constant), ratio (K = k ((1+T)/(1+tau))^d), kernel + floor.
(a) mean predicted P_new by S, laid on the observed shares; (b) at S = 3, exploration against
years since the last exit.
Outputs: outputs/151_kernel_exploration/{by_S.csv, by_gap_S3.csv, law.csv, exploration.png}"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import OUTPUTS
from utils.blocked import blocked_sets

import numpy as np
import pandas as pd

SRC = Path(os.environ.get('JOB_SPELL_DIR', OUTPUTS / '145_spells'))
OUT = OUTPUTS / '151_kernel_exploration'
OUT.mkdir(parents=True, exist_ok=True)
EPS = 0.5 / 12
GAP_E = np.array([0, 1, 2, 3, 5, 8, 12, np.inf])
GAP_L = ['<1', '1-2', '2-3', '3-5', '5-8', '8-12', '12+']

F = pd.read_csv(OUTPUTS / '149_kernel_fit/forms.csv').set_index('form')
FORMS = ['indicator', 'ratio', 'kernel + floor']
mv = pd.read_parquet(SRC / 'switch20.parquet')
flows = pd.read_csv(SRC / 'flows_0824.csv')
dist = pd.read_csv(OUTPUTS / '106_dist_fix/dist_fixed.csv')[['i', 'j', 'd_asym_new']]
g = flows.merge(dist, on=['i', 'j'])
g = g[(g.i != g.j) & (g.F > 0) & (g.d_asym_new > 0)]
size = np.log(g.groupby('j').F.sum() + 1)
g['lsize'] = g.j.map(size)
g['ld'] = np.log(g.d_asym_new)
# base weight of every destination of every origin, and their total, per form
W = {f: {} for f in FORMS}
TOT = {f: {} for f in FORMS}
for f in FORMS:
    w = np.exp(F.b_dist[f] * g.ld + F.b_size[f] * g.lsize)
    for i, sub in g.assign(w=w).groupby('i'):
        W[f][i] = dict(zip(sub.j, sub.w))
        TOT[f][i] = sub.w.sum()
b_ind = F.b['indicator']
a_r, d_r = F.a['ratio'], F.d_ratio['ratio']
d_k, kap, c_k = F.d['kernel + floor'], F.kappa['kernel + floor'], F.c['kernel + floor']

blk = blocked_sets(mv.PERSON_ID.to_numpy(), mv.nxt_sd.to_numpy(), mv.i.to_numpy())   # empty unless JOB_DROP_BLOCKED=1
rows = []
for r, bset in zip(mv.itertuples(), blk):
    i, j = r.i, r.j
    if i not in TOT['ratio'] or j not in W['ratio'][i]:
        continue
    h = {}                          # held industry -> [years since last exit, years spent, kernel activation]
    seen = {i}
    for p in (r.prior if r.prior is not None else []):
        seen.add(p['ind'])
        if p['ind'] == i:
            continue
        ya = max((r.nxt_sd - p['ed']).days, 0) / 365.25
        yt = max((p['ed'] - p['sd']).days, 0) / 365.25
        t, T = max(ya, EPS), max(yt, EPS)
        A = np.log((t + T) / t) if abs(d_k - 1) < 1e-9 else ((t + T) ** (1 - d_k) - t ** (1 - d_k)) / (1 - d_k)
        if p['ind'] in h:
            e = h[p['ind']]
            e[0] = ya; e[1] += yt; e[2] += A
        else:
            h[p['ind']] = [ya, yt, A]
    for k in bset:                  # cannot be entered at this date: neither a return nor an exploration
        h.pop(k, None)
    out = [r.yr, len(seen), 0 if j in seen else 1, min((e[0] for e in h.values()), default=np.nan)]
    for f in FORMS:
        Wi = W[f][i]
        held = extra = 0.0
        for k, (ya, yt, A) in h.items():
            wk = Wi.get(k)
            if wk is None:
                continue
            K = np.exp(b_ind) if f == 'indicator' else (
                np.exp(a_r) * ((1 + yt) / (1 + ya)) ** d_r if f == 'ratio' else 1 + c_k + kap * A)
            held += wk
            extra += wk * (K - 1)
        tot = TOT[f][i] - sum(Wi.get(k, 0.0) for k in bset)
        out.append((tot - held) / (tot + extra))
    rows.append(out)
df = pd.DataFrame(rows, columns=['yr', 'S', 'new', 'gap'] + FORMS)
print(f'switches scored {len(df):,} of {len(mv):,}', flush=True)


def law(S, p, n):
    b = np.polyfit(np.log(S), np.log(p), 1, w=np.sqrt(n))
    return np.exp(b[1]), -b[0]


bys, laws = [], []
for per, d in (('all years', df), ('through 2019', df[df.yr <= 2019]), ('2020-2024', df[df.yr >= 2020])):
    t = d[d.S.between(1, 12)].groupby('S').agg(n=('new', 'size'), observed=('new', 'mean'),
                                               **{f: (f, 'mean') for f in FORMS}).reset_index()
    t.insert(0, 'period', per)
    bys.append(t)
    u = t[t.S.between(2, 8)]
    for col in ['observed'] + FORMS:
        rho, gam = law(u.S, u[col], u.n)
        laws.append({'period': per, 'curve': col, 'rho': rho, 'gamma': gam,
                     'P_S2': float(u[col].iloc[0]), 'P_S8': float(u[col].iloc[-1])})
bys = pd.concat(bys)
bys.to_csv(OUT / 'by_S.csv', index=False)
laws = pd.DataFrame(laws)
full = pd.read_csv(SRC / 'pnew.csv')
full = full[(full.win == 'win2008_2024') & full.S.between(2, 8)]
rho, gam = law(full.S, full.n_new / full.n, full.n)
laws = pd.concat([laws, pd.DataFrame([{'period': 'all years', 'curve': 'observed, all workers', 'rho': rho,
                                       'gamma': gam, 'P_S2': float((full.n_new / full.n).iloc[0]),
                                       'P_S8': float((full.n_new / full.n).iloc[-1])}])])
laws.to_csv(OUT / 'law.csv', index=False)
print(laws.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
print(bys[bys.period == 'all years'].to_string(index=False, float_format=lambda v: f'{v:.4f}'))

s3 = df[(df.S == 3) & df.gap.notna()].copy()      # no gap when neither held industry can be entered
s3['bin'] = np.searchsorted(GAP_E, s3.gap, side='right') - 1
gap = s3.groupby('bin').agg(n=('new', 'size'), mean_years=('gap', 'mean'), observed=('new', 'mean'),
                            **{f: (f, 'mean') for f in FORMS}).reset_index()
gap['se'] = np.sqrt(gap.observed * (1 - gap.observed) / gap.n)
gap['bin'] = [GAP_L[b] for b in gap.bin]
gap.to_csv(OUT / 'by_gap_S3.csv', index=False)
print(gap.to_string(index=False, float_format=lambda v: f'{v:.4f}'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=160)
sty = {'indicator': ('#7f7f7f', '--', 'single indicator'), 'ratio': ('#0072B2', '-', 'ratio form'),
       'kernel + floor': ('#D55E00', '-.', 'kernel + floor')}
ax = axs[0]
t = bys[(bys.period == 'all years') & bys.S.between(2, 10)]
ax.plot(t.S, t.observed, 'o', color='black', ms=5, label='observed')
for f, (c, ls, lab) in sty.items():
    ax.plot(t.S, t[f], color=c, ls=ls, lw=1.5, label=lab)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xticks([2, 3, 4, 5, 6, 8, 10]); ax.set_xticklabels(['2', '3', '4', '5', '6', '8', '10'])
ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9]); ax.set_yticklabels(['0.5', '0.6', '0.7', '0.8', '0.9'])
ax.set_xlabel('industries held, S'); ax.set_ylabel('probability the switch reaches a new industry')
ax.set_title('Exploration by S: observed and implied by the choice model', fontsize=10, loc='left')
ax.legend(frameon=False, fontsize=9)
ax = axs[1]
ax.errorbar(gap.mean_years, gap.observed, yerr=1.96 * gap.se, fmt='o', color='black', ms=5, capsize=2, label='observed')
for f, (c, ls, lab) in sty.items():
    ax.plot(gap.mean_years, gap[f], color=c, ls=ls, lw=1.5, label=lab)
ax.set_xscale('log'); ax.set_xticks([0.5, 1, 2, 5, 10, 20]); ax.set_xticklabels(['0.5', '1', '2', '5', '10', '20'])
ax.set_xlabel('years since the last exit'); ax.set_ylabel('probability of a new industry, S = 3')
ax.set_title('Same S, older history: more exploration', fontsize=10, loc='left')
ax.legend(frameon=False, fontsize=9)
for ax in axs:
    ax.minorticks_off()
    ax.grid(True, color='#e5e5e5', lw=0.6); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / 'exploration.png')
print('\nDONE ->', OUT)
