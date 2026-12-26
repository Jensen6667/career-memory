# -*- coding: utf-8 -*-
"""143: top-k accuracy (k = 1..5) of next-role prediction; same evaluation as the top-1 in 127.
Nothing is refitted: the pre-2020 role scores and the coefficients (eta pooled and by career stage,
mu pooled) are read from outputs/127_role_ladder_v2/{potential,coefs}.csv. Scored on all 2020-24
role changes given the observed destination industry; candidates = every role but the current one.
Ties are broken by role order, as argmax does in 127, so k = 1 reproduces 127's top1.csv (checked).
Output: outputs/143_next_role_topk/next_role_topk.csv (variant, stage, k, n_moves, n_hit, accuracy)
        outputs/143_next_role_topk/next_role_topk_by_industry.csv - the same hits counted by destination
        industry, all career stages together (destination_industry, variant, k, n_moves, n_hit, accuracy)"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import OUTPUTS

import numpy as np
import pandas as pd
from utils.sample import TAG, DROP_UNEMP, tagged, moves20_path

SRC = OUTPUTS / tagged('127_role_ladder_v2')
OUT = OUTPUTS / tagged('143_next_role_topk')
OUT.mkdir(parents=True, exist_ok=True)
STAGES = [('all', 0, 10**9), ('0-2', 0, 2), ('3-5', 3, 5), ('6+', 6, 10**9)]
KS = (1, 2, 3, 4, 5)

pot = pd.read_csv(SRC / 'potential.csv')
pot_pre = dict(zip(pot.role, pot.potential_pre2020))
co = pd.read_csv(SRC / 'coefs.csv').set_index('fit')
eta_pool, mu_pool = float(co.loc['pooled', 'eta']), float(co.loc['pooled', 'mu'])
print(f'sample tag {TAG!r}, drop unemployed {DROP_UNEMP}; coefficients from {SRC.name}:')
print(co[['eta', 'mu']].round(4).to_string())

# ---- same loading and candidate construction as 127 ----
mv = pd.read_parquet(moves20_path(OUTPUTS),
                     columns=['PERSON_ID', 'j', 'cur_role', 'nxt_role', 'yr', 'prior'])
mv = mv[mv.cur_role.notna() & mv.nxt_role.notna() & (mv.cur_role != mv.nxt_role)].copy()
if DROP_UNEMP:
    mv = mv[(mv.cur_role != 'unemployed') & (mv.nxt_role != 'unemployed')].copy()
roles = sorted(set(mv.nxt_role) | set(mv.cur_role))
rx = {k: c for c, k in enumerate(roles)}
NR = len(roles)
S_vec = np.array([pot_pre.get(r, 0.0) for r in roles])      # 'unemployed' neutral = 0
prior_roles, stage = [], []
for row in mv.prior.to_numpy():
    pr, n = set(), 0
    for p in (row if row is not None else []):
        if DROP_UNEMP and p['role'] == 'unemployed':
            continue
        n += 1
        if p['role'] is not None:
            pr.add(p['role'])
    prior_roles.append(pr); stage.append(n)
mv['stage'] = stage
mv = mv.reset_index(drop=True)

inds = sorted(set(mv.j))
jx = {k: c for c, k in enumerate(inds)}
RO = np.ones((len(inds), NR))
for (jj, r2), c in mv[mv.yr < 2020].groupby(['j', 'nxt_role']).size().items():
    RO[jx[jj], rx[r2]] += c
lnRO = np.log(RO)

te = mv[mv.yr >= 2020]
n = len(te)
J = te.j.map(jx).to_numpy(); Y = te.nxt_role.map(rx).to_numpy(); C = te.cur_role.map(rx).to_numpy()
H = np.zeros((n, NR))
for r_, ii in enumerate(te.index):
    for x in prior_roles[ii]:
        if x in rx:
            H[r_, rx[x]] = 1.0
st = te.stage.to_numpy()
eta_vec = np.select([st <= 2, st <= 5], [co.loc['0-2', 'eta'], co.loc['3-5', 'eta']],
                    co.loc['6+', 'eta']).reshape(-1, 1)
print(f'role changes scored (2020-24): {n}; roles {NR}')

variants = [('occupancy only', 0.0, 0.0),
            ('+ ladder (pooled eta)', eta_pool, 0.0),
            ('+ ladder (stage eta)', eta_vec, 0.0),
            ('+ memory (mu)', 0.0, mu_pool),
            ('full (pooled eta + mu)', eta_pool, mu_pool),
            ('full (stage eta + mu)', eta_vec, mu_pool)]
ar, cols = np.arange(n), np.arange(NR)[None, :]
n_by_ind = np.bincount(J, minlength=len(inds))
rows, ind_rows = [], []
for name, e_, m_ in variants:
    U = lnRO[J] + e_ * S_vec[None, :] + m_ * H
    U[ar, C] = -np.inf
    uy = U[ar, Y][:, None]
    # rank of the observed role: 1 + roles scored higher + tied roles that come earlier in role order
    rank = 1 + (U > uy).sum(axis=1) + ((U == uy) & (cols < Y[:, None])).sum(axis=1)
    for sname, lo, hi in STAGES:
        msk = (st >= lo) & (st <= hi)
        for k in KS:
            hit = int((rank[msk] <= k).sum())
            rows.append({'variant': name, 'stage': sname, 'k': k, 'n_moves': int(msk.sum()),
                         'n_hit': hit, 'accuracy': hit / int(msk.sum())})
    for k in KS:                                   # the same hits, counted by destination industry
        hit_by_ind = np.bincount(J[rank <= k], minlength=len(inds))
        for c, ind in enumerate(inds):
            ind_rows.append({'destination_industry': ind, 'variant': name, 'k': k,
                             'n_moves': int(n_by_ind[c]), 'n_hit': int(hit_by_ind[c]),
                             'accuracy': hit_by_ind[c] / n_by_ind[c] if n_by_ind[c] else np.nan})
res = pd.DataFrame(rows)
by_ind = pd.DataFrame(ind_rows)
tot = by_ind.groupby(['variant', 'k'])[['n_moves', 'n_hit']].sum()
ref = res[res.stage == 'all'].set_index(['variant', 'k'])[['n_moves', 'n_hit']]
assert (tot.loc[ref.index] == ref).all().all(), 'by-industry counts do not add up to the all-stage counts'

# ---- k = 1 must equal the archived top-1 of 127 ----
t1 = pd.read_csv(SRC / 'top1.csv').set_index('variant')
dev = 0.0
for name, _, _ in variants:
    for sname, col in (('all', 'top1'), ('0-2', 'top1_0-2'), ('3-5', 'top1_3-5'), ('6+', 'top1_6+')):
        got = res[(res.variant == name) & (res.stage == sname) & (res.k == 1)].accuracy.iloc[0]
        dev = max(dev, abs(got - t1.loc[name, col]))
print(f'k = 1 against 127 top1.csv: max |difference| = {dev:.2e}; n = {n} (127: {int(t1.n.iloc[0])})')
assert dev < 1e-12 and n == int(t1.n.iloc[0]), 'top-1 does not reproduce 127'

res.to_csv(OUT / 'next_role_topk.csv', index=False, float_format='%.6f')
by_ind.to_csv(OUT / 'next_role_topk_by_industry.csv', index=False, float_format='%.6f')
print(f'by destination industry: {by_ind.destination_industry.nunique()} industries, '
      f'moves per industry min {int(n_by_ind.min())} / median {int(np.median(n_by_ind))} / max {int(n_by_ind.max())}')
print('\naccuracy, all stages (rows: variant; columns: k)')
print(res[res.stage == 'all'].pivot(index='variant', columns='k', values='accuracy')
      .loc[[v[0] for v in variants]].round(4).to_string())
for sname, _, _ in STAGES[1:]:
    print(f'\naccuracy, stage {sname} (n = {int(res[res.stage == sname].n_moves.iloc[0])})')
    print(res[res.stage == sname].pivot(index='variant', columns='k', values='accuracy')
          .loc[[v[0] for v in variants]].round(4).to_string())
print('\nDONE ->', OUT)
