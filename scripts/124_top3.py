# -*- coding: utf-8 -*-
"""124: top-1 and top-3 of the education-ablation destination eval.
Outputs console + results.csv."""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import OUTPUTS

import numpy as np
import pandas as pd
from scipy.optimize import minimize

OUT = OUTPUTS / '124_top3'
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.RandomState(16)
# scoring:
#   S counts the origin industry (full-history S, as in 120/125); the exploration law
#   constants come from 125 (override: python scripts/124_top3.py <rho> <gamma>);
#   P = p_new * softmax(new industries) + (1 - p_new) * recency-weighted return share,
#   the origin never receives return weight.
RHO, GAM = (float(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) >= 3 else (0.959, 0.252)
W_IND = float(sys.argv[3]) if len(sys.argv) >= 4 else 2.18   # 126 refit (origin excluded)
print(f'exploration law: rho={RHO} gamma={GAM}  recency w={W_IND}')

print('loading...')
mv = pd.read_parquet(OUTPUTS / '107_canonical/moves20.parquet')
dist = pd.read_csv(OUTPUTS / '106_dist_fix/dist_fixed.csv')[['i', 'j', 'd_asym_new']]
inds = sorted(set(dist.i) | set(dist.j))
ix = {k: c for c, k in enumerate(inds)}
NI = len(inds)
D = np.full((NI, NI), dist.d_asym_new.median())
for r in dist.itertuples():
    D[ix[r.i], ix[r.j]] = r.d_asym_new

pm = pd.read_parquet(OUTPUTS / '114_gates/person_major20.parquet')
mv = mv.merge(pm, on='PERSON_ID', how='left')

print('edu PMI table (pre-2020)...')
tr20 = mv[(mv.yr < 2020) & mv.major.notna() & mv.j.isin(ix)]
cnt = tr20.groupby(['major', 'j']).size().rename('n').reset_index()
tot = cnt.groupby('major').n.sum()
majors = sorted(tot[tot >= 200].index)
mxx = {m: c for c, m in enumerate(majors)}
Ecnt = np.zeros((len(majors), NI))
for r in cnt.itertuples():
    if r.major in mxx:
        Ecnt[mxx[r.major], ix[r.j]] = r.n
pk = Ecnt.sum(axis=0) + 1
pk = pk / pk.sum()
pkm = (Ecnt + 1) / (Ecnt.sum(axis=1, keepdims=True) + NI)
PMI = np.log(pkm) - np.log(pk)[None, :]
PMI_z = (PMI - PMI.mean()) / PMI.std()

print('prior features...')
allinds_l, gated_l, order_l = [], [], []
for row, nsd, cco in zip(mv.prior.to_numpy(), mv.nxt_sd.to_numpy(), mv.cur_co.to_numpy()):
    ai, g, lastend = set(), set(), {}
    for p in (row if row is not None else []):
        ai.add(p['ind'])
        if p['co'] != cco and p['ed'] is not None and p['ed'] <= nsd:
            g.add(p['ind'])
            if p['ind'] not in lastend or p['ed'] > lastend[p['ind']]:
                lastend[p['ind']] = p['ed']
    allinds_l.append(ai); gated_l.append(g)
    order_l.append([k for k, _ in sorted(lastend.items(), key=lambda t: t[1])])
mv = mv.reset_index(drop=True)

print('menu loop (rng parity only)...')
flows = mv.groupby(['i', 'j']).size().rename('F').reset_index()
dest_by_i = {i: s.j.to_numpy() for i, s in flows.groupby('i')}
dest_pop = flows.groupby('j').F.sum().to_dict()
dmap = {(r.i, r.j): D[ix[r.i], ix[r.j]] for r in flows.itertuples() if r.i in ix and r.j in ix}
sample = mv.sample(500000, random_state=1)
for r in sample.itertuples():
    i, j = r.i, r.j
    if i not in dest_by_i or (i, j) not in dmap:
        continue
    pool = dest_by_i[i]
    pool = pool[(pool != i) & (pool != j)]
    if len(pool) < 3:
        continue
    rng.choice(pool, size=min(9, len(pool)), replace=False)

print('kernel MLE + top-1/top-3...')
sub = mv[mv.major.isin(mxx)].reset_index()
sizes = np.array([dest_pop.get(k, 1) for k in inds], float)
lnN = np.log(sizes + 1)
tr_idx = sub.index[(sub.yr < 2020) & sub.j.isin(ix) & sub.i.isin(ix)].to_numpy()
sel = rng.choice(tr_idx, size=min(40000, len(tr_idx)), replace=False)
expl_mask = np.array([sub.j.iat[s] not in allinds_l[sub['index'].iat[s]] for s in sel])
sel = sel[expl_mask]
oi = sub.i.iloc[sel].map(ix).to_numpy(); oj = sub.j.iloc[sel].map(ix).to_numpy()
om = sub.major.iloc[sel].map(mxx).to_numpy()
hm_mask = np.zeros((len(sel), NI), bool)
for rr, s in enumerate(sel):
    for kk in allinds_l[sub['index'].iat[s]]:
        if kk in ix:
            hm_mask[rr, ix[kk]] = True
    hm_mask[rr, oi[rr]] = True
EDUsel = PMI_z[om]
def nll3(par):
    al, be, de = par
    U = al * lnN[None, :] - be * D[oi] + de * EDUsel
    U[hm_mask] = -np.inf
    m = U.max(axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(U - m).sum(axis=1))
    return -(U[np.arange(len(oj)), oj] - lse).sum()
r3 = minimize(nll3, [1.0, 14.0, 0.5], method='Nelder-Mead', options={'maxiter': 400})
al3, be3, de3 = r3.x
print(f'  MLE: alpha={al3:.3f}  beta={be3:.2f}  delta={de3:.3f}')
r2 = minimize(lambda p: nll3([p[0], p[1], 0.0]), [1.0, 14.0], method='Nelder-Mead')
al2, be2 = r2.x
te = sub[(sub.yr >= 2020) & sub.j.isin(ix) & sub.i.isin(ix)]
te = te.sample(min(60000, len(te)), random_state=4)
res = []
for tag, (aa, bb, dd) in [('no edu', (al2, be2, 0.0)), ('with edu', (al3, be3, de3))]:
    hit1 = hit3 = n = 0
    for r in te.itertuples():
        ci = ix[r.i]
        u = aa * lnN - bb * D[ci] + dd * PMI_z[mxx[r.major]]
        mask = np.ones(NI, bool)
        for kk in allinds_l[r.index]:
            if kk in ix:
                mask[ix[kk]] = False
        mask[ci] = False
        u[~mask] = -np.inf
        S = len(allinds_l[r.index] | {r.i})
        pn = min(1.0, RHO * S ** (-GAM))
        p = np.exp(u - u[mask].max()); p /= max(p.sum(), 1e-12)
        o = [ix[x] for x in order_l[r.index] if x in ix and ix[x] != ci]
        if o:
            k = len(o)
            q = 1.0 if k == 1 else W_IND / (W_IND + k - 1)
            share = np.zeros(NI)
            share[o[-1]] = q
            for x in o[:-1]:
                share[x] += (1 - q) / (k - 1)
            p = pn * p + (1 - pn) * share
        tj = ix[r.j]
        top3 = np.argpartition(-p, 3)[:3]
        hit1 += (int(np.argmax(p)) == tj)
        hit3 += (tj in top3)
        n += 1
    print(f'  {tag:9s} top-1 = {hit1/n:.4f}   top-3 = {hit3/n:.4f}   (n={n})')
    res.append({'model': tag, 'top1': hit1/n, 'top3': hit3/n, 'n': n})
pd.DataFrame(res).to_csv(OUT / 'results.csv', index=False)
print('\nDONE')
