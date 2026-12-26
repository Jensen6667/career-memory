# -*- coding: utf-8 -*-
"""111: person-level walk-forward for the destination and role modules.
For each test year t in 2012-2024: fit rho,gamma (P_new curve), alpha,beta
(exploration kernel), w (recency) and the role tables on moves with yr < t,
then score year-t moves: full-candidate top-1 for industry destination
(vs size-argmax and most-recent heuristics) and role top-1 among role-changers.
Outputs: outputs/111_walkforward/{yearly.csv, params.csv}"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import ROOT, OUTPUTS

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

from utils.sample import TAG, SEED_OFFSET, tagged, moves20_path

OUT = OUTPUTS / tagged('111_walkforward')
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.RandomState(11 + SEED_OFFSET)

print(f'loading... (sample tag {TAG!r})')
mv = pd.read_parquet(moves20_path(OUTPUTS))
dist = pd.read_csv(OUTPUTS / '106_dist_fix/dist_fixed.csv')[['i', 'j', 'd_asym_new']]
inds = sorted(set(dist.i) | set(dist.j))
ix = {k: c for c, k in enumerate(inds)}
NI = len(inds)
D = np.full((NI, NI), dist.d_asym_new.median())
for r in dist.itertuples():
    D[ix[r.i], ix[r.j]] = r.d_asym_new
n98 = pd.read_parquet(OUTPUTS / '98_yearly_tensors/n_by_year.parquet')
lnN = np.zeros((2025 - 2008, NI))
for r in n98.itertuples():
    if r.i in ix and 2007 <= r.year <= 2023:
        lnN[r.year + 1 - 2008, ix[r.i]] = np.log(max(r.N, 1))
lnN[lnN == 0] = np.log(1)

print('features...')
# S counts the origin industry too (full-history S, as in 120/125);
# the return candidate list never contains the origin (a switch cannot land there).
S_arr, held_list, order_list, explore_arr = [], [], [], []
proles_list, rl_order = [], []
for row, nsd, cco, i, j in zip(mv.prior.to_numpy(), mv.nxt_sd.to_numpy(),
                               mv.cur_co.to_numpy(), mv.i.to_numpy(), mv.j.to_numpy()):
    allinds, lastend, proles, rlast = set(), {}, set(), {}
    for p in (row if row is not None else []):
        allinds.add(p['ind'])
        if p['role'] is not None:
            proles.add(p['role'])
            if p['ed'] is not None and (p['role'] not in rlast or p['ed'] > rlast[p['role']]):
                rlast[p['role']] = p['ed']
        if p['co'] != cco and p['ed'] is not None and p['ed'] <= nsd:
            if p['ind'] not in lastend or p['ed'] > lastend[p['ind']]:
                lastend[p['ind']] = p['ed']
    S_arr.append(len(allinds | {i}))
    held_list.append(frozenset(ix[a] for a in allinds if a in ix))
    order_list.append([ix[k] for k, _ in sorted(lastend.items(), key=lambda t: t[1])
                       if k in ix and k != i])
    explore_arr.append(j not in allinds)
    proles_list.append(proles)
    rl_order.append([k for k, _ in sorted(rlast.items(), key=lambda t: t[1])])
mv['S'] = S_arr
mv['is_explore'] = explore_arr
mv = mv.reset_index(drop=True)

roles = sorted(set(mv.nxt_role.dropna()))
rx = {k: c for c, k in enumerate(roles)}

def fit_pnew(tr):
    g = tr.groupby('S').is_explore.agg(['mean', 'size'])
    g = g[(g.index >= 2) & (g.index <= 8) & (g['size'] >= 500)]
    b = np.polyfit(np.log(g.index), np.log(g['mean']), 1, w=np.sqrt(g['size']))
    return float(np.exp(b[1])), float(-b[0])

def fit_ab(tr_idx, nfit=40000):
    sel = rng.choice(tr_idx, size=min(nfit, len(tr_idx)), replace=False)
    oi = mv.i.iloc[sel].map(ix).to_numpy()
    oj = mv.j.iloc[sel].map(ix).to_numpy()
    oy = np.clip(mv.yr.iloc[sel].to_numpy() - 2008, 0, 16)
    hm = np.zeros((len(sel), NI), bool)
    for rr, si in enumerate(sel):
        for kk in held_list[si]:
            hm[rr, kk] = True
        hm[rr, oi[rr]] = True
    def nll(par):
        al, be = par
        U = al * lnN[oy] - be * D[oi]
        U[hm] = -np.inf
        m = U.max(axis=1, keepdims=True)
        lse = m[:, 0] + np.log(np.exp(U - m).sum(axis=1))
        return -(al * lnN[oy, oj] - be * D[oi, oj] - lse).sum()
    res = minimize(nll, [1.0, 12.0], method='Nelder-Mead')
    return float(res.x[0]), float(res.x[1])

def fit_w(tr_idx):
    ch, kk = [], []
    for si in tr_idx:
        o = order_list[si]
        if not mv.is_explore.iat[si] and o and mv.j.iat[si] in ix:
            ji = ix[mv.j.iat[si]]
            if ji in o:
                ch.append(ji == o[-1]); kk.append(max(len(o), 1))
    ch = np.array(ch); kk = np.array(kk, float)
    r = minimize_scalar(lambda w: -np.sum(ch * np.log(np.clip(w/(w+kk-1), 1e-9, 1)) +
                                          (1-ch) * np.log(np.clip(1-w/(w+kk-1), 1e-9, 1))),
                        bounds=(0.5, 12), method='bounded')
    return float(r.x)

years = list(range(2012, 2025))
rows, prows = [], []
for t in years:
    tr = mv[mv.yr < t]
    te_idx = mv.index[mv.yr == t].to_numpy()
    te_idx = rng.choice(te_idx, size=min(40000, len(te_idx)), replace=False)
    rho, gam = fit_pnew(tr)
    # the exploration kernel is fitted on exploration moves only (as in
    # 108); return moves have their true destination outside the never-held candidate set.
    al, be = fit_ab(mv.index[(mv.yr < t) & mv.is_explore].to_numpy())
    w = fit_w(mv.index[mv.yr < t].to_numpy())
    # role tables from train
    keep = float((tr.nxt_role == tr.cur_role)[tr.cur_role.notna() & tr.nxt_role.notna()].mean())
    RO = np.ones((NI, len(roles)))
    rc = tr[tr.nxt_role.notna()].groupby(['j', 'nxt_role']).size()
    for (jj, rr2), c in rc.items():
        if jj in ix:
            RO[ix[jj], rx[rr2]] += c
    # test: industry top-1
    hit = hit_size = hit_recent = 0; n = 0
    hit_role = n_role = 0
    yy = min(t - 2008, 16)
    for si in te_idx:
        i0, j0 = mv.i.iat[si], mv.j.iat[si]
        if i0 not in ix or j0 not in ix:
            continue
        ci = ix[i0]
        held = held_list[si]; o = order_list[si]
        S = max(mv.S.iat[si], 1)
        pn = min(1.0, rho * S ** (-gam))
        U = al * lnN[yy] - be * D[ci]
        mask = np.ones(NI, bool)
        for kk2 in held:
            mask[kk2] = False
        mask[ci] = False
        eu = np.exp(U - U[mask].max()) if mask.any() else np.ones(NI)
        eu[~mask] = 0
        pdist = pn * (eu / max(eu.sum(), 1e-12))
        if o:
            pr_recent = w / (w + len(o) - 1) if len(o) > 1 else 1.0
            share = np.zeros(NI)
            share[o[-1]] += pr_recent
            if len(o) > 1:
                for x in o[:-1]:
                    share[x] += (1 - pr_recent) / (len(o) - 1)
            pdist = pdist + (1 - pn) * share
        pred = int(np.argmax(pdist))
        hit += (pred == ix[j0]); n += 1
        szmask = mask.copy()
        hit_size += (int(np.argmax(np.where(szmask, lnN[yy], -np.inf))) == ix[j0])
        hit_recent += bool(o and o[-1] == ix[j0])
        # role
        cr, nr = mv.cur_role.iat[si], mv.nxt_role.iat[si]
        if pd.notna(cr) and pd.notna(nr) and nr != cr and nr in rx:
            cand = RO[ix[j0]].copy()
            for rr3 in list(proles_list[si]):
                if rr3 in rx:
                    cand[rx[rr3]] *= 3.0
            if cr in rx:
                cand[rx[cr]] = 0
            hit_role += (int(np.argmax(cand)) == rx[nr]); n_role += 1
    rows.append({'yr': t, 'n': n, 'top1': hit/n, 'size_top1': hit_size/n,
                 'recent_top1': hit_recent/n, 'role_top1': hit_role/max(n_role,1), 'n_role': n_role})
    prows.append({'yr': t, 'rho': rho, 'gamma': gam, 'alpha': al, 'beta': be, 'w': w, 'keep': keep})
    print(f"{t}: top1 {hit/n:.3f} (size {hit_size/n:.3f}, recent {hit_recent/n:.3f})  "
          f"role {hit_role/max(n_role,1):.3f}  | rho {rho:.3f} gam {gam:.3f} al {al:.2f} be {be:.1f} w {w:.2f}")

rdf = pd.DataFrame(rows); pdf = pd.DataFrame(prows)
rdf.to_csv(OUT / 'yearly.csv', index=False)
pdf.to_csv(OUT / 'params.csv', index=False)
print('\nparameter stability (walk-forward):')
print(pdf.set_index('yr').agg(['min', 'max', 'std']).round(3).to_string())
print('\npooled top1:', round(float((rdf.top1*rdf.n).sum()/rdf.n.sum()), 4))
