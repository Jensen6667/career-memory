# -*- coding: utf-8 -*-
"""108: canonical fits on the 107 extraction (20% persons, window 2008-2024,
fixed 147-frame distances): gated canonical clogit (person-clustered), ungated/base
variants, yearly ORs, decay bands +/- exposure control, recency, future-industry taste
control, wage direction, EPR kernel refits (rho,gamma,alpha,beta,w), role kernels.
Outputs: outputs/108_canonical_fits/{results.csv, yearly.csv, findings_108.md}"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import ROOT, OUTPUTS

import numpy as np
import pandas as pd

from utils.sample import TAG, DROP_UNEMP, SEED_OFFSET, tagged, moves20_path
from utils.blocked import blocked_sets, redraw

OUT = OUTPUTS / tagged('108_canonical_fits')
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.RandomState(0 + SEED_OFFSET)

print(f'loading... (sample tag {TAG!r}, drop unemployed {DROP_UNEMP})')
mv = pd.read_parquet(moves20_path(OUTPUTS))
_fp = OUTPUTS / f'107_canonical{TAG}' / 'person_ind_firsts.parquet'
# the 136 shards do not carry the firsts table (taste control is not part of experiment B)
firsts = pd.read_parquet(_fp) if _fp.exists() else pd.DataFrame(columns=['PERSON_ID', 'ind', 'first_sd'])
flows = pd.read_csv(OUTPUTS / f'107_canonical{TAG}' / 'flows_0824.csv')
dist = pd.read_csv(OUTPUTS / '106_dist_fix/dist_fixed.csv')[['i', 'j', 'd_asym_new']]
print('moves:', len(mv), 'persons:', mv.PERSON_ID.nunique())

# ---------------- per-move features from the prior list ----------------
print('deriving prior features...')
nxt_sd = mv.nxt_sd.to_numpy()
cur_co = mv.cur_co.to_numpy()
blk = blocked_sets(mv.PERSON_ID.to_numpy(), nxt_sd, mv.i.to_numpy())   # empty sets unless JOB_DROP_BLOCKED=1
feat_diffco, feat_gated, feat_lastend, feat_expo, feat_recent, feat_S, feat_allinds = \
    [], [], [], [], [], [], []
for row, nsd, cco, bset in zip(mv.prior.to_numpy(), nxt_sd, cur_co, blk):
    diffco, gated, lastend, expo, allinds = set(), set(), {}, {}, set()
    for p in (row if row is not None else []):
        ind, co, psd, ped = p['ind'], p['co'], p['sd'], p['ed']
        allinds.add(ind)
        end_eff = ped if ped is not None else nsd
        try:
            yrs = max((min(end_eff, nsd) - psd).days, 0) / 365.25
        except Exception:
            yrs = 0.0
        expo[ind] = expo.get(ind, 0.0) + yrs
        if co != cco:
            diffco.add(ind)
            if ped is not None and ped <= nsd:
                gated.add(ind)
                if ind not in lastend or ped > lastend[ind]:
                    lastend[ind] = ped
    for k in bset:                       # cannot be entered at this date, so not an industry to return to
        diffco.discard(k); gated.discard(k); lastend.pop(k, None)
    recent = max(lastend, key=lastend.get) if lastend else None
    feat_diffco.append(diffco); feat_gated.append(gated); feat_lastend.append(lastend)
    feat_expo.append(expo); feat_recent.append(recent)
    feat_S.append(len(allinds)); feat_allinds.append(allinds)
mv['S'] = feat_S
mv['is_explore'] = [j not in a for j, a in zip(mv.j, feat_allinds)]

# future-industry set for the taste control (first entry strictly after this move)
firsts_map = {}
for pid, sub in firsts.groupby('PERSON_ID', sort=False):
    firsts_map[pid] = dict(zip(sub.ind, sub.first_sd))
def future_inds(pid, nsd, allinds):
    fm = firsts_map.get(pid, {})
    return {k for k, v in fm.items() if v > nsd and k not in allinds}
mv['future'] = [future_inds(p, n, a) for p, n, a in zip(mv.PERSON_ID, nxt_sd, feat_allinds)]

# ---------------- menu construction ----------------
print('building menus...')
g = flows.merge(dist, on=['i', 'j'])
g = g[(g.i != g.j) & (g.F > 0) & (g.d_asym_new > 0)]
dest_by_i = {i: sub.j.to_numpy() for i, sub in g.groupby('i')}
dmap = {(r.i, r.j): r.d_asym_new for r in g.itertuples()}
dest_pop = g.groupby('j').F.sum().to_dict()

K = 9
rows = []
for idx, r in enumerate(mv.itertuples()):
    i, j = r.i, r.j
    if i not in dest_by_i or (i, j) not in dmap:
        continue
    pool = dest_by_i[i]
    pool = pool[(pool != i) & (pool != j)]
    if len(pool) < 3:
        continue
    alts = redraw(rng.choice(pool, size=min(K, len(pool)), replace=False), pool, blk[idx])
    gated, diffco, lastend, expo, recent, fut = (feat_gated[idx], feat_diffco[idx],
        feat_lastend[idx], feat_expo[idx], feat_recent[idx], r.future)
    for k, chosen in [(j, 1)] + [(a, 0) for a in alts]:
        d = dmap.get((i, k))
        if d is None:
            continue
        ya = (r.nxt_sd - lastend[k]).days / 365.25 if k in lastend else np.nan
        rows.append((idx, r.PERSON_ID, r.yr, chosen,
                     1 if k in gated else 0, 1 if k in diffco else 0,
                     np.log(d), np.log(dest_pop.get(k, 1) + 1),
                     ya, np.log1p(expo.get(k, 0.0)),
                     1 if k == recent else 0, 1 if k in fut else 0))
men = pd.DataFrame(rows, columns=['menu', 'person', 'yr', 'chosen', 'ret_g', 'ret_u',
                                  'ld', 'lpop', 'years_away', 'lexpo', 'is_recent', 'fut'])
men['ld_c'] = men.ld - men.ld.mean()
print('menu rows:', len(men), 'menus:', men.menu.nunique())
men.to_parquet(OUT / 'menus.parquet')

# ---------------- conditional logit with person-clustered SEs ----------------
def clogit(df, feats, cluster='person'):
    X = df[feats].to_numpy(float)
    y = df.chosen.to_numpy(float)
    grp = df.menu.to_numpy()
    ug, gi = np.unique(grp, return_inverse=True)
    th = np.zeros(X.shape[1])
    for _ in range(60):
        u = X @ th
        m = np.full(len(ug), -np.inf); np.maximum.at(m, gi, u)
        eu = np.exp(u - m[gi])
        den = np.bincount(gi, weights=eu, minlength=len(ug))
        P = eu / den[gi]
        gvec = X.T @ (y - P)
        XP = np.zeros((len(ug), X.shape[1]))
        for c in range(X.shape[1]):
            XP[:, c] = np.bincount(gi, weights=P * X[:, c], minlength=len(ug))
        H = -(X.T @ (P[:, None] * X) - XP.T @ XP) - 1e-6 * np.eye(X.shape[1])
        step = np.linalg.solve(H, gvec)
        ns = np.abs(step).max()
        if ns > 2.0:
            step *= 2.0 / ns
        th -= step
        if np.abs(step).max() < 1e-10:
            break
    u = X @ th
    m = np.full(len(ug), -np.inf); np.maximum.at(m, gi, u)
    eu = np.exp(u - m[gi]); den = np.bincount(gi, weights=eu, minlength=len(ug))
    P = eu / den[gi]
    sc_rows = X * (y - P)[:, None]
    cl = df[cluster].to_numpy()
    uc, ci = np.unique(cl, return_inverse=True)
    Sc = np.zeros((len(uc), X.shape[1]))
    for c in range(X.shape[1]):
        Sc[:, c] = np.bincount(ci, weights=sc_rows[:, c], minlength=len(uc))
    XP = np.zeros((len(ug), X.shape[1]))
    for c in range(X.shape[1]):
        XP[:, c] = np.bincount(gi, weights=P * X[:, c], minlength=len(ug))
    H = X.T @ (P[:, None] * X) - XP.T @ XP
    Hinv = np.linalg.inv(H)
    V = Hinv @ (Sc.T @ Sc) @ Hinv
    G = len(uc)
    V *= G / (G - 1)
    return th, np.sqrt(np.diag(V))

print('diagnostic crosstab chosen x ret_g:')
print(pd.crosstab(men.chosen, men.ret_g))
print('diagnostic crosstab chosen x ret_u:')
print(pd.crosstab(men.chosen, men.ret_u))

results = []
def report(tag, feats, df=None, focus=0):
    try:
        th, se = clogit(df if df is not None else men, feats)
    except Exception as e:
        print(f'{tag:28s} FAILED: {e}')
        return None
    for f, b, s in zip(feats, th, se):
        results.append({'model': tag, 'feat': f, 'coef': b, 'se': s, 'OR': np.exp(b),
                        'ci_lo': np.exp(b - 1.96 * s), 'ci_hi': np.exp(b + 1.96 * s)})
    fb, fs = th[focus], se[focus]
    print(f'{tag:28s} {feats[focus]:9s} OR={np.exp(fb):6.2f}  CI=[{np.exp(fb-1.96*fs):.2f},{np.exp(fb+1.96*fs):.2f}]')
    return th

print('\n=== clogit family (canonical window 2008-2024, 147 frame, fixed distances) ===')
report('canonical_gated', ['ret_g', 'ld_c', 'lpop'])
report('ungated', ['ret_u', 'ld_c', 'lpop'])

yearly = []
for yr, sub in men.groupby('yr'):
    try:
        th, se = clogit(sub, ['ret_g', 'ld_c', 'lpop'])
        yearly.append({'yr': yr, 'OR': np.exp(th[0]), 'se': se[0], 'menus': sub.menu.nunique()})
    except Exception as e:
        print('yearly', yr, 'FAILED:', e)
ydf = pd.DataFrame(yearly)
print('yearly OR range:', round(ydf.OR.min(), 2), '-', round(ydf.OR.max(), 2))
ydf.to_csv(OUT / 'yearly.csv', index=False)

# decay bands (+/- exposure control), recency, taste
men['b_0_2'] = ((men.years_away >= 0) & (men.years_away < 2)).astype(int) * men.ret_g
men['b_2_5'] = ((men.years_away >= 2) & (men.years_away < 5)).astype(int) * men.ret_g
men['b_5_10'] = ((men.years_away >= 5) & (men.years_away < 10)).astype(int) * men.ret_g
men['b_10p'] = (men.years_away >= 10).astype(int) * men.ret_g
men['ret_x_lexpo'] = men.ret_g * men.lexpo
report('decay_bands', ['b_0_2', 'b_2_5', 'b_5_10', 'b_10p', 'ld_c', 'lpop'])
report('decay_bands_expo', ['b_0_2', 'b_2_5', 'b_5_10', 'b_10p', 'ret_x_lexpo', 'ld_c', 'lpop'])
men['ret_recent'] = men.ret_g * men.is_recent
men['ret_older'] = men.ret_g * (1 - men.is_recent)
report('recency', ['ret_recent', 'ret_older', 'ld_c', 'lpop'])
report('taste_control', ['ret_u', 'fut', 'ld_c', 'lpop'], focus=0)

pd.DataFrame(results).to_csv(OUT / 'results.csv', index=False)

# ---------------- EPR kernel refits ----------------
print('\n=== EPR kernels ===')
pn = pd.read_csv(OUTPUTS / '97_full_aggregates/pnew_by_S_exact.csv')
pnA = pn[pn.S.between(2, 8)].copy()
wls = np.polyfit(np.log(pnA.S), np.log(pnA.defA_pnew), 1, w=np.sqrt(pnA.defA_n))
print(f'full-population exploration law: P_new = {np.exp(wls[1]):.3f} * S^({wls[0]:.3f})')

exp_mv = mv[mv.is_explore & mv.i.isin(dest_by_i)].sample(200000, random_state=2)
n98 = pd.read_parquet(OUTPUTS / '98_yearly_tensors/n_by_year.parquet')
Nmap = {(r.year, r.i): r.N for r in n98.itertuples()}
inds = sorted(dest_pop)
ind_ix = {k: c for c, k in enumerate(inds)}
D = np.zeros((len(inds), len(inds)))
for (a, b), d in dmap.items():
    if a in ind_ix and b in ind_ix:
        D[ind_ix[a], ind_ix[b]] = d
lnN = np.zeros((2025 - 2007, len(inds)))
for yy in range(2008, 2025):
    for k, c in ind_ix.items():
        lnN[yy - 2008, c] = np.log(max(Nmap.get((yy - 1, k), 1), 1))
ok = exp_mv[exp_mv.j.isin(ind_ix)]
oi = ok.i.map(ind_ix).to_numpy(); oj = ok.j.map(ind_ix).to_numpy()
oy = np.clip(ok.yr.to_numpy() - 2008, 0, 16)
held_mask = np.zeros((len(ok), len(inds)), bool)
held_sets = [feat_allinds[ii] for ii in ok.index]
for rr, a in enumerate(held_sets):
    for kk in a:
        if kk in ind_ix:
            held_mask[rr, ind_ix[kk]] = True
held_mask[np.arange(len(ok)), oi] = True
def nll_ab(par):
    al, be = par
    U = al * lnN[oy] - be * D[oi]
    U[held_mask] = -np.inf
    m = U.max(axis=1, keepdims=True)
    lse = (m[:, 0] + np.log(np.exp(U - m).sum(axis=1)))
    return -(al * lnN[oy, oj] - be * D[oi, oj] - lse).sum()
from scipy.optimize import minimize
res = minimize(nll_ab, [1.0, 10.0], method='Nelder-Mead')
print(f'exploration kernel (fixed distances): alpha={res.x[0]:.3f}  beta={res.x[1]:.2f}')

ret_mv = [(feat_recent[ii] == j, max(len(feat_gated[ii]), 1))
          for ii, j in zip(mv.index[~mv.is_explore], mv.j[~mv.is_explore])
          if feat_gated[ii]]
ch = np.array([c for c, _ in ret_mv]); kk = np.array([k for _, k in ret_mv], float)
def nll_w(w):
    p = np.clip(w / (w + kk - 1), 1e-9, 1 - 1e-9)
    return -(ch * np.log(p) + (1 - ch) * np.log(1 - p)).sum()
from scipy.optimize import minimize_scalar
rw = minimize_scalar(nll_w, bounds=(0.5, 10), method='bounded')
print(f'return recency weight: w={rw.x:.2f}  (share most-recent={ch.mean():.3f})')

# ---------------- role kernels ----------------
print('\n=== role kernels ===')
rmv = mv[(mv.cur_role.notna()) & (mv.nxt_role.notna()) & (mv.cur_role != mv.nxt_role)].copy()
if DROP_UNEMP:
    rmv = rmv[(rmv.cur_role != 'unemployed') & (rmv.nxt_role != 'unemployed')].copy()
prior_roles = []
for row in rmv.prior:
    prior_roles.append({p['role'] for p in (row if row is not None else [])
                        if p['role'] is not None and not (DROP_UNEMP and p['role'] == 'unemployed')})
rmv['R'] = [len(s) for s in prior_roles]
rmv['role_explore'] = [nr not in s for nr, s in zip(rmv.nxt_role, prior_roles)]
pr = rmv[rmv.R.between(1, 10)].groupby('R').role_explore.agg(['mean', 'size'])
prf = pr[(pr.index >= 1) & (pr.index <= 4)]
rk = np.polyfit(np.log(prf.index), np.log(prf['mean']), 1, w=np.sqrt(prf['size']))
print('role P_new by R:', {int(k): round(v, 3) for k, v in pr['mean'].items()})
print(f'role exploration law (R in 1-4): P_new = {np.exp(rk[1]):.3f} * R^({rk[0]:.3f})')

with open(OUT / 'findings_108.md', 'w', encoding='utf-8') as f:
    f.write('# 108 canonical refit family - see results.csv / yearly.csv; console log in processing_log\n')
print('\nDONE ->', OUT)
