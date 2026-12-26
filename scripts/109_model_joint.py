# -*- coding: utf-8 -*-
"""109: career-simulator components: role-clock reconciliation,
role kernels (keep-rate, role-EPR, role|industry destination), wage-direction
re-estimate, LOO gate refit, and the joint next-state evaluation (2020-24).
Inputs: 107 extraction + 108 menus + 106 distances + industry wages.
Outputs: outputs/109_model_joint/*.csv"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import ROOT, OUTPUTS

import numpy as np
import pandas as pd

OUT = OUTPUTS / '109_model_joint'
OUT.mkdir(parents=True, exist_ok=True)

print('loading...')
mv = pd.read_parquet(OUTPUTS / '107_canonical/moves20.parquet')
dist = pd.read_csv(OUTPUTS / '106_dist_fix/dist_fixed.csv')[['i', 'j', 'd_asym_new']]
wage = pd.read_csv(ROOT / 'slides/data/industry_wage_yearly.csv')

# ---------- one pass over prior lists: industry + role features ----------
print('features...')
is_ret_gated, is_explore, prior_roles, role_lastend, recent_role = [], [], [], [], []
for row, nsd, cco, j, cr in zip(mv.prior.to_numpy(), mv.nxt_sd.to_numpy(),
                                mv.cur_co.to_numpy(), mv.j.to_numpy(), mv.cur_role.to_numpy()):
    gated, allinds, proles, rlast = set(), set(), set(), {}
    for p in (row if row is not None else []):
        allinds.add(p['ind'])
        if p['role'] is not None:
            proles.add(p['role'])
            if p['ed'] is not None and (p['role'] not in rlast or p['ed'] > rlast[p['role']]):
                rlast[p['role']] = p['ed']
        if p['co'] != cco and p['ed'] is not None and p['ed'] <= nsd:
            gated.add(p['ind'])
    is_ret_gated.append(j in gated)
    is_explore.append(j not in allinds)
    prior_roles.append(proles)
    role_lastend.append(rlast)
    recent_role.append(max(rlast, key=rlast.get) if rlast else None)
mv['ret_g'] = is_ret_gated
mv['is_explore'] = is_explore
mv['R_prior'] = [len(s) for s in prior_roles]
mv['R_incl'] = [len(s | ({c} if c is not None else set())) for s, c in zip(prior_roles, mv.cur_role)]

# ---------- A) role-clock reconciliation ----------
print('\n=== A) role clock reconciliation ===')
rm = mv[(mv.cur_role.notna()) & (mv.nxt_role.notna()) & (mv.cur_role != mv.nxt_role)].copy()
ridx = rm.index
rm['new_role'] = [mv.nxt_role[ii] not in prior_roles[ii] and mv.nxt_role[ii] != mv.cur_role[ii]
                  for ii in ridx]
for clock in ('R_prior', 'R_incl'):
    tab = rm.groupby(clock).new_role.agg(['mean', 'size'])
    lo, hi = (1, 4) if clock == 'R_prior' else (2, 5)
    sub = tab[(tab.index >= lo) & (tab.index <= hi)]
    fit = np.polyfit(np.log(sub.index), np.log(sub['mean']), 1, w=np.sqrt(sub['size']))
    print(f'{clock}: P_new = {np.exp(fit[1]):.3f} * R^({fit[0]:.3f})   '
          f'curve: {dict((int(k), round(v, 3)) for k, v in tab["mean"].head(8).items())}')
    if clock == 'R_incl':
        pd.DataFrame({'R': tab.index, 'p_new': tab['mean'], 'n': tab['size']}
                     ).to_csv(OUT / 'role_pnew_canonical.csv', index=False)

# ---------- B) role kernels ----------
print('\n=== B) role kernels ===')
keep = float((mv.nxt_role == mv.cur_role)[mv.cur_role.notna() & mv.nxt_role.notna()].mean())
print(f'role keep-rate at industry switches: {keep:.3f}')
ret_rows = [(recent_role[ii] == mv.nxt_role[ii], max(len(role_lastend[ii]), 1))
            for ii in ridx if (not rm.new_role[ii]) and role_lastend[ii]]
ch = np.array([c for c, _ in ret_rows]); kk = np.array([k for _, k in ret_rows], float)
from scipy.optimize import minimize_scalar
nw = minimize_scalar(lambda w: -np.sum(ch * np.log(np.clip(w / (w + kk - 1), 1e-9, 1)) +
                                       (1 - ch) * np.log(np.clip(1 - w / (w + kk - 1), 1e-9, 1))),
                     bounds=(0.5, 12), method='bounded')
print(f'role recency weight w_r={nw.x:.2f} (share most-recent={ch.mean():.3f})')
Nrj = mv.groupby(['nxt_role', 'j']).size().rename('N').reset_index()
Nrj.to_csv(OUT / 'role_by_industry.csv', index=False)
print(f'role-within-industry table: {len(Nrj)} cells')

# ---------- C) wage direction ----------
print('\n=== C) wage direction (returns vs fresh) ===')
wc = wage.groupby('industry').wage.mean()
lw = np.log(wc)
mv['dlw'] = mv.j.map(lw) - mv.i.map(lw)
mv2 = mv.merge(dist, on=['i', 'j'], how='left')
ok = mv2[mv2.dlw.notna() & (mv2.ret_g | mv2.is_explore)]
d_r = ok.loc[ok.ret_g, 'dlw'].mean(); d_f = ok.loc[ok.is_explore, 'dlw'].mean()
print(f'mean dlogw: returns {d_r:+.4f}  fresh {d_f:+.4f}  gap {100*(d_r-d_f):+.2f}pp')
ok = ok[ok.d_asym_new.notna()].copy()
ok['ter'] = pd.qcut(ok.d_asym_new, 3, labels=['near', 'mid', 'far'])
ter = ok.groupby(['ter', 'ret_g'], observed=True).dlw.mean().unstack()
ter['gap_pp'] = 100 * (ter[True] - ter[False])
print(ter.round(4).to_string())
ter.to_csv(OUT / 'wage_direction.csv')

# ---------- D) LOO gate ----------
print('\n=== D) leave-one-industry-out (canonical spec) ===')
men = pd.read_parquet(OUTPUTS / '108_canonical_fits/menus.parquet')
menu_i = mv.i.to_dict(); menu_j = mv.j.to_dict()
men['oi'] = men.menu.map(menu_i); men['oj'] = men.menu.map(menu_j)
def clogit_or(df):
    X = df[['ret_g', 'ld_c', 'lpop']].to_numpy(float)
    y = df.chosen.to_numpy(float); grp = df.menu.to_numpy()
    ug, gi = np.unique(grp, return_inverse=True)
    th = np.zeros(3)
    for _ in range(60):
        u = X @ th
        m = np.full(len(ug), -np.inf); np.maximum.at(m, gi, u)
        eu = np.exp(u - m[gi]); den = np.bincount(gi, weights=eu, minlength=len(ug))
        P = eu / den[gi]
        gvec = X.T @ (y - P)
        XP = np.zeros((len(ug), 3))
        for c in range(3):
            XP[:, c] = np.bincount(gi, weights=P * X[:, c], minlength=len(ug))
        H = -(X.T @ (P[:, None] * X) - XP.T @ XP) - 1e-6 * np.eye(3)
        step = np.linalg.solve(H, gvec)
        ns = np.abs(step).max()
        if ns > 2.0:
            step *= 2.0 / ns
        th -= step
        if np.abs(step).max() < 1e-10:
            break
    return np.exp(th[0])
top10 = mv.groupby('i').size().nlargest(10).index
loo = []
for ind in top10:
    sub = men[(men.oi != ind) & (men.oj != ind)]
    loo.append({'left_out': ind, 'OR': clogit_or(sub)})
ldf = pd.DataFrame(loo)
print(ldf.round(2).to_string(index=False))
print(f'LOO range: {ldf.OR.min():.2f} - {ldf.OR.max():.2f}')
ldf.to_csv(OUT / 'loo.csv', index=False)

# ---------- E) joint next-state evaluation (2020-24 moves) ----------
print('\n=== E) joint next-state eval (moves with nxt year 2020-24) ===')
test = mv[(mv.yr >= 2020) & mv.cur_role.notna() & mv.nxt_role.notna()]
roles = sorted(set(mv.nxt_role.dropna()) | set(mv.cur_role.dropna()))
marg = mv.nxt_role.value_counts(normalize=True)
Nrj_map = Nrj.set_index(['j', 'nxt_role']).N
chg = test[test.nxt_role != test.cur_role]
hits_model, hits_marg = 0, 0
for ii, j, cr in zip(chg.index, chg.j, chg.cur_role):
    proles = prior_roles[ii]
    cand = {}
    for r in roles:
        if r == cr:
            continue
        base = Nrj_map.get((j, r), 0.1)
        cand[r] = base * (3.0 if r in proles else 1.0)
    pred = max(cand, key=cand.get)
    hits_model += (pred == mv.nxt_role[ii])
    marg_pred = next(r for r in marg.index if r != cr)
    hits_marg += (marg_pred == mv.nxt_role[ii])
n = len(chg)
print(f'role-changers (test): {n};  role top-1  model {hits_model/n:.3f}  vs marginal {hits_marg/n:.3f}')
print(f'keep-rate calibration: predicted {keep:.3f} vs test actual '
      f'{float((test.nxt_role == test.cur_role).mean()):.3f}')
wage_sign = test[test.dlw.notna() & test.ret_g]
print(f'wage read-off: among test returns, share moving DOWN the wage ladder: '
      f'{float((wage_sign.dlw < 0).mean()):.3f}')
print('\nDONE -> outputs/109_model_joint/')
