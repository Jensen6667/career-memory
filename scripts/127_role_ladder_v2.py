# -*- coding: utf-8 -*-
"""127: role ladder kernel:
  (1) potential built from pre-2020 role flows only, so that 2020-24 is a held-out test;
  (2) eta/mu fitted on all pre-2020 role-changing moves per career stage
      by Newton, with person-clustered SEs;
  (3) top-1 on 2020-24 role changers also scored with the stage-specific eta.
Utility among roles other than the current one: ln N(r', j) + eta*s(r') + mu*1[r' held].
Outputs: outputs/127_role_ladder_v2/{potential.csv, coefs.csv, top1.csv}"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import OUTPUTS

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from utils.sample import TAG, DROP_UNEMP, tagged, moves20_path

OUT = OUTPUTS / tagged('127_role_ladder_v2')
OUT.mkdir(parents=True, exist_ok=True)
STAGES = [('0-2', 0, 2), ('3-5', 3, 5), ('6+', 6, 10**9)]


def potential(flows, roles):
    """SpringRank-lite WLS: s_b - s_a ~ log(F_ab/F_ba), weights F_ab+F_ba, sum(s)=0
    (the minimum-norm lstsq solution is the sum-zero one)."""
    rx = {r: k for k, r in enumerate(roles)}
    F = {(a, b): n for a, b, n in flows[['cur_role', 'nxt_role', 'n']].itertuples(index=False)
         if a in rx and b in rx}
    A, y, w = [], [], []
    for (a, b), n in F.items():
        if a < b and (b, a) in F:
            row = np.zeros(len(roles)); row[rx[b]] = 1; row[rx[a]] = -1
            A.append(row); y.append(np.log(n / F[(b, a)])); w.append(n + F[(b, a)])
    A, y, w = np.array(A), np.array(y), np.sqrt(np.array(w, float))
    s = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
    return dict(zip(roles, s - s.mean()))


fy = pd.read_csv(OUTPUTS / '102_role/role_flows_yearly.csv')
v4 = pd.read_csv(OUTPUTS / '102_role/v4_hierarchy.csv')
roles_ex = sorted(r for r in v4.role if r != 'unemployed')
# check: the all-years potential reproduces the archived one
pot_all = potential(fy.groupby(['cur_role', 'nxt_role'], as_index=False).n.sum(), roles_ex)
ref = dict(zip(v4.role, v4.potential_exUnemp))
dev = max(abs(pot_all[r] - ref[r]) for r in roles_ex)
print(f'all-years potential vs archived potential_exUnemp: max |diff| = {dev:.4f}')
pre = fy[fy.yr < 2020].groupby(['cur_role', 'nxt_role'], as_index=False).n.sum()
pot_pre = potential(pre, roles_ex)
pot = pd.DataFrame({'role': roles_ex, 'potential_pre2020': [pot_pre[r] for r in roles_ex],
                    'potential_allyears': [pot_all[r] for r in roles_ex]})
print('Spearman(pre-2020, all-years) =', round(spearmanr(pot.potential_pre2020, pot.potential_allyears)[0], 4))
print(pot.sort_values('potential_pre2020', ascending=False).round(3).to_string(index=False))
pot.to_csv(OUT / 'potential.csv', index=False)

print('\nloading role-changing switches...')
print(f'  sample tag {TAG!r}, drop unemployed {DROP_UNEMP}')
mv = pd.read_parquet(moves20_path(OUTPUTS),
                     columns=['PERSON_ID', 'j', 'cur_role', 'nxt_role', 'yr', 'prior'])
mv = mv[mv.cur_role.notna() & mv.nxt_role.notna() & (mv.cur_role != mv.nxt_role)].copy()
if DROP_UNEMP:   # experiment B variant: 'unemployed' records removed from origin, destination and history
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
print('role-changing moves:', len(mv), ' pre-2020:', int((mv.yr < 2020).sum()))

inds = sorted(set(mv.j))
jx = {k: c for c, k in enumerate(inds)}
tr = mv[mv.yr < 2020]
RO = np.ones((len(inds), NR))
for (jj, r2), c in tr.groupby(['j', 'nxt_role']).size().items():
    RO[jx[jj], rx[r2]] += c
lnRO = np.log(RO)


def build(idx):
    J = mv.j.iloc[idx].map(jx).to_numpy()
    Y = mv.nxt_role.iloc[idx].map(rx).to_numpy()
    C = mv.cur_role.iloc[idx].map(rx).to_numpy()
    H = np.zeros((len(idx), NR))
    for r_, ii in enumerate(idx):
        for x in prior_roles[ii]:
            if x in rx:
                H[r_, rx[x]] = 1.0
    P = mv.PERSON_ID.iloc[idx].to_numpy()
    return J, Y, C, H, P


def fit_newton(J, Y, C, H, P, use_eta=True, use_mu=True):
    """MLE of (eta, mu) with analytic score/Hessian; person-clustered sandwich SE."""
    n = len(J)
    base = lnRO[J].copy()
    base[np.arange(n), C] = -np.inf
    X = np.stack([np.broadcast_to(S_vec, (n, NR)), H], axis=2)   # n x NR x 2
    use = np.array([use_eta, use_mu])
    th = np.zeros(2)
    for _ in range(50):
        U = base + th[0] * S_vec[None, :] + th[1] * H
        m = U.max(axis=1, keepdims=True)
        Pm = np.exp(U - m); Pm /= Pm.sum(axis=1, keepdims=True)
        xbar = np.einsum('nr,nrk->nk', Pm, X)
        score = X[np.arange(n), Y] - xbar                    # n x 2
        g = score.sum(axis=0) * use
        Hm = -(np.einsum('nr,nrk,nrl->kl', Pm, X, X) - xbar.T @ xbar)
        Hm = Hm * np.outer(use, use) - np.diag(~use * 1.0) - 1e-9 * np.eye(2)
        step = np.linalg.solve(Hm, g)
        if np.abs(step).max() > 1.0:
            step *= 1.0 / np.abs(step).max()
        th -= step
        if np.abs(step).max() < 1e-9:
            break
    ll = float(np.log(Pm[np.arange(n), Y]).sum())
    uc, ci = np.unique(P, return_inverse=True)
    Sc = np.zeros((len(uc), 2))
    for k in range(2):
        Sc[:, k] = np.bincount(ci, weights=score[:, k], minlength=len(uc))
    Hobs = (np.einsum('nr,nrk,nrl->kl', Pm, X, X) - xbar.T @ xbar) * np.outer(use, use) + np.diag(~use * 1.0)
    Hinv = np.linalg.inv(Hobs)
    V = Hinv @ (Sc.T @ Sc) @ Hinv * len(uc) / (len(uc) - 1)
    se = np.sqrt(np.diag(V)) * use
    return th * use, se, ll, len(uc)


coefs = []
def fit_report(tag, idx, **kw):
    J, Y, C, H, P = build(idx)
    th, se, ll, G = fit_newton(J, Y, C, H, P, **kw)
    coefs.append({'fit': tag, 'n_moves': len(idx), 'n_persons': G, 'loglik': ll,
                  'eta': th[0], 'eta_se': se[0], 'mu': th[1], 'mu_se': se[1]})
    print(f'  {tag:8s} n={len(idx):8d}  eta={th[0]:+.3f} (se {se[0]:.3f})  mu={th[1]:.3f} (se {se[1]:.3f})')
    return th

print('\nMLE on pre-2020 role changers (all moves, person-clustered SE):')
tr_idx = mv.index[mv.yr < 2020].to_numpy()
eta_pool, mu_pool = fit_report('pooled', tr_idx)
eta_stage = {}
for name, lo, hi in STAGES:
    si = mv.index[(mv.yr < 2020) & (mv.stage >= lo) & (mv.stage <= hi)].to_numpy()
    eta_stage[name] = fit_report(name, si)[0]
pd.DataFrame(coefs).to_csv(OUT / 'coefs.csv', index=False)

print('\ntop-1 on ALL 2020-24 role changers (candidate set excludes the current role):')
te_idx = mv.index[mv.yr >= 2020].to_numpy()
J, Y, C, H, P = build(te_idx)
st = mv.stage.iloc[te_idx].to_numpy()
eta_vec = np.select([st <= 2, st <= 5], [eta_stage['0-2'], eta_stage['3-5']], eta_stage['6+'])
variants = [('occupancy only', 0.0, 0.0),
            ('+ ladder (pooled eta)', eta_pool, 0.0),
            ('+ ladder (stage eta)', eta_vec, 0.0),
            ('+ memory (mu)', 0.0, mu_pool),
            ('full (pooled eta + mu)', eta_pool, mu_pool),
            ('full (stage eta + mu)', eta_vec, mu_pool)]
rows = []
for name, e_, m_ in variants:
    e_ = np.asarray(e_, float).reshape(-1, 1) if np.ndim(e_) else e_
    U = lnRO[J] + e_ * S_vec[None, :] + m_ * H
    U[np.arange(len(J)), C] = -np.inf
    hit = (U.argmax(axis=1) == Y)
    rec = {'variant': name, 'top1': float(hit.mean()), 'n': len(J)}
    for sname, lo, hi in STAGES:
        msk = (st >= lo) & (st <= hi)
        rec[f'top1_{sname}'] = float(hit[msk].mean())
    rows.append(rec)
    print(f'  {name:24s} top-1 = {rec["top1"]:.4f}   by stage: ' +
          '  '.join(f'{s}: {rec[f"top1_{s}"]:.4f}' for s, _, _ in STAGES))
pd.DataFrame(rows).to_csv(OUT / 'top1.csv', index=False)
print('\nDONE ->', OUT)
