# -*- coding: utf-8 -*-
"""167: is the memory kernel the same for every industry a worker has held?
The ratio form  K = k * ((1+T)/(1+tau))^d  is refitted on the menus of 147 with the prefactor k
(model A) and then also the exponent d (model B) free for each previously held industry, i.e.
by the industry the worker could return to. Size and skill distance are common controls.
Model A0 is model A with the exponent held at the pooled value instead of being
estimated with the prefactors: the kernel of the text with only the prefactor free (columns k_A0).
Conditional logit by Newton steps on sparse matrices (150 / 297 parameters).
An industry is reported when it was chosen as a return at least MIN_RET times.
Outputs: outputs/167_kernel_by_industry/{by_industry.csv, summary.csv}"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import OUTPUTS

import numpy as np
import pandas as pd
import scipy.sparse as sp

OUT = OUTPUTS / '167_kernel_by_industry'
OUT.mkdir(parents=True, exist_ok=True)
MIN_RET = 300

men = pd.read_parquet(OUTPUTS / '147_kernel_empirical/menus.parquet',
                      columns=['menu', 'k', 'chosen', 'ret', 'ld_c', 'lpop', 'years_away', 'years_spent'])
assert men.menu.is_monotonic_increasing
N = len(men)
gi = pd.factorize(men.menu)[0]
start = np.flatnonzero(np.r_[True, gi[1:] != gi[:-1]])
G = len(start)
ch = np.flatnonzero(men.chosen.to_numpy() == 1)
has = men.ret.to_numpy() == 1
x = np.where(has, np.log1p(np.nan_to_num(men.years_spent.to_numpy())) - np.log1p(np.nan_to_num(men.years_away.to_numpy())), 0.0)
inds = np.array(sorted(men.k.unique()))
ki = pd.Categorical(men.k, categories=inds).codes
S = sp.csr_matrix((np.ones(N), (gi, np.arange(N))), shape=(G, N))
rows_h = np.flatnonzero(has)
ctl = sp.csr_matrix(men[['ld_c', 'lpop']].to_numpy(float))
ret_ind = sp.csr_matrix((np.ones(len(rows_h)), (rows_h, ki[rows_h])), shape=(N, len(inds)))
x_ind = sp.csr_matrix((x[rows_h], (rows_h, ki[rows_h])), shape=(N, len(inds)))
x_all = sp.csr_matrix(x[:, None])
ret_all = sp.csr_matrix(has.astype(float)[:, None])


def fit(X, th0=None, off=None):
    """off: a term of the utility with its coefficient held fixed (for model A0)."""
    X = X.tocsr(); p = X.shape[1]
    th = np.zeros(p) if th0 is None else th0.copy()
    Xc = np.asarray(X[ch].sum(0)).ravel()

    def ev(th, need_h=True):
        u = X @ th
        if off is not None:
            u = u + off
        u = u - np.maximum.reduceat(u, start)[gi]
        eu = np.exp(u); den = np.add.reduceat(eu, start)
        ll = float((u[ch] - np.log(den)).sum())
        if not need_h:
            return ll, None, None
        P = eu / den[gi]
        PX = sp.diags(P) @ X
        XP = (S @ PX).tocsr()
        g = Xc - np.asarray(XP.sum(0)).ravel()
        H = (X.T @ PX - XP.T @ XP).toarray() + 1e-8 * np.eye(p)
        return ll, g, H

    ll, g, H = ev(th)
    for it in range(60):
        step = np.linalg.solve(H, g)
        t = 1.0
        while True:
            ll2 = ev(th + t * step, False)[0]
            if np.isfinite(ll2) and ll2 >= ll - 1e-9:
                break
            t /= 2
            if t < 1e-8:
                break
        th = th + t * step
        ll, g, H = ev(th)
        if np.abs(t * step).max() < 1e-6:
            break
    return th, np.sqrt(np.diag(np.linalg.inv(H))), ll


n_ret = pd.Series(ki[ch][has[ch]]).value_counts().reindex(range(len(inds))).fillna(0).astype(int).to_numpy()
n_held = np.bincount(ki[has], minlength=len(inds))
th0, se0, ll0 = fit(sp.hstack([ctl, ret_all, x_all]))
print(f'common kernel: k = {np.exp(th0[2]):.2f}, d = {th0[3]:.3f}, loglik/switch = {ll0 / G:.5f}', flush=True)
thA, seA, llA = fit(sp.hstack([ctl, x_all, ret_ind]), np.r_[th0[:2], th0[3], np.full(len(inds), th0[2])])
print(f'A, prefactor by industry: common d = {thA[2]:.3f}, loglik/switch = {llA / G:.5f}, LR chi2 = {2 * (llA - ll0):,.0f} on {len(inds) - 1} df', flush=True)
thB, seB, llB = fit(sp.hstack([ctl, ret_ind, x_ind]), np.r_[thA[:2], thA[3:], np.full(len(inds), thA[2])])
print(f'B, prefactor and exponent by industry: loglik/switch = {llB / G:.5f}, LR chi2 vs A = {2 * (llB - llA):,.0f} on {len(inds)} df', flush=True)

d = pd.DataFrame({'industry': inds, 'held_options': n_held, 'chosen_returns': n_ret,
                  'k_A': np.exp(thA[3:]), 'logk_se_A': seA[3:],
                  'k_B': np.exp(thB[2:2 + len(inds)]), 'd_B': thB[2 + len(inds):], 'd_se_B': seB[2 + len(inds):]})
d['return_rate_when_held'] = d.chosen_returns / d.held_options
# A0: prefactor by industry with the exponent held at the pooled value, i.e. the kernel
# of the text with only kappa free. In model A the common exponent is estimated together with the
# prefactors and comes out lower, so k_A is not on the scale of the text's kernel.
thF, seF, llF = fit(sp.hstack([ctl, ret_ind]), np.r_[thA[:2], thA[3:]], off=th0[3] * x)
print(f'A0, prefactor by industry, exponent held at {th0[3]:.4f}: loglik/switch = {llF / G:.5f}, LR chi2 of A against A0 = {2 * (llA - llF):,.0f} on 1 df; '
      f'common d in A = {thA[2]:.4f} (se {seA[2]:.4f})', flush=True)
d['k_A0'] = np.exp(thF[2:]); d['logk_se_A0'] = seF[2:]
r = d[d.chosen_returns >= MIN_RET].sort_values('k_A', ascending=False).reset_index(drop=True)
d.to_csv(OUT / 'by_industry.csv', index=False)
w = 1 / r.logk_se_A ** 2
summ = pd.DataFrame([{'industries_reported': len(r), 'common_k': np.exp(th0[2]), 'common_d': th0[3],
                      'k_min': r.k_A.min(), 'k_p10': r.k_A.quantile(.1), 'k_median': r.k_A.median(), 'k_p90': r.k_A.quantile(.9), 'k_max': r.k_A.max(),
                      'd_min': r.d_B.min(), 'd_p10': r.d_B.quantile(.1), 'd_median': r.d_B.median(), 'd_p90': r.d_B.quantile(.9), 'd_max': r.d_B.max(),
                      'corr_logk_d': np.corrcoef(np.log(r.k_A), r.d_B)[0, 1],
                      'loglik_common': ll0 / G, 'loglik_A': llA / G, 'loglik_B': llB / G,
                      'common_d_A': thA[2], 'common_d_A_se': seA[2], 'loglik_A0': llF / G,
                      'k0_min': r.k_A0.min(), 'k0_p10': r.k_A0.quantile(.1), 'k0_median': r.k_A0.median(), 'k0_p90': r.k_A0.quantile(.9), 'k0_max': r.k_A0.max(),
                      'median_k0_over_k': (r.k_A0 / r.k_A).median(), 'min_k0_over_k': (r.k_A0 / r.k_A).min(), 'max_k0_over_k': (r.k_A0 / r.k_A).max(),
                      'spearman_k0_k': r.k_A0.corr(r.k_A, method='spearman')}])
summ.to_csv(OUT / 'summary.csv', index=False)
print(summ.T.to_string(header=False, float_format=lambda v: f'{v:.4f}'))
show = ['industry', 'chosen_returns', 'k_A', 'd_B', 'd_se_B']
print('\nstrongest pull (prefactor k, common exponent):'); print(r.head(15)[show].to_string(index=False, float_format=lambda v: f'{v:.2f}'))
print('\nweakest pull:'); print(r.tail(15)[show].to_string(index=False, float_format=lambda v: f'{v:.2f}'))
print('\nDONE ->', OUT)
