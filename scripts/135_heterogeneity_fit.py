# -*- coding: utf-8 -*-
"""135b: fit the exploration law within each subgroup (binomial MLE, S in [2,8]) from the
counts produced by 135_heterogeneity.sql. Reports rho, gamma with standard errors (observed
information), the group's switch count, and P_new at S = 2, 4, 8. Groups with fewer than
MIN_N switches in the fit range are skipped. Also the fixed-population curve.
Outputs: outputs/135_heterogeneity/{gamma_by_group.csv, pnew_curves_by_group.csv}"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import OUTPUTS

import numpy as np
import pandas as pd
from scipy.optimize import minimize

OUT = OUTPUTS / os.environ.get('JOB_HET_DIR', '135_heterogeneity')
MIN_N = 50000


def fit_power(S, n, k):
    def nll(t):
        p = np.clip(t[0] * S ** (-t[1]), 1e-6, 1 - 1e-6)
        return -(k * np.log(p) + (n - k) * np.log(1 - p)).sum()
    r = minimize(nll, [0.95, 0.25], method='Nelder-Mead', options={'xatol': 1e-9, 'fatol': 1e-9, 'maxiter': 4000})
    # standard errors from a numerical Hessian of the negative log-likelihood
    h = 1e-4; t = r.x; H = np.zeros((2, 2))
    for a in range(2):
        for b in range(2):
            ta = t.copy(); ta[a] += h; ta[b] += h
            tb = t.copy(); tb[a] += h; tb[b] -= h
            tc = t.copy(); tc[a] -= h; tc[b] += h
            td = t.copy(); td[a] -= h; td[b] -= h
            H[a, b] = (nll(ta) - nll(tb) - nll(tc) + nll(td)) / (4 * h * h)
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return r.x, se


d = pd.concat([pd.read_csv(OUT / 'pnew_by_group.csv'), pd.read_csv(OUT / 'pnew_fixed_population.csv')])
d['p_new'] = d.n_new / d.n
rows = []
for (gv, g), t in d.groupby(['group_var', 'grp'], sort=False):
    f = t[t.S.between(2, 8)]
    if f.n.sum() < MIN_N:
        continue
    (rho, gam), (se_r, se_g) = fit_power(f.S.to_numpy(float), f.n.to_numpy(float), f.n_new.to_numpy(float))
    p = {s: float(t.loc[t.S == s, 'p_new'].iloc[0]) if (t.S == s).any() else np.nan for s in (2, 4, 8)}
    rows.append({'group_var': gv, 'group': g, 'n_switches_S2_8': int(f.n.sum()), 'rho': rho, 'gamma': gam,
                 'gamma_se': se_g, 'gamma_lo': gam - 1.96 * se_g, 'gamma_hi': gam + 1.96 * se_g,
                 'p_new_S2': p[2], 'p_new_S4': p[4], 'p_new_S8': p[8]})
res = pd.DataFrame(rows)
res.to_csv(OUT / 'gamma_by_group.csv', index=False)
d.to_csv(OUT / 'pnew_curves_by_group.csv', index=False)
pd.set_option('display.width', 200)
for gv, t in res.groupby('group_var', sort=False):
    print(f'\n== {gv} ==')
    print(t[['group', 'n_switches_S2_8', 'rho', 'gamma', 'gamma_se', 'p_new_S2', 'p_new_S4', 'p_new_S8']]
          .sort_values('gamma').round(3).to_string(index=False))
print('\nDONE -> outputs/135_heterogeneity/')
