# -*- coding: utf-8 -*-
"""133: robustness of the exploration law's functional form.
Inputs: full-population P_new(S) counts (125, window 2008-2024) and the role curve (109).
(a) five candidate forms fitted by binomial maximum likelihood on S in [2,8]: AIC/BIC;
(b) extrapolation: fit on S in [2,5], score S in [6,15] (held-out log-lik, weighted MAE);
(c) fit-range sensitivity of the power law;
(d) consistency check: mean distinct industries after n switches, S(n) ~ n^(1/(1+gamma)),
    on persons with >= 8 switches in the 5% dated extract (fixed population).
Outputs: outputs/133_functional_form/{forms_industry.csv, forms_role.csv, range_sensitivity.csv,
S_of_n.csv} + console table."""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import OUTPUTS

import numpy as np
import pandas as pd
import duckdb
from scipy.optimize import minimize

CLEAN = os.environ.get('JOB_CLEAN') == '1'      # 1 = counts from the cleaned spells; roles skipped
OUT = OUTPUTS / ('133_functional_form_clean' if CLEAN else '133_functional_form')
OUT.mkdir(parents=True, exist_ok=True)

FORMS = {   # name: (n_params, p(S; theta), initial theta)
    'power':        (2, lambda S, t: t[0] * S ** (-t[1]),                 [0.95, 0.25]),
    'exponential':  (2, lambda S, t: t[0] * np.exp(-t[1] * (S - 1)),      [0.85, 0.08]),
    'log_linear':   (2, lambda S, t: t[0] - t[1] * np.log(S),             [0.95, 0.15]),
    'power_floor':  (3, lambda S, t: t[2] + t[0] * S ** (-t[1]),          [0.6, 0.5, 0.3]),
    'crp':          (1, lambda S, t: t[0] / (t[0] + S),                   [6.0]),
}


def nll(theta, f, S, n, k):
    p = np.clip(f(S, theta), 1e-6, 1 - 1e-6)
    return -(k * np.log(p) + (n - k) * np.log(1 - p)).sum()


def fit(name, S, n, k):
    npar, f, x0 = FORMS[name]
    best = None
    for scale in (1.0, 0.5, 2.0):
        r = minimize(nll, np.array(x0) * scale, args=(f, S, n, k), method='Nelder-Mead',
                     options={'maxiter': 4000, 'xatol': 1e-9, 'fatol': 1e-9})
        if best is None or r.fun < best.fun:
            best = r
    return best.x, best.fun, npar


def compare(tab, label, fit_lo, fit_hi, ext_lo, ext_hi, pred_hi):
    S, n, k = tab.S.to_numpy(float), tab.n.to_numpy(float), tab.n_new.to_numpy(float)
    rows = []
    for name in FORMS:
        f = FORMS[name][1]
        m = (S >= fit_lo) & (S <= fit_hi)
        th, ll, npar = fit(name, S[m], n[m], k[m])
        aic, bic = 2 * npar + 2 * ll, npar * np.log(n[m].sum()) + 2 * ll
        # extrapolation: fit on [ext_lo, ext_hi], score on (ext_hi, pred_hi]
        me = (S >= ext_lo) & (S <= ext_hi); mp = (S > ext_hi) & (S <= pred_hi)
        th2, _, _ = fit(name, S[me], n[me], k[me])
        p_pred = np.clip(f(S[mp], th2), 1e-6, 1 - 1e-6)
        ll_out = -(k[mp] * np.log(p_pred) + (n[mp] - k[mp]) * np.log(1 - p_pred)).sum()
        mae_out = float(np.average(np.abs(p_pred - k[mp] / n[mp]), weights=n[mp]))
        rows.append({'space': label, 'form': name, 'n_params': npar,
                     'params_fit': np.round(th, 4).tolist(), 'nll': ll, 'AIC': aic, 'BIC': bic,
                     f'extrap_fit_{ext_lo}_{ext_hi}_params': np.round(th2, 4).tolist(),
                     f'heldout_nll_{ext_hi+1}_{pred_hi}': ll_out, 'heldout_wMAE': mae_out})
    df = pd.DataFrame(rows)
    df['dAIC'] = df.AIC - df.AIC.min()
    df['dBIC'] = df.BIC - df.BIC.min()
    return df.sort_values('AIC')


print('loading...')
pn = pd.read_csv(OUTPUTS / ('145_spells/pnew.csv' if CLEAN else '125_pnew_fullhist/pnew_fullpop.csv'))
pn = pn[pn.win == 'win2008_2024'][['S', 'n', 'n_new']]
ind = compare(pn, 'industry', 2, 8, 2, 5, 15)
print('\n=== industry: forms fitted on S in [2,8]; extrapolation fit [2,5] -> score [6,15] ===')
print(ind[['form', 'n_params', 'params_fit', 'dAIC', 'dBIC', 'heldout_wMAE']].to_string(index=False))
ind.to_csv(OUT / 'forms_industry.csv', index=False)

if not CLEAN:
    rl = pd.read_csv(OUTPUTS / '109_model_joint/role_pnew_canonical.csv')
    rl = rl.rename(columns={'R': 'S', 'p_new': 'p'})
    rl['n_new'] = (rl.p * rl.n).round()
    rl = rl[rl.n >= 3000][['S', 'n', 'n_new']]
    role = compare(rl, 'role', 2, 5, 2, 4, int(rl.S.max()))
    print('\n=== role: forms fitted on R in [2,5]; extrapolation fit [2,4] -> score beyond ===')
    print(role[['form', 'n_params', 'params_fit', 'dAIC', 'dBIC', 'heldout_wMAE']].to_string(index=False))
    role.to_csv(OUT / 'forms_role.csv', index=False)

print('\n=== power-law fit-range sensitivity (industry, binomial MLE) ===')
sens = []
for lo, hi in [(2, 6), (2, 8), (2, 10), (2, 12), (2, 15), (3, 8), (4, 10)]:
    S, n, k = pn.S.to_numpy(float), pn.n.to_numpy(float), pn.n_new.to_numpy(float)
    m = (S >= lo) & (S <= hi)
    th, _, _ = fit('power', S[m], n[m], k[m])
    sens.append({'fit_range': f'{lo}-{hi}', 'rho': th[0], 'gamma': th[1], 'n_switches': int(n[m].sum())})
sens = pd.DataFrame(sens)
print(sens.round(4).to_string(index=False))
sens.to_csv(OUT / 'range_sensitivity.csv', index=False)

print('\n=== S(n): distinct industries after n switches in a FIXED population (5% extract) ===')
# consistency check: integrating dS/dn = rho S^-gamma from the observed S(1) gives
# S(n)^(1+gamma) = S(1)^(1+gamma) + (1+gamma) rho (n-1); compare with the observed mean curve
# among persons who reach the last index (so the population does not change along n)
con = duckdb.connect()
rho, gamma = ind.loc[ind.form == 'power', 'params_fit'].iloc[0]
out = []
cnt = pd.read_csv(OUTPUTS / '153_clean_fig1/S_of_n_counts.csv') if CLEAN else None    # all workers
for min_sw in (8, 12):
    sn = cnt[cnt.population == f'>={min_sw} switches'][['n', 'persons', 'mean_S']].sort_values('n') \
        .reset_index(drop=True) if CLEAN else con.execute(f"""
    WITH sw AS (
      SELECT PERSON_ID, nxt_sd,
             len(list_distinct(list_concat(coalesce(list_transform(prior, x -> x.ind), []::VARCHAR[]), [i, j]))) AS S_after,
             row_number() OVER (PARTITION BY PERSON_ID ORDER BY nxt_sd, j) AS n
      FROM read_parquet('{(OUTPUTS / "95_e4_dated/moves_dated.parquet").as_posix()}')
      WHERE i IS NOT NULL AND j IS NOT NULL AND i != j AND nxt_sd IS NOT NULL
    ), elig AS (SELECT PERSON_ID FROM sw GROUP BY 1 HAVING max(n) >= {min_sw})
    SELECT n, count(*) AS persons, avg(S_after) AS mean_S
    FROM sw WHERE PERSON_ID IN (SELECT PERSON_ID FROM elig) AND n <= {min_sw} GROUP BY 1 ORDER BY 1""").df()
    s1 = sn.mean_S.iloc[0]
    sn['predicted_S'] = (s1 ** (1 + gamma) + (1 + gamma) * rho * (sn.n - 1)) ** (1 / (1 + gamma))
    sn['population'] = f'>={min_sw} switches'
    mae = float((sn.predicted_S - sn.mean_S).abs().mean())
    tail = sn[sn.n >= min_sw // 2]
    slope_obs = np.polyfit(np.log(tail.n), np.log(tail.mean_S), 1)[0]
    slope_pred = np.polyfit(np.log(tail.n), np.log(tail.predicted_S), 1)[0]
    print(f'-- persons with >= {min_sw} switches (n = {int(sn.persons.iloc[0])}): MAE of integrated law {mae:.3f} industries;'
          f' log-log slope over n>={min_sw//2}: observed {slope_obs:.2f}, law {slope_pred:.2f} (asymptote 1/(1+gamma) = {1/(1+gamma):.2f})')
    print(sn[['n', 'persons', 'mean_S', 'predicted_S']].round(3).to_string(index=False))
    out.append(sn)
pd.concat(out).to_csv(OUT / 'S_of_n.csv', index=False)
print('\nDONE -> outputs/133_functional_form/')
