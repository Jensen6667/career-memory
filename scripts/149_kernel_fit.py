# -*- coding: utf-8 -*-
"""149: which functional form for the memory kernel.
All forms use the choice sets of 147 and the same two controls; they differ in what earlier
stays add to the utility of a held industry (tau = years since a stay ended, T = its length,
both from dates, floored at half a month). Fit on switches through 2019, scored on 2020-2024.
  indicator        b
  rank rule        b_recent, b_older                      (most recently left / the others)
  free bins        15 indicators of years away            (147)
  free grid        years away (15) x years spent (4)      (ceiling for functions of the two)
  log-linear       a + b ln(1+T) + c ln(1+tau)
  kernel           ln(1 + kappa * sum_s A(tau_s, T_s; d)),  A = integral of x^-d over the stay
  kernel + floor   ln(1 + c + kappa * sum_s A)
  exponential      ln(1 + kappa * sum_s E(tau_s, T_s; lam)), E = integral of exp(-x/lam)
  exponential + floor
d and lam are profiled on a grid, the other parameters refitted at each value.
Outputs: outputs/149_kernel_fit/{forms.csv, profile.csv, calib.csv, profile.png}"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import OUTPUTS

import numpy as np
import pandas as pd
from scipy.optimize import minimize

SRC = Path(os.environ.get('JOB_KERNEL_OUT', OUTPUTS / '147_kernel_empirical'))
OUT = OUTPUTS / '149_kernel_fit'
OUT.mkdir(parents=True, exist_ok=True)
EPS = 0.5 / 12
TAU_E = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 16, 21, np.inf])
TAU_L = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11-12', '13-15', '16-20', '21+']
T_E = np.array([0, 1, 3, 6, np.inf])
T_L = ['<1', '1-3', '3-6', '6+']
D_GRID = np.round(np.arange(0.05, 1.5001, 0.05), 2)
L_GRID = np.array([0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 100.0])

men = pd.read_parquet(SRC / 'menus.parquet', columns=['menu', 'yr', 'k', 'chosen', 'ret', 'ld_c', 'lpop',
                                                       'years_away', 'years_spent', 'is_recent'])
hist = pd.read_parquet(SRC / 'hist.parquet', columns=['menu', 'k', 'ya', 'yt'])
N = len(men) // 10
ch = men.chosen.to_numpy().reshape(N, 10)
assert len(men) == N * 10 and (ch[:, 0] == 1).all() and ch.sum() == N
LD = men.ld_c.to_numpy().reshape(N, 10)
LP = men.lpop.to_numpy().reshape(N, 10)
yr = men.yr.to_numpy().reshape(N, 10)[:, 0]
hidx = np.flatnonzero(men.ret.to_numpy() == 1)                 # flat rows of options with history
hmen = men.iloc[hidx].reset_index(drop=True)
hist = hist.merge(hmen[['menu', 'k']].assign(h=np.arange(len(hmen))), on=['menu', 'k'], validate='m:1')
tau_s = np.maximum(hist.ya.to_numpy(), EPS)
T_s = np.maximum(hist.yt.to_numpy(), EPS)
h_s = hist.h.to_numpy()
NH = len(hidx)
tau = hmen.years_away.to_numpy()
Tt = hmen.years_spent.to_numpy()
tbin = np.searchsorted(TAU_E, tau, side='right') - 1
Tbin = np.searchsorted(T_E, Tt, side='right') - 1
h_chosen = (hidx % 10 == 0)
print(f'menus {N:,}; options with history {NH:,} (chosen {h_chosen.sum():,}); earlier stays {len(hist):,}', flush=True)


class Split:
    def __init__(self, sel):
        self.n = int(sel.sum())
        self.ld = LD[sel]
        self.lp = LP[sel]
        flat = np.repeat(sel, 10)
        inv = np.full(N * 10, -1)
        inv[np.flatnonzero(flat)] = np.arange(self.n * 10)
        self.h = flat[hidx]                     # which history options fall in this split
        self.pos = inv[hidx[self.h]]            # their flat position inside the split


TR, TE = Split(yr <= 2019), Split(yr >= 2020)
print(f'fit menus {TR.n:,} (history options {TR.h.sum():,}); test menus {TE.n:,} ({TE.h.sum():,})', flush=True)


def loglik(sp, b_ld, b_lp, g):
    u = b_ld * sp.ld + b_lp * sp.lp
    u.reshape(-1)[sp.pos] += g
    u -= u.max(1, keepdims=True)
    e = np.exp(u)
    den = e.sum(1, keepdims=True)
    ll = (u[:, 0] - np.log(den[:, 0])).sum()
    r = -e / den
    r[:, 0] += 1.0
    return ll, r


def act(d):
    if abs(d - 1) < 1e-9:
        a = np.log((tau_s + T_s) / tau_s)
    else:
        a = ((tau_s + T_s) ** (1 - d) - tau_s ** (1 - d)) / (1 - d)
    return np.bincount(h_s, weights=a, minlength=NH)


def act_exp(lam):
    a = lam * (np.exp(-tau_s / lam) - np.exp(-(tau_s + T_s) / lam))
    return np.bincount(h_s, weights=a, minlength=NH)


OPT = {'maxiter': 2000, 'ftol': 1e-14, 'gtol': 1e-9}


def fit_linear(X):
    Xtr = X[TR.h]

    def f(th):
        ll, r = loglik(TR, th[0], th[1], Xtr @ th[2:])
        g = np.concatenate([[(r * TR.ld).sum(), (r * TR.lp).sum()], Xtr.T @ r.reshape(-1)[TR.pos]])
        return -ll / TR.n, -g / TR.n
    res = minimize(f, np.concatenate([[-0.54, 1.07], np.zeros(X.shape[1])]), jac=True,
                   method='L-BFGS-B', options=OPT)
    th = res.x
    return th, -res.fun, lambda sp: X[sp.h] @ th[2:]


def fit_nonlin(S, floor, x0):
    Str = S[TR.h]

    def f(th):
        kap = np.exp(th[2])
        c = np.exp(th[3]) if floor else 0.0
        den = 1 + c + kap * Str
        ll, r = loglik(TR, th[0], th[1], np.log(den))
        rh = r.reshape(-1)[TR.pos]
        g = [(r * TR.ld).sum(), (r * TR.lp).sum(), (rh * kap * Str / den).sum()]
        if floor:
            g.append((rh * c / den).sum())
        return -ll / TR.n, -np.array(g) / TR.n
    res = minimize(f, x0, jac=True, method='L-BFGS-B', options=OPT)
    th = res.x
    kap = np.exp(th[2])
    c = np.exp(th[3]) if floor else 0.0
    return th, -res.fun, lambda sp: np.log(1 + c + kap * S[sp.h])


forms, calib, prof = [], [], []


def record(name, npar, th, ll_tr, gfun, extra=None):
    ll_te, r = loglik(TE, th[0], th[1], gfun(TE))
    row = {'form': name, 'history_params': npar, 'll_fit': ll_tr, 'll_test': ll_te / TE.n,
           'b_dist': th[0], 'b_size': th[1]}
    row.update(extra or {})
    forms.append(row)
    # observed and predicted chosen returns on the test years, by years away and by years spent
    obs = h_chosen[TE.h].astype(float)
    P = obs - r.reshape(-1)[TE.pos]             # r = chosen - probability
    for dim, b, lab in (('years away', tbin[TE.h], TAU_L), ('years spent', Tbin[TE.h], T_L)):
        for n in range(len(lab)):
            m = b == n
            calib.append({'form': name, 'dimension': dim, 'bin': lab[n], 'observed': obs[m].sum(),
                          'predicted': P[m].sum()})
    print(f'{name:22s} fit {ll_tr:.6f}  test {ll_te / TE.n:.6f}  {extra or ""}', flush=True)


# JOB_OFFSETS=1: only the sensitivity of the ratio form to its two constants,
#   a + d [ln(T0 + T) - ln(t0 + tau)]   and, with separate exponents,   a + b ln(T0 + T) + c ln(t0 + tau)
if os.environ.get('JOB_OFFSETS') == '1':
    rows = []
    for T0 in (0.5, 1, 2, 3, 5):
        for t0 in (0.5, 1, 2, 3):
            lT, lt = np.log(T0 + Tt), np.log(t0 + tau)
            th, ll, g = fit_linear(np.column_stack([np.ones(NH), lT - lt]))
            te = loglik(TE, th[0], th[1], g(TE))[0] / TE.n
            th3, ll3, g3 = fit_linear(np.column_stack([np.ones(NH), lT, lt]))
            te3 = loglik(TE, th3[0], th3[1], g3(TE))[0] / TE.n
            rows.append({'T0': T0, 'tau0': t0, 'd': th[3], 'll_fit': ll, 'll_test': te,
                         'b_lnT': th3[3], 'c_lntau': th3[4], 'll_fit_two': ll3, 'll_test_two': te3,
                         'lr_chi2_one_vs_two': 2 * TR.n * (ll3 - ll)})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'offsets.csv', index=False)
    sys.exit()

# ---- no history, indicator, rank rule, free bins, free grid, log-linear
th, ll, g = fit_linear(np.zeros((NH, 0)))
record('no history', 0, th, ll, g)
th, ll, g = fit_linear(np.ones((NH, 1)))
record('indicator', 1, th, ll, g, {'b': th[2]})
rec = hmen.is_recent.to_numpy()
th, ll, g = fit_linear(np.column_stack([rec, 1 - rec]).astype(float))
record('rank rule', 2, th, ll, g, {'b_recent': th[2], 'b_older': th[3]})
th, ll, g = fit_linear(np.eye(15)[tbin])
record('free bins', 15, th, ll, g)
th, ll, g = fit_linear(np.eye(60)[tbin * 4 + Tbin])
record('free grid', 60, th, ll, g)
th, ll, g = fit_linear(np.column_stack([np.ones(NH), np.log1p(Tt), np.log1p(tau)]))
record('log-linear', 3, th, ll, g, {'a': th[2], 'b_lnT': th[3], 'c_lntau': th[4]})
ll_loglin = ll
# the same with one exponent: a + d [ln(1+T) - ln(1+tau)], i.e. odds proportional to ((1+T)/(1+tau))^d
th, ll, g = fit_linear(np.column_stack([np.ones(NH), np.log1p(Tt) - np.log1p(tau)]))
record('ratio', 2, th, ll, g, {'a': th[2], 'd_ratio': th[3],
                               'lr_chi2_vs_loglinear': 2 * TR.n * (ll_loglin - ll)})

# ---- kernel and exponential, without and with floor, profiled
# JOB_REUSE_PROFILE=1: skip the grids and refit only at the best value of the saved profile
REUSE = os.environ.get('JOB_REUSE_PROFILE') == '1' and (OUT / 'profile.csv').exists()
old_prof = pd.read_csv(OUT / 'profile.csv') if REUSE else None
for fam, grid, fn in (('kernel', D_GRID, act), ('exponential', L_GRID, act_exp)):
    for floor in (False, True):
        name = fam + (' + floor' if floor else '')
        best = None
        x0 = np.array([-0.54, 1.07, 1.0] + ([1.0] if floor else []))
        if REUSE:
            o = old_prof[old_prof.form == name]
            grid = [o['shape'].to_numpy()[o.ll_fit.to_numpy().argmax()]]
        for v in grid:
            S = fn(v)
            th, ll, g = fit_nonlin(S, floor, x0)
            x0 = th
            prof.append({'form': name, 'shape': v, 'll_fit': ll, 'kappa': np.exp(th[2]),
                         'c': np.exp(th[3]) if floor else 0.0})
            if best is None or ll > best[2]:
                best = (v, th, ll, g)
        v, th, ll, g = best
        record(name, 2 + floor, th, ll, g,
               {'d' if fam == 'kernel' else 'lam': v, 'kappa': np.exp(th[2]),
                'c': np.exp(th[3]) if floor else 0.0})

forms = pd.DataFrame(forms)
base = forms.set_index('form')
forms['gain_fit_vs_indicator'] = forms.ll_fit - base.ll_fit['indicator']
forms['gain_test_vs_indicator'] = forms.ll_test - base.ll_test['indicator']
span = base.ll_test['free grid'] - base.ll_test['indicator']
forms['share_of_grid_gain_test'] = forms.gain_test_vs_indicator / span
forms.to_csv(OUT / 'forms.csv', index=False)
if not REUSE:
    pd.DataFrame(prof).to_csv(OUT / 'profile.csv', index=False)
calib = pd.DataFrame(calib)
calib['obs_over_pred'] = calib.observed / calib.predicted
calib.to_csv(OUT / 'calib.csv', index=False)
print(forms[['form', 'history_params', 'll_fit', 'll_test', 'gain_test_vs_indicator',
             'share_of_grid_gain_test']].to_string(index=False, float_format=lambda v: f'{v:.5f}'))
print(calib.pivot_table(index=['dimension', 'bin'], columns='form', values='obs_over_pred', sort=False)
      .to_string(float_format=lambda v: f'{v:.2f}'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
prof = old_prof if REUSE else pd.DataFrame(prof)
fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=160)
for name, c, mk in (('kernel', '#0072B2', 'o'), ('kernel + floor', '#D55E00', 's')):
    d = prof[prof.form == name]
    ax.plot(d['shape'], 1000 * (d.ll_fit - base.ll_fit['indicator']), color=c, marker=mk, ms=4, lw=1.5, label=name)
ax.axhline(1000 * (base.ll_fit['free grid'] - base.ll_fit['indicator']), color='#7f7f7f', lw=1, ls='--')
ax.text(D_GRID[0], 1000 * (base.ll_fit['free grid'] - base.ll_fit['indicator']), ' free grid', va='bottom',
        fontsize=8, color='#555555')
ax.axhline(0, color='#7f7f7f', lw=1, ls=':')
ax.text(D_GRID[0], 0, ' single indicator', va='bottom', fontsize=8, color='#555555')
ax.set_xlabel('decay exponent d')
ax.set_ylabel('log-likelihood per 1,000 switches,\nrelative to the single indicator (fit years)')
ax.legend(frameon=False, fontsize=9)
ax.grid(True, color='#e5e5e5', lw=0.6)
ax.set_axisbelow(True)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / 'profile.png')
print('\nDONE ->', OUT)
