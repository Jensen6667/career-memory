# -*- coding: utf-8 -*-
"""179: the kernel grid behind the heat map of the memory kernel.
Years away (tau) and years spent (T) are cut with the same edges, in months:
  0, 5, 12, 22, 36, 56, 84, 124, 180, 259, 372, open     ([a, b); 1 + years grows by sqrt(2) per bin,
so on a log axis of 1 + years the cells are squares). 11 x 11 = 121 cells; each cell of held options
gets its own coefficient, never-held options are the reference. Choice sets, controls and errors as in
150 and 177 (147's choice sets; log skill distance and log size; clustered by worker).
tau = months from the end of the last earlier stay to the start of the new job; T = months over all
earlier stays; both are whole months (durations in the choice sets are days / 365.25 between dates that
are whole months, so rounding years x 12 recovers them).
Outputs (outputs/179_kernel_grid_sqrt2/):
  kernel_grid_sqrt2.csv                        one row per cell, empty cells included
  kernel_grid_sqrt2_excl_former_employer.csv   the same without switches that return to a former employer
  kernel_grid_sqrt2_loglik.csv                 log-likelihood of this grid next to the other history terms
  check_150.csv, kernel_grid_sqrt2.png"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import OUTPUTS
from utils.clogit import clogit
from utils.clogit_cells import CellLogit, fit_grid

import numpy as np
import pandas as pd

SRC = Path(os.environ.get('JOB_KERNEL_OUT', OUTPUTS / '147_kernel_empirical'))
P150 = OUTPUTS / '150_kernel_one_exponent'
OUT = OUTPUTS / '179_kernel_grid_sqrt2'
OUT.mkdir(parents=True, exist_ok=True)
EM = np.array([0, 5, 12, 22, 36, 56, 84, 124, 180, 259, 372, np.inf])      # months
NB = len(EM) - 1

men = pd.read_parquet(SRC / 'menus.parquet', columns=['menu', 'person', 'yr', 'chosen', 'ret', 'ld_c', 'lpop', 'years_away', 'years_spent', 'fe'])
men['person'] = pd.factorize(men.person.to_numpy())[0]
has = men.ret.to_numpy() == 1
tau = np.where(has, men.years_away.to_numpy(), 0.0); T = np.where(has, men.years_spent.to_numpy(), 0.0)
men['x'] = np.where(has, np.log1p(T) - np.log1p(tau), 0.0)
men['lnT'] = np.where(has, np.log1p(T), 0.0); men['lntau'] = np.where(has, np.log1p(tau), 0.0)
men['ret'] = men.ret.astype(float)
tau_m, T_m = np.round(tau * 12), np.round(T * 12)
assert np.abs(tau * 12 - tau_m)[has].max() < 0.5 and np.abs(T * 12 - T_m)[has].max() < 0.5
par = pd.read_csv(P150 / 'params.csv'); par = par[par.model == 'ratio'].set_index('param').coef
A, D = float(par['ret']), float(par['x'])
NM = men.menu.nunique()
print(f'switches {NM:,}  held options {int(has.sum()):,}  chosen returns {int(men.chosen[has].sum()):,}  kernel: kappa {np.exp(A):.3f}, zeta {D:.4f}', flush=True)


def cells(te, Te, tv, Tv):
    c = np.zeros(len(men), dtype=np.int64); nt = len(te) - 1
    c[has] = 1 + (np.searchsorted(Te, Tv[has], side='right') - 1) * nt + (np.searchsorted(te, tv[has], side='right') - 1)
    return c, nt * (len(Te) - 1)


# ---- check: the 24 cells of 150 come out as in 150's cells.csv
c150, n150 = cells(np.array([0, 1, 2, 3, 5, 8, 12, 20, np.inf]), np.array([0, 2.5, 5.5, np.inf]), tau, T)
r = fit_grid(men, c150, n150)
ref = pd.read_csv(P150 / 'cells.csv'); ref = ref[ref.model == 'decay by stay class'].reset_index(drop=True)
chk = pd.DataFrame({'stay_class': ref.stay_class, 'years_away': ref.years_away, 'OR_150': ref.OR, 'OR_179': np.exp(r['b']),
                    'ci_lo_150': ref.ci_lo, 'ci_lo_179': np.exp(r['b'] - 1.96 * r['se']), 'ci_hi_150': ref.ci_hi, 'ci_hi_179': np.exp(r['b'] + 1.96 * r['se'])})
chk.to_csv(OUT / 'check_150.csv', index=False)
dev = max(np.abs(chk.OR_179 / chk.OR_150 - 1).max(), np.abs(chk.ci_lo_179 / chk.ci_lo_150 - 1).max(), np.abs(chk.ci_hi_179 / chk.ci_hi_150 - 1).max())
print(f'check against 150: largest relative difference {dev:.1e}', flush=True)
assert dev < 1e-5
RETURNS_150 = int(ref.n_chosen.sum())

# ---- the grid
CELL, NC = cells(EM, EM, tau_m, T_m)


def grid_table(sel, refit_kernel):
    d = men[sel].reset_index(drop=True); cell = CELL[sel]
    r = fit_grid(d, cell, NC)
    hs = has[sel]; yv = d.chosen.to_numpy(); tv, Tv, xv = tau[sel], T[sel], d.x.to_numpy()
    a2 = d2 = None
    if refit_kernel:
        th, _ = clogit(d, ['ret', 'x', 'ld_c', 'lpop']); a2, d2 = th[0], th[1]
    rows = []
    for Tb in range(NB):
        for tb in range(NB):
            c = 1 + Tb * NB + tb; m = cell == c; n = int(m.sum()); b, s = r['b'][c - 1], r['se'][c - 1]
            row = {'tau_bin': tb + 1, 'T_bin': Tb + 1, 'tau_lo_m': int(EM[tb]), 'tau_hi_m': '' if np.isinf(EM[tb + 1]) else int(EM[tb + 1]),
                   'T_lo_m': int(EM[Tb]), 'T_hi_m': '' if np.isinf(EM[Tb + 1]) else int(EM[Tb + 1]),
                   'n_chosen': int(yv[m].sum()), 'n_options': n,
                   'OR': np.exp(b), 'ci_lo': np.exp(b - 1.96 * s), 'ci_hi': np.exp(b + 1.96 * s),
                   'mean_tau_y': tv[m].mean() if n else np.nan, 'mean_T_y': Tv[m].mean() if n else np.nan,
                   'geo_1plus_tau': np.exp(np.log1p(tv[m]).mean()) if n else np.nan, 'geo_1plus_T': np.exp(np.log1p(Tv[m]).mean()) if n else np.nan,
                   'OR_kernel': np.exp(A + D * xv[m].mean()) if n else np.nan, 'estimable': int(not np.isnan(b))}
            if refit_kernel:
                row['OR_kernel_refit'] = np.exp(a2 + d2 * xv[m].mean()) if n else np.nan
            rows.append(row)
    g = pd.DataFrame(rows)
    return g, r, (a2, d2)


g_all, r_all, _ = grid_table(np.ones(len(men), bool), False)
assert g_all.n_chosen.sum() == RETURNS_150 == int(men.chosen[has].sum()), 'chosen returns do not add up to those of kernel_by_stay_length.csv'
g_all.to_csv(OUT / 'kernel_grid_sqrt2.csv', index=False)
ok = g_all[(g_all.estimable == 1) & (g_all.n_chosen >= 200)]
gap = (100 * (ok.OR_kernel / ok.OR - 1)).abs(); w = ok.n_chosen.to_numpy(float); ly = np.log(ok.OR.to_numpy())
print(f"all returns: {r_all['cells_estimated']} of {NC} cells estimated ({(g_all.n_options == 0).sum()} empty; {r_all['options_dropped']} options left out with cells that have no finite coefficient); "
      f"{len(ok)} cells with at least 200 returns, OR {ok.OR.min():.1f}-{ok.OR.max():.1f}; kernel: R2 on log OR "
      f"{1 - np.sum(w * (ly - np.log(ok.OR_kernel)) ** 2) / np.sum(w * (ly - np.average(ly, weights=w)) ** 2):.3f}, median gap {gap.median():.1f}%, largest {gap.max():.1f}%", flush=True)

nofe = ~men.fe.to_numpy()
g_x, r_x, (a2, d2) = grid_table(nofe, True)
g_x.to_csv(OUT / 'kernel_grid_sqrt2_excl_former_employer.csv', index=False)
print(f"without former employers: {men.menu[nofe].nunique():,} switches, chosen returns {int(g_x.n_chosen.sum()):,}; {r_x['cells_estimated']} cells estimated; kernel refitted: kappa {np.exp(a2):.2f}, zeta {d2:.3f}", flush=True)

# ---- log-likelihood of this grid next to the other ways of writing the history term
tr, te_ = (men.yr <= 2019).to_numpy(), (men.yr >= 2020).to_numpy()
N_ALL, N_TR, N_TE = NM, men.menu[tr].nunique(), men.menu[te_].nunique()
TAU15 = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 16, 21, np.inf])
G177 = {'grid 9 x 7 (177, coarse)': (np.array([0, 1, 2, 3, 5, 7, 10, 15, 21, np.inf]), np.array([0, 1, 2, 3, 5, 8, 12, np.inf])),
        'grid 12 x 10 (177, fine)': (np.array([0, 0.5, 1, 1.5, 2, 3, 4, 5, 7, 10, 15, 21, np.inf]), np.array([0, 0.5, 1, 1.5, 2, 3, 4, 5, 8, 12, np.inf]))}
CELLS = {'no history': (np.zeros(len(men), dtype=np.int64), 0), 'indicator': (has.astype(np.int64), 1),
         'free bins (15 bins of years away)': cells(TAU15, np.array([0, np.inf]), tau, T),
         'free grid 15 x 4 (149)': cells(TAU15, np.array([0, 1, 3, 6, np.inf]), tau, T),
         'cells 8 x 3 (150)': (c150, n150), **{k: cells(v[0], v[1], tau, T) for k, v in G177.items()},
         'grid 11 x 11 (this script)': (CELL, NC)}
DENSE = {'ratio (the kernel)': ['ret', 'x'], 'log-linear (two exponents)': ['ret', 'lnT', 'lntau']}


def ll_dense(d, feats, th):
    u = d[feats].to_numpy(float) @ th; gi = pd.factorize(d.menu.to_numpy())[0]; n = gi.max() + 1
    m = np.full(n, -np.inf); np.maximum.at(m, gi, u)
    den = np.bincount(gi, weights=np.exp(u - m[gi]), minlength=n)
    return float(np.sum((u - m[gi] - np.log(den[gi]))[d.chosen.to_numpy() == 1]))


d_tr, d_te = men[tr].reset_index(drop=True), men[te_].reset_index(drop=True)
M_te = CellLogit(d_te)
LL, b_ind_tr = [], None
for name, (c, nc) in CELLS.items():
    ra = fit_grid(men, c, nc); rt = fit_grid(d_tr, c[tr], nc)
    if name == 'indicator': b_ind_tr = rt['b'][0]
    alpha = rt['b'].copy(); miss = np.isnan(alpha)
    if miss.any(): alpha[miss] = b_ind_tr              # a cell with no finite coefficient in the fitting years: the single-indicator value
    ct = c[te_][M_te.hrow]
    _, ll_te = M_te.prob(rt['ctl'], alpha, ct)
    LL.append({'model': name, 'n_history_parameters': nc, 'cells_estimated_all_years': ra['cells_estimated'], 'loglik_per_switch_all_years': ra['loglik'] / N_ALL,
               'loglik_per_switch_fit_through_2019': rt['loglik'] / N_TR, 'loglik_per_switch_test_2020_2024': ll_te / N_TE,
               'test_options_in_cells_without_a_fitted_value': int(miss[ct[ct > 0] - 1].sum()) if nc else 0})
    print(f"  {name}: all years {ra['loglik'] / N_ALL:.6f}  fit {rt['loglik'] / N_TR:.6f}  test {ll_te / N_TE:.6f}", flush=True)
for name, hf in DENSE.items():
    feats = hf + ['ld_c', 'lpop']
    tha, _ = clogit(men, feats); tht, _ = clogit(d_tr, feats)
    LL.append({'model': name, 'n_history_parameters': len(hf), 'cells_estimated_all_years': np.nan, 'loglik_per_switch_all_years': ll_dense(men, feats, tha) / N_ALL,
               'loglik_per_switch_fit_through_2019': ll_dense(d_tr, feats, tht) / N_TR, 'loglik_per_switch_test_2020_2024': ll_dense(d_te, feats, tht) / N_TE,
               'test_options_in_cells_without_a_fitted_value': 0})
    print(f"  {name}: all years {LL[-1]['loglik_per_switch_all_years']:.6f}  fit {LL[-1]['loglik_per_switch_fit_through_2019']:.6f}  test {LL[-1]['loglik_per_switch_test_2020_2024']:.6f}", flush=True)
LL = pd.DataFrame(LL).set_index('model')
ind, me = LL.loc['indicator'], LL.loc['grid 11 x 11 (this script)']
for col, key in (('all_years', 'loglik_per_switch_all_years'), ('test', 'loglik_per_switch_test_2020_2024')):
    LL[f'gain_{col}_per_1000_switches_over_indicator'] = 1000 * (LL[key] - ind[key])
    LL[f'share_of_gain_of_this_grid_{col}'] = (LL[key] - ind[key]) / (me[key] - ind[key])
order = ['no history', 'indicator', 'ratio (the kernel)', 'log-linear (two exponents)', 'free bins (15 bins of years away)', 'free grid 15 x 4 (149)', 'cells 8 x 3 (150)',
         'grid 9 x 7 (177, coarse)', 'grid 12 x 10 (177, fine)', 'grid 11 x 11 (this script)']
LL = LL.loc[order].reset_index()
LL.to_csv(OUT / 'kernel_grid_sqrt2_loglik.csv', index=False)
# the fitting-years and test-years numbers must agree with 149's comparison of forms where both have the form
kf = pd.read_csv(OUTPUTS / '149_kernel_fit/forms.csv').set_index('form').rename(
    columns={'ll_fit': 'loglik_per_switch_fit_through_2019', 'll_test': 'loglik_per_switch_test_2020_2024'})
SAME = {'no history': 'no history', 'indicator': 'indicator', 'ratio (the kernel)': 'ratio', 'log-linear (two exponents)': 'log-linear',
        'free bins (15 bins of years away)': 'free bins', 'free grid 15 x 4 (149)': 'free grid'}
dv = max(max(abs(LL.set_index('model').loc[a, 'loglik_per_switch_fit_through_2019'] - kf.loc[b, 'loglik_per_switch_fit_through_2019']),
             abs(LL.set_index('model').loc[a, 'loglik_per_switch_test_2020_2024'] - kf.loc[b, 'loglik_per_switch_test_2020_2024'])) for a, b in SAME.items())
print(f'check against 149: largest difference in log-likelihood per switch, six forms, fitting and test years: {dv:.1e}', flush=True)
assert dv < 2e-6, 'the fitting / test split does not reproduce 149'
pd.set_option('display.width', 260)
print(LL.to_string(index=False, float_format=lambda v: f'{v:.6f}'))

# ---- a quick look (not a figure for the paper)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm, LinearSegmentedColormap
INK, MUTED = '#1a1a1a', '#6b6b6b'
SEQ = LinearSegmentedColormap.from_list('seq', ['#f3f6fb', '#c9d9ee', '#8fb1dc', '#4f83c2', '#1f5596', '#0b2f5e'])
DIV = LinearSegmentedColormap.from_list('div', ['#1f5596', '#8fb1dc', '#ededed', '#e8a26a', '#b5521a'])
E1 = 1 + np.where(np.isinf(EM), 372 * np.sqrt(2) * 12 / 12 + 0, EM) / 12; E1[-1] = 32 * np.sqrt(2)
ORm = np.full((NB, NB), np.nan); GAPm = np.full((NB, NB), np.nan)
for q in g_all.itertuples():
    if q.estimable == 1 and q.n_chosen >= 200:
        ORm[q.T_bin - 1, q.tau_bin - 1] = q.OR; GAPm[q.T_bin - 1, q.tau_bin - 1] = 100 * (q.OR_kernel / q.OR - 1)
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(1, 2, figsize=(11.6, 5.2), constrained_layout=True)
pm = axs[0].pcolormesh(E1, E1, ORm, cmap=SEQ, norm=LogNorm(4, 45), edgecolors='white', linewidth=1.0)
xx, yy = np.meshgrid(np.geomspace(1, E1[-1], 200), np.geomspace(1, E1[-1], 200))
cs = axs[0].contour(xx, yy, np.exp(A) * (yy / xx) ** D, levels=[4, 6, 8.4, 11.85, 16.8, 23.7, 33.5], colors=INK, linewidths=0.7, linestyles='--')
pm2 = axs[1].pcolormesh(E1, E1, GAPm, cmap=DIV, norm=TwoSlopeNorm(0, -40, 40), edgecolors='white', linewidth=1.0)
for ax, Mx, fmt, dark in ((axs[0], ORm, lambda v: f'{v:.0f}' if v >= 10 else f'{v:.1f}', lambda v: v > 14), (axs[1], GAPm, lambda v: f'{v:+.0f}', lambda v: abs(v) > 25)):
    for i_ in range(NB):
        for j_ in range(NB):
            if not np.isnan(Mx[i_, j_]):
                ax.text(np.sqrt(E1[j_] * E1[j_ + 1]), np.sqrt(E1[i_] * E1[i_ + 1]), fmt(Mx[i_, j_]), ha='center', va='center', fontsize=6.5, color='white' if dark(Mx[i_, j_]) else INK)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.minorticks_off(); ax.set_aspect('equal')
    ax.set_xticks(E1[:-1]); ax.set_xticklabels([f'{int(v)}' for v in EM[:-1]], fontsize=7); ax.set_yticks(E1[:-1]); ax.set_yticklabels([f'{int(v)}' for v in EM[:-1]], fontsize=7)
    ax.set_xlim(E1[0], E1[-1]); ax.set_ylim(E1[0], E1[-1])
    ax.set_xlabel('months since leaving the industry (bin edges)'); ax.set_ylabel('months spent there before (bin edges)')
axs[0].set_title('Return odds ratio, estimated freely in each cell\n(dashed: contours of the two-parameter kernel)', fontsize=9.5, color=INK, loc='left')
axs[1].set_title('Kernel relative to the free estimate (%)\n(blue: kernel too low, orange: too high)', fontsize=9.5, color=INK, loc='left')
cb = fig.colorbar(pm, ax=axs[0], shrink=0.8, pad=0.02); cb.set_label('odds ratio', color=INK); cb.set_ticks([4, 6, 10, 20, 40]); cb.set_ticklabels(['4', '6', '10', '20', '40']); cb.ax.minorticks_off(); cb.outline.set_visible(False)
cb2 = fig.colorbar(pm2, ax=axs[1], shrink=0.8, pad=0.02); cb2.set_label('per cent', color=INK); cb2.outline.set_visible(False)
fig.savefig(OUT / 'kernel_grid_sqrt2.png', dpi=170, facecolor='white')
print('\nDONE ->', OUT)
