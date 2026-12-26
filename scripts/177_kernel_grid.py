# -*- coding: utf-8 -*-
"""177: the return odds ratio on a grid of years away (tau) x years spent (T), without a functional form.
For the heat map of the memory kernel. Same choice sets, controls and errors as 150 (147's choice sets,
2008-2024; conditional logit with log skill distance and log size; errors clustered by worker); 150 has
8 bins of tau x 3 classes of T, here the grid is finer:
  coarse  9 bins of tau x 7 bins of T   (63 cells; for a heat map)
  fine   12 bins of tau x 10 bins of T  (120 cells; noisier, for contours)
Each held option falls in one cell and every cell gets its own coefficient; never-held options are the
reference. The model has only cell indicators besides the two controls, so the likelihood is maximised
with sparse sums (same estimator as utils/clogit.py, which would need a dense 17.7 million x 120 matrix).
The script first refits the 24 cells of 150 and stops if they do not reproduce 150's cells.csv.
Outputs: outputs/177_kernel_grid/{grid.csv, summary.csv, check_150.csv, kernel_grid.png}"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import OUTPUTS

import numpy as np
import pandas as pd

SRC = Path(os.environ.get('JOB_KERNEL_OUT', OUTPUTS / '147_kernel_empirical'))
P150 = OUTPUTS / '150_kernel_one_exponent'
OUT = OUTPUTS / '177_kernel_grid'
OUT.mkdir(parents=True, exist_ok=True)
GRIDS = {'coarse': (np.array([0, 1, 2, 3, 5, 7, 10, 15, 21, np.inf]), np.array([0, 1, 2, 3, 5, 8, 12, np.inf])),
         'fine': (np.array([0, 0.5, 1, 1.5, 2, 3, 4, 5, 7, 10, 15, 21, np.inf]), np.array([0, 0.5, 1, 1.5, 2, 3, 4, 5, 8, 12, np.inf]))}
MIN_RETURNS = 200                                      # cells with fewer chosen returns are kept but flagged


def lab(e, k):
    lo, hi = e[k], e[k + 1]
    return f'{lo:g}+' if np.isinf(hi) else f'{lo:g}-{hi:g}'


men = pd.read_parquet(SRC / 'menus.parquet', columns=['menu', 'person', 'chosen', 'ret', 'ld_c', 'lpop', 'years_away', 'years_spent'])
gi = pd.factorize(men.menu.to_numpy())[0]; nm = gi.max() + 1
ci = pd.factorize(men.person.to_numpy())[0]; nw = ci.max() + 1
y = men.chosen.to_numpy(float)
Xd = men[['ld_c', 'lpop']].to_numpy(float)
has = men.ret.to_numpy() == 1
tau = np.where(has, men.years_away.to_numpy(), 0.0)
T = np.where(has, men.years_spent.to_numpy(), 0.0)
x = np.where(has, np.log1p(T) - np.log1p(tau), 0.0)
hrow = np.flatnonzero(has)
par = pd.read_csv(P150 / 'params.csv'); par = par[par.model == 'ratio'].set_index('param').coef
A, D = float(par['ret']), float(par['x'])              # log prefactor and exponent of the kernel, fitted on these choice sets
print(f'switches {nm:,}  workers {nw:,}  held options {len(hrow):,}  kernel: kappa {np.exp(A):.2f}, zeta {D:.3f}', flush=True)


def pairs(key):
    """index pairs (a, b) of held options that share a key (choice set or worker), both orders and a = b."""
    d = pd.DataFrame({'k': key, 'i': np.arange(len(key))})
    p = d.merge(d, on='k')
    return p.i_x.to_numpy(), p.i_y.to_numpy()


PM = pairs(gi[hrow]); PW = pairs(ci[hrow])


def fit_cells(cell_h, nc):
    """cell_h: cell number (1..nc) of every held option. Returns log odds ratios of the cells, their standard
    errors clustered by worker, and the two control coefficients."""
    cell = np.zeros(len(men), dtype=np.int64); cell[hrow] = cell_h
    th = np.zeros(2 + nc)
    for it in range(60):
        alpha = np.concatenate([[0.0], th[2:]])
        u = Xd @ th[:2] + alpha[cell]
        m = np.full(nm, -np.inf); np.maximum.at(m, gi, u)
        eu = np.exp(u - m[gi]); p = eu / np.bincount(gi, weights=eu, minlength=nm)[gi]
        r = y - p; ph = p[hrow]
        g = np.concatenate([Xd.T @ r, np.bincount(cell, weights=r, minlength=nc + 1)[1:]])
        md = np.column_stack([np.bincount(gi, weights=p * Xd[:, k], minlength=nm) for k in range(2)])
        H = np.zeros((2 + nc, 2 + nc))
        H[:2, :2] = Xd.T @ (p[:, None] * Xd) - md.T @ md
        for k in range(2):
            v = (np.bincount(cell_h, weights=ph * Xd[hrow, k], minlength=nc + 1) - np.bincount(cell_h, weights=ph * md[gi[hrow], k], minlength=nc + 1))[1:]
            H[k, 2:] = v; H[2:, k] = v
        C = np.diag(np.bincount(cell_h, weights=ph, minlength=nc + 1).astype(float))
        C -= np.bincount(cell_h[PM[0]] * (nc + 1) + cell_h[PM[1]], weights=ph[PM[0]] * ph[PM[1]], minlength=(nc + 1) ** 2).reshape(nc + 1, nc + 1)
        H[2:, 2:] = C[1:, 1:]
        step = np.linalg.solve(H + 1e-6 * np.eye(len(th)), g)
        if np.abs(step).max() > 2: step *= 2 / np.abs(step).max()
        th += step
        if np.abs(step).max() < 1e-10: break
    # sandwich with workers as clusters, as in utils/clogit.py
    rh = r[hrow]
    Sd = np.column_stack([np.bincount(ci, weights=r * Xd[:, k], minlength=nw) for k in range(2)])
    B = np.zeros_like(H)
    B[:2, :2] = Sd.T @ Sd
    for k in range(2):
        v = np.bincount(cell_h, weights=rh * Sd[ci[hrow], k], minlength=nc + 1)[1:]
        B[k, 2:] = v; B[2:, k] = v
    B[2:, 2:] = np.bincount(cell_h[PW[0]] * (nc + 1) + cell_h[PW[1]], weights=rh[PW[0]] * rh[PW[1]], minlength=(nc + 1) ** 2).reshape(nc + 1, nc + 1)[1:, 1:]
    Hinv = np.linalg.inv(H)
    V = Hinv @ B @ Hinv * nw / (nw - 1)
    return th[2:], np.sqrt(np.diag(V))[2:], th[:2], it + 1


def table(grid, te, Te):
    nt, nT = len(te) - 1, len(Te) - 1
    bt = np.searchsorted(te, tau[hrow], side='right') - 1; bT = np.searchsorted(Te, T[hrow], side='right') - 1
    cell_h = 1 + bT * nt + bt
    b, s, ctl, its = fit_cells(cell_h, nt * nT)
    print(f'{grid}: {nt} x {nT} cells, {its} iterations, controls {ctl[0]:.4f} {ctl[1]:.4f}', flush=True)
    yh, th_, Th_, xh = y[hrow], tau[hrow], T[hrow], x[hrow]
    rows = []
    for c in range(1, nt * nT + 1):
        iT, it_ = divmod(c - 1, nt); m = cell_h == c
        if not m.any(): continue
        rows.append({'grid': grid, 'years_away': lab(te, it_), 'years_spent': lab(Te, iT), 'tau_lo': te[it_], 'tau_hi': te[it_ + 1], 'T_lo': Te[iT], 'T_hi': Te[iT + 1],
                     'n_chosen': int(yh[m].sum()), 'n_options': int(m.sum()), 'mean_years_away': th_[m].mean(), 'mean_years_spent': Th_[m].mean(),
                     'geo_1plus_tau': np.exp(np.log1p(th_[m]).mean()), 'geo_1plus_T': np.exp(np.log1p(Th_[m]).mean()),
                     'OR': np.exp(b[c - 1]), 'ci_lo': np.exp(b[c - 1] - 1.96 * s[c - 1]), 'ci_hi': np.exp(b[c - 1] + 1.96 * s[c - 1]),
                     'OR_ratio_form': np.exp(A + D * xh[m].mean())})
    d = pd.DataFrame(rows)
    d['gap_pct'] = 100 * (d.OR_ratio_form / d.OR - 1)
    d['enough_returns'] = d.n_chosen >= MIN_RETURNS
    return d


# ---- check: the 24 cells of 150 (8 bins of tau x 3 classes of T) must come out as in 150's cells.csv
TAU150 = np.array([0, 1, 2, 3, 5, 8, 12, 20, np.inf]); CLS150 = np.array([0, 2.5, 5.5, np.inf])
chk = table('check', TAU150, CLS150)
ref = pd.read_csv(P150 / 'cells.csv'); ref = ref[ref.model == 'decay by stay class'].reset_index(drop=True)
assert len(ref) == len(chk) == 24 and (ref.n_chosen.to_numpy() == chk.n_chosen.to_numpy()).all()
cmp_ = pd.DataFrame({'stay_class': ref.stay_class, 'years_away': ref.years_away, 'OR_150': ref.OR, 'OR_177': chk.OR, 'ci_lo_150': ref.ci_lo, 'ci_lo_177': chk.ci_lo,
                     'ci_hi_150': ref.ci_hi, 'ci_hi_177': chk.ci_hi, 'ratio_form_150': ref.OR_ratio_form, 'ratio_form_177': chk.OR_ratio_form})
cmp_.to_csv(OUT / 'check_150.csv', index=False)
dev = max(np.abs(cmp_.OR_177 / cmp_.OR_150 - 1).max(), np.abs(cmp_.ci_lo_177 / cmp_.ci_lo_150 - 1).max(), np.abs(cmp_.ci_hi_177 / cmp_.ci_hi_150 - 1).max(),
          np.abs(cmp_.ratio_form_177 / cmp_.ratio_form_150 - 1).max())
print(f'check against 150: largest relative difference in OR, interval or kernel value {dev:.2e}', flush=True)
assert dev < 1e-5, 'the sparse estimator does not reproduce 150'

# ---- the two grids
grid = pd.concat([table(k, *v) for k, v in GRIDS.items()], ignore_index=True)
grid.to_csv(OUT / 'grid.csv', index=False)
summ = []
for k, d in grid.groupby('grid', sort=False):
    ok = d[d.enough_returns]; w = ok.n_chosen.to_numpy(float); ly = np.log(ok.OR.to_numpy())
    X = np.column_stack([np.ones(len(ok)), np.log(ok.geo_1plus_T), np.log(ok.geo_1plus_tau)])
    be = np.linalg.lstsq(X * np.sqrt(w)[:, None], ly * np.sqrt(w), rcond=None)[0]
    tot = np.sum(w * (ly - np.average(ly, weights=w)) ** 2)
    gap = ok.gap_pct.abs()
    summ.append({'grid': k, 'cells': len(d), f'cells_with_{MIN_RETURNS}_returns': len(ok), 'returns_in_these_cells': int(w.sum()), 'OR_min': ok.OR.min(), 'OR_max': ok.OR.max(),
                 'r2_of_kernel_on_log_OR': 1 - np.sum(w * (ly - np.log(ok.OR_ratio_form)) ** 2) / tot,
                 'free_fit_prefactor': np.exp(be[0]), 'free_fit_exponent_years_spent': be[1], 'free_fit_exponent_years_away': be[2],
                 'r2_of_free_fit_on_log_OR': 1 - np.sum(w * (ly - X @ be) ** 2) / tot,
                 'median_abs_gap_pct': gap.median(), 'p90_abs_gap_pct': gap.quantile(0.9), 'max_abs_gap_pct': gap.max(),
                 'share_of_cells_within_10pct': (gap <= 10).mean(), 'share_of_cells_within_20pct': (gap <= 20).mean(),
                 'share_of_returns_in_cells_within_20pct': w[(gap <= 20).to_numpy()].sum() / w.sum(), 'kernel_kappa': np.exp(A), 'kernel_zeta': D})
summ = pd.DataFrame(summ)
summ.to_csv(OUT / 'summary.csv', index=False)
pd.set_option('display.width', 250)
print(summ.T.to_string(float_format=lambda v: f'{v:.3f}'))
co = grid[grid.grid == 'coarse']
print(co.assign(v=np.where(co.enough_returns, co.OR.round(1), np.nan)).pivot(index='years_spent', columns='years_away', values='v')
      .reindex(index=[lab(GRIDS['coarse'][1], k) for k in range(7)], columns=[lab(GRIDS['coarse'][0], k) for k in range(9)]).to_string())

# ---- a quick look (not a figure for the paper): free estimates with the kernel's contours, and the gap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm, LinearSegmentedColormap
INK, MUTED = '#1a1a1a', '#6b6b6b'
SEQ = LinearSegmentedColormap.from_list('seq', ['#f3f6fb', '#c9d9ee', '#8fb1dc', '#4f83c2', '#1f5596', '#0b2f5e'])
DIV = LinearSegmentedColormap.from_list('div', ['#1f5596', '#8fb1dc', '#ededed', '#e8a26a', '#b5521a'])
te, Te = GRIDS['coarse']; X1 = 1 + np.where(np.isinf(te), 40, te); Y1 = 1 + np.where(np.isinf(Te), 25, Te)
nt, nT = len(te) - 1, len(Te) - 1
ORm = np.full((nT, nt), np.nan); GAPm = np.full((nT, nt), np.nan)
for r_ in co.itertuples():
    if r_.enough_returns:
        i_, j_ = int(np.searchsorted(Te, r_.T_lo)), int(np.searchsorted(te, r_.tau_lo))
        ORm[i_, j_] = r_.OR; GAPm[i_, j_] = r_.gap_pct
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(1, 2, figsize=(11.2, 4.6), constrained_layout=True)
pm = axs[0].pcolormesh(X1, Y1, ORm, cmap=SEQ, norm=LogNorm(4, 40), edgecolors='white', linewidth=1.2)
xx, yy = np.meshgrid(np.geomspace(1, 41, 200), np.geomspace(1, 26, 200))
cs = axs[0].contour(xx, yy, np.exp(A) * (yy / xx) ** D, levels=[5, 7, 10, 14, 20, 28], colors=INK, linewidths=0.8, linestyles='--')
axs[0].clabel(cs, fmt='%g', fontsize=7, inline=True)
pm2 = axs[1].pcolormesh(X1, Y1, GAPm, cmap=DIV, norm=TwoSlopeNorm(0, -35, 35), edgecolors='white', linewidth=1.2)
for ax, M, fmt, dark in ((axs[0], ORm, lambda v: f'{v:.0f}' if v >= 10 else f'{v:.1f}', lambda v: v > 13), (axs[1], GAPm, lambda v: f'{v:+.0f}', lambda v: abs(v) > 22)):
    for i_ in range(nT):
        for j_ in range(nt):
            if not np.isnan(M[i_, j_]):
                ax.text(np.sqrt(X1[j_] * X1[j_ + 1]), np.sqrt(Y1[i_] * Y1[i_ + 1]), fmt(M[i_, j_]), ha='center', va='center', fontsize=7.5, color='white' if dark(M[i_, j_]) else INK)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.minorticks_off()
    ax.set_xticks(X1[:-1]); ax.set_xticklabels([f'{v:g}' for v in te[:-1]]); ax.set_yticks(Y1[:-1]); ax.set_yticklabels([f'{v:g}' for v in Te[:-1]])
    ax.set_xlim(X1[0], X1[-1]); ax.set_ylim(Y1[0], Y1[-1])
    ax.set_xlabel('years since leaving the industry (bin edges)'); ax.set_ylabel('years spent there before (bin edges)')
axs[0].set_title('Return odds ratio, estimated freely in each cell\n(dashed: the two-parameter kernel)', fontsize=9.5, color=INK, loc='left')
axs[1].set_title('Kernel relative to the free estimate (%)\n(blue: kernel too low, orange: too high)', fontsize=9.5, color=INK, loc='left')
cb = fig.colorbar(pm, ax=axs[0], shrink=0.85, pad=0.02); cb.set_label('odds ratio', color=INK); cb.set_ticks([4, 6, 10, 20, 40]); cb.set_ticklabels(['4', '6', '10', '20', '40']); cb.ax.minorticks_off(); cb.outline.set_visible(False)
cb2 = fig.colorbar(pm2, ax=axs[1], shrink=0.85, pad=0.02); cb2.set_label('per cent', color=INK); cb2.outline.set_visible(False)
fig.savefig(OUT / 'kernel_grid.png', dpi=170, facecolor='white')
print('\nDONE ->', OUT)
