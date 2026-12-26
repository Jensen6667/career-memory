# -*- coding: utf-8 -*-
"""150: one exponent, for the form chosen in 149:
  odds ratio = k * ((1+T)/(1+tau))^d  (T = years spent in the industry, tau = years
since it was left). The form makes two predictions, checked here against free cells:
  (i)  the decay with years away has the same slope for short, medium and long stays
       (cells: 8 bins of years away x 3 classes of years spent);
  (ii) at 2-5 years away the odds ratio rises with years spent, with that same slope
       (cells: 8 bins of years spent).
All switches of 147's choice sets (2008-2024), conditional logit, errors clustered by worker.
Outputs: outputs/150_kernel_one_exponent/{params.csv, cells.csv, one_exponent.png}"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import OUTPUTS
from utils.clogit import clogit

import numpy as np
import pandas as pd

SRC = Path(os.environ.get('JOB_KERNEL_OUT', OUTPUTS / '147_kernel_empirical'))
OUT = OUTPUTS / '150_kernel_one_exponent'
OUT.mkdir(parents=True, exist_ok=True)
TAU_E = np.array([0, 1, 2, 3, 5, 8, 12, 20, np.inf])
TAU_L = ['<1', '1-2', '2-3', '3-5', '5-8', '8-12', '12-20', '20+']
CLS_E = np.array([0, 2.5, 5.5, np.inf])
CLS_L = ['stays up to 2 years', '3 to 5 years', '6 years or more']
T_E = np.array([0, 0.5, 1, 2, 3, 5, 8, 12, np.inf])
T_L = ['<0.5', '0.5-1', '1-2', '2-3', '3-5', '5-8', '8-12', '12+']

men = pd.read_parquet(SRC / 'menus.parquet', columns=['menu', 'person', 'chosen', 'ret', 'ld_c', 'lpop',
                                                       'years_away', 'years_spent'])
has = men.ret.to_numpy() == 1
tau = np.where(has, men.years_away.to_numpy(), 0.0)
T = np.where(has, men.years_spent.to_numpy(), 0.0)
x = np.where(has, np.log1p(T) - np.log1p(tau), 0.0)
base = men[['menu', 'person', 'chosen', 'ld_c', 'lpop']].copy()
params, cells = [], []


def fit(name, cols):
    df = pd.concat([base, pd.DataFrame(cols)], axis=1)
    feats = list(cols) + ['ld_c', 'lpop']
    th, se = clogit(df, feats)
    print(name, 'done', flush=True)
    return dict(zip(feats, zip(th, se)))


# the chosen form, and the same with separate exponents on T and tau
r = fit('ratio', {'ret': has.astype(float), 'x': x})
a, d = r['ret'][0], r['x'][0]
for k, (b, s) in r.items():
    params.append({'model': 'ratio', 'param': k, 'coef': b, 'se': s})
r2 = fit('log-linear', {'ret': has.astype(float), 'lnT': np.where(has, np.log1p(T), 0.0),
                        'lntau': np.where(has, np.log1p(tau), 0.0)})
for k, (b, s) in r2.items():
    params.append({'model': 'log-linear', 'param': k, 'coef': b, 'se': s})
pd.DataFrame(params).to_csv(OUT / 'params.csv', index=False)
print(pd.DataFrame(params).to_string(index=False), flush=True)


def add_cells(model, res, masks, labels):
    for nm, m, lab in zip(res, masks, labels):
        b, s = res[nm]
        ch = m & (men.chosen.to_numpy() == 1)
        cells.append({'model': model, **lab, 'n_chosen': int(ch.sum()), 'n_options': int(m.sum()),
                      'mean_years_away': tau[m].mean(), 'mean_years_spent': T[m].mean(),
                      'geo_1plus_tau': np.exp(np.log1p(tau[m]).mean()), 'geo_1plus_T': np.exp(np.log1p(T[m]).mean()),
                      'OR': np.exp(b), 'ci_lo': np.exp(b - 1.96 * s), 'ci_hi': np.exp(b + 1.96 * s),
                      'OR_ratio_form': np.exp(a + d * x[m].mean())})


# (i) years away x class of years spent
tb = np.searchsorted(TAU_E, tau, side='right') - 1
cb = np.searchsorted(CLS_E, T, side='right') - 1
cols, masks, labels = {}, [], []
for c in range(3):
    for t in range(8):
        m = has & (tb == t) & (cb == c)
        cols[f'c{c}_t{t}'] = m.astype(float)
        masks.append(m)
        labels.append({'stay_class': CLS_L[c], 'years_away': TAU_L[t], 'years_spent': ''})
res = fit('cells: years away x stay class', cols)
add_cells('decay by stay class', {k: v for k, v in res.items() if k in cols}, masks, labels)

# (ii) years spent at 2-5 years away (other held industries: one indicator per bin of years away)
mid = has & (tau >= 2) & (tau < 5)
Tb = np.searchsorted(T_E, T, side='right') - 1
cols, masks, labels = {}, [], []
for n in range(8):
    m = mid & (Tb == n)
    cols[f'T{n}'] = m.astype(float)
    masks.append(m)
    labels.append({'stay_class': '', 'years_away': '2-5', 'years_spent': T_L[n]})
other = {}
for t in (0, 1, 4, 5, 6, 7):
    other[f'o{t}'] = (has & ~mid & (tb == t)).astype(float)
res = fit('cells: years spent at 2-5 years away', {**cols, **other})
add_cells('years spent at 2-5 years away', {k: v for k, v in res.items() if k in cols}, masks, labels)
cells = pd.DataFrame(cells)
cells.to_csv(OUT / 'cells.csv', index=False)
print(cells.drop(columns=['n_options', 'geo_1plus_tau', 'geo_1plus_T']).to_string(index=False,
      float_format=lambda v: f'{v:.2f}'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), dpi=160)
ax = axs[0]
tt = np.geomspace(0.3, 30, 60)
for c, (col, mk) in enumerate((('#0072B2', 'o'), ('#D55E00', 's'), ('#009E73', '^'))):
    dd = cells[cells.stay_class == CLS_L[c]]
    ax.errorbar(dd.mean_years_away, dd.OR, yerr=[dd.OR - dd.ci_lo, dd.ci_hi - dd.OR], color=col, marker=mk,
                ms=5, lw=0, elinewidth=1.2, capsize=2, label=CLS_L[c])
    gT = np.exp(np.log1p(T[has & (cb == c)]).mean())
    ax.plot(tt, np.exp(a) * (gT / (1 + tt)) ** d, color=col, lw=1.5)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xticks([0.5, 1, 2, 5, 10, 20]); ax.set_xticklabels(['0.5', '1', '2', '5', '10', '20'])
ax.set_yticks([3, 5, 10, 20, 40]); ax.set_yticklabels(['3', '5', '10', '20', '40'])
ax.set_xlabel('years since the industry was left'); ax.set_ylabel('odds ratio of a held industry')
ax.set_title(f'Points: free cells. Lines: one exponent, d = {d:.2f}', fontsize=10, loc='left')
ax.legend(frameon=False, fontsize=9)
ax = axs[1]
dd = cells[cells.model == 'years spent at 2-5 years away']
ax.errorbar(dd.mean_years_spent, dd.OR, yerr=[dd.OR - dd.ci_lo, dd.ci_hi - dd.OR], color='#0072B2', marker='o',
            ms=5, lw=0, elinewidth=1.2, capsize=2, label='free cells')
TT = np.geomspace(0.15, 25, 60)
gtau = np.exp(np.log1p(tau[mid]).mean())
ax.plot(TT, np.exp(a) * ((1 + TT) / gtau) ** d, color='#0072B2', lw=1.5, label='one exponent')
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xticks([0.25, 0.5, 1, 2, 5, 10, 20]); ax.set_xticklabels(['0.25', '0.5', '1', '2', '5', '10', '20'])
ax.set_yticks([5, 7, 10, 15, 20, 30]); ax.set_yticklabels(['5', '7', '10', '15', '20', '30'])
ax.set_xlabel('years spent in the industry'); ax.set_ylabel('odds ratio, left 2 to 5 years ago')
ax.set_title('Same exponent, years spent', fontsize=10, loc='left')
ax.legend(frameon=False, fontsize=9)
for ax in axs:
    ax.minorticks_off()
    ax.grid(True, color='#e5e5e5', lw=0.6); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / 'one_exponent.png')
print('\nDONE ->', OUT)
