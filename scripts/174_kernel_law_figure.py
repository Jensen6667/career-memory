# -*- coding: utf-8 -*-
"""174: a sketch of the memory kernel as a law, for the main-text panel (the published figure is
drawn from the same table). Return odds ratios estimated freely in 24 cells of years since
leaving x length of stay (150_kernel_one_exponent, cells.csv) next to
    K = kappa * ((1 + T) / (1 + tau)) ** d
with kappa and d from the fit on all years (159 bootstrap table).
a  odds ratio against years since leaving, one series per length of stay, with the law
b  the same 24 cells against (1 + T) / (1 + tau): they fall on one line
Outputs: outputs/174_kernel_law_figure/{kernel_law.png, kernel_law.pdf, collapse.csv}"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import OUTPUTS

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

O = OUTPUTS
OUT = O / '174_kernel_law_figure'
OUT.mkdir(parents=True, exist_ok=True)
c = pd.read_csv(O / '150_kernel_one_exponent/cells.csv')
c = c[c.model == 'decay by stay class'].copy()
iv = pd.read_csv(O / '159_kernel_bootstrap/intervals.csv').set_index('quantity').estimate
kappa, d = iv['ratio/all_years/a'], iv['ratio/all_years/d']
c['ratio'] = c.geo_1plus_T / c.geo_1plus_tau
c['law'] = kappa * c.ratio ** d
ly, ll = np.log(c.OR), np.log(c.law)
r2 = 1 - ((ly - ll) ** 2).sum() / ((ly - ly.mean()) ** 2).sum()
slope, icpt = np.polyfit(np.log(c.ratio), ly, 1)
gap = (c.law / c.OR - 1).abs()
summ = pd.DataFrame([{'cells': len(c), 'ratio_min': c.ratio.min(), 'ratio_max': c.ratio.max(), 'OR_min': c.OR.min(), 'OR_max': c.OR.max(),
                      'kappa': kappa, 'd': d, 'r2_of_law_on_log_OR': r2, 'free_line_slope': slope, 'free_line_prefactor': np.exp(icpt),
                      'max_gap': gap.max(), 'median_gap': gap.median()}])
summ.to_csv(OUT / 'collapse.csv', index=False)
print(summ.T.to_string(header=False))

SC = [('stays up to 2 years', 'spent up to 2 years', '#0072B2', 'o', 0.86), ('3 to 5 years', '3 to 5 years', '#E69F00', 's', 1.12),
      ('6 years or more', '6 years or more', '#009E73', '^', 1.0)]
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'font.family': 'DejaVu Sans'})
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0))
for key, lab, col, mk, ymul in SC:
    q = c[c.stay_class == key].sort_values('mean_years_away')
    ax[0].plot(q.mean_years_away, q.law, color=col, lw=1.2, alpha=0.9)
    ax[0].errorbar(q.mean_years_away, q.OR, yerr=[q.OR - q.ci_lo, q.ci_hi - q.OR], fmt=mk, color=col, ms=3.6, lw=0.7,
                   mfc='white', mew=1.0, capsize=0)
    ax[0].text(q.mean_years_away.iloc[0] * 0.9, q.OR.iloc[0] * ymul, lab, color='#333333', fontsize=7, ha='right', va='center')
    ax[1].plot(q.ratio, q.OR, mk, color=col, ms=3.8, mfc='white', mew=1.0)
ax[0].set_xscale('log'); ax[0].set_yscale('log')
ax[0].set_xlim(0.12, 34); ax[0].set_ylim(3, 40)
ax[0].set_xticks([0.5, 1, 2, 5, 10, 25]); ax[0].set_xticklabels(['0.5', '1', '2', '5', '10', '25'])
ax[0].set_yticks([4, 8, 16, 32]); ax[0].set_yticklabels(['4', '8', '16', '32'])
ax[0].minorticks_off()
ax[0].set_xlabel('years since leaving the industry, $\\tau$'); ax[0].set_ylabel('return odds ratio')
ax[0].set_title('a  Free estimates (points) and the kernel (lines)', loc='left', fontsize=8)
x = np.geomspace(c.ratio.min() * 0.8, c.ratio.max() * 1.25, 50)
ax[1].plot(x, kappa * x ** d, color='#333333', lw=1.2, zorder=0)
ax[1].set_xscale('log'); ax[1].set_yscale('log')
ax[1].set_ylim(3, 40)
ax[1].set_xticks([0.1, 0.3, 1, 3]); ax[1].set_xticklabels(['0.1', '0.3', '1', '3'])
ax[1].set_yticks([4, 8, 16, 32]); ax[1].set_yticklabels(['4', '8', '16', '32'])
ax[1].minorticks_off()
ax[1].set_xlabel('$(1+T)\\,/\\,(1+\\tau)$'); ax[1].set_ylabel('return odds ratio')
ax[1].set_title('b  The same 24 estimates on one line', loc='left', fontsize=8)
ax[1].text(0.97, 0.08, f'$K = {kappa:.1f}\\,[(1+T)/(1+\\tau)]^{{{d:.2f}}}$\n$R^2$ = {r2:.2f} on the logarithm', transform=ax[1].transAxes,
           ha='right', va='bottom', fontsize=7.5, color='#333333')
fig.tight_layout(w_pad=2.0)
fig.savefig(OUT / 'kernel_law.png', dpi=220)
fig.savefig(OUT / 'kernel_law.pdf')
print('DONE ->', OUT)
