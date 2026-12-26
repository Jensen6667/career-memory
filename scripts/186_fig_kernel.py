# -*- coding: utf-8 -*-
"""186: main-text figure on the memory kernel (fig/fig_kernel.pdf, seven panels).
Drawn from the tables of the results pack (share/career_results_pack_v2/8_kernel); same size, fonts and
layout as the figure it replaces (183 x 118 mm). Every number printed on the figure is read from the tables.
usage: python scripts/186_fig_kernel.py      -> paper/fig/fig_kernel.{pdf,png}"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
try:
    from utils.figstyle import PACK, OBS, HIST, FIT, GREY, canvas, ax_mm, val, logticks, save
except ImportError:                        # run from the copy inside the results pack (9_figures/)
    from figstyle import PACK, OBS, HIST, FIT, GREY, canvas, ax_mm, val, logticks, save

K = PACK / '8_kernel'
law = pd.read_csv(K / 'kernel_law_collapse.csv').iloc[0]
KAPPA, ZETA = law.kappa, law.d
fig, W, H = canvas(183, 118)
Y1, H1, Y2, H2 = 65.5, 42.5, 10.5, 36.7
ORLIM, ORTICKS = (3, 60), [3, 5, 10, 20, 30]

# ---------------------------------------------------------------- a: odds ratio on the grid
ax = ax_mm(fig, W, H, 11.8, Y1, 42.5, H1, 'a', title='Odds ratio on a grid')
g = pd.read_csv(K / 'kernel_grid_sqrt2.csv')
NB = 10                                              # the first ten bins of each axis, 0 to 31 years
edges = 1 + np.append(np.sort(g.tau_lo_m.unique())[:NB], g.tau_hi_m[g.tau_bin == NB].iloc[0]) / 12
Z = np.full((NB, NB), np.nan)
for r in g[(g.tau_bin <= NB) & (g.T_bin <= NB) & (g.estimable == 1)].itertuples():
    Z[r.T_bin - 1, r.tau_bin - 1] = r.OR
mesh = ax.pcolormesh(edges, edges, Z, cmap='Blues', norm=LogNorm(4, 45), edgecolors='white', linewidth=0.5)
lim = (edges[0], edges[-1])
for kval, xo in ((40, 1.17), (20, 2.74), (10, 4.06), (5, 4.51)):       # label at this many octaves of 1 + tau
    m = (kval / KAPPA) ** (1 / ZETA)                                   # 1 + T = m (1 + tau)
    ax.plot(lim, [m * lim[0], m * lim[1]], color=FIT, lw=1.0)
    ax.text(2 ** xo, m * 2 ** xo, f'{kval}', color=FIT, fontsize=5.6, ha='center', va='center',
            bbox=dict(boxstyle='square,pad=0.15', fc='white', ec='none'))
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlim(*lim)
ax.set_ylim(*lim)
TK = [1, 2, 4, 8, 16, 32]
for axis in ('x', 'y'):
    (ax.set_xticks if axis == 'x' else ax.set_yticks)(TK)
    (ax.set_xticklabels if axis == 'x' else ax.set_yticklabels)([f'{t - 1}' for t in TK])
ax.minorticks_off()
ax.set_xlabel('years since leaving, $\\tau$')
ax.set_ylabel('years spent there, $T$', labelpad=2)
cax = fig.add_axes([56.6 / W, Y1 / H, 2.1 / W, H1 / H])
cb = fig.colorbar(mesh, cax=cax, extend='max', extendfrac=0.045)
cb.set_ticks([5, 10, 20, 40])
cb.set_ticklabels(['5', '10', '20', '40'])
cb.ax.minorticks_off()
cb.outline.set_linewidth(0.5)
cb.set_label('return odds ratio', fontsize=6.5, labelpad=2)

# ---------------------------------------------------------------- b: decay with time away
ax = ax_mm(fig, W, H, 82.6, Y1, 40.7, H1, 'b', title='Decay with time away')
st = pd.read_csv(K / 'kernel_by_stay_length.csv')
st = st[st.model == 'decay by stay class']
CLS = {'stays up to 2 years': ('o', 'white', '≤2 y'), '3 to 5 years': ('s', 'white', '3–5 y'), '6 years or more': ('o', OBS, '≥6 y')}
for c, (mk, fc, lab) in CLS.items():
    d = st[st.stay_class == c]
    ax.plot(d.mean_years_away, d.OR_ratio_form, color=FIT, lw=1.1, zorder=2)
    ax.errorbar(d.mean_years_away, d.OR, yerr=[d.OR - d.ci_lo, d.ci_hi - d.OR], color=OBS, ls='none', marker=mk, mfc=fc, mec=OBS,
                ms=3.2, elinewidth=0.7, zorder=3, label=lab)
top = st[st.stay_class == '6 years or more'].iloc[0]
low = st[st.stay_class == 'stays up to 2 years'].iloc[-1]
val(ax, top.mean_years_away, top.OR, f'{top.OR:.1f}', dx=11, dy=2)
val(ax, low.mean_years_away, low.OR, f'{low.OR:.1f}', dx=8, dy=-5)
ax.text(0.97, 0.93, '$K = \\kappa\\,[(1+T)/(1+\\tau)]^{\\zeta}$', transform=ax.transAxes, color=FIT, fontsize=6.5, ha='right', va='center')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlim(0.39, 40)
ax.set_ylim(*ORLIM)
logticks(ax, 'x', [1, 3, 10, 30])
logticks(ax, 'y', ORTICKS)
ax.set_xlabel('years since leaving, $\\tau$')
ax.set_ylabel('return odds ratio', labelpad=2)
leg = ax.legend(title='time spent, $T$', loc='lower left', fontsize=5.6, title_fontsize=5.6, borderaxespad=0.2,
                handletextpad=0.3, labelspacing=0.2)
leg._legend_box.align = 'left'

# ---------------------------------------------------------------- c: one combined variable
ax = ax_mm(fig, W, H, 139.4, Y1, 40.7, H1, 'c', title='One combined variable')
xr = np.array([0.069, 8.1])
ax.plot(xr, KAPPA * xr ** ZETA, color=FIT, lw=1.1, zorder=2)
for c, (mk, fc, lab) in CLS.items():
    d = st[st.stay_class == c]
    ax.plot(d.geo_1plus_T / d.geo_1plus_tau, d.OR, color=OBS, ls='none', marker=mk, mfc=fc, mec=OBS, ms=3.2, zorder=3)
ax.text(0.97, 0.06, f'$\\kappa$ = {KAPPA:.1f}\n$\\zeta$ = {ZETA:.2f}', transform=ax.transAxes, color=FIT, fontsize=5.6, ha='right',
        va='bottom', linespacing=1.0)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlim(*xr)
ax.set_ylim(*ORLIM)
logticks(ax, 'x', [0.1, 0.3, 1, 3])
logticks(ax, 'y', ORTICKS)
ax.set_xlabel('$(1+T)\\,/\\,(1+\\tau)$')
ax.set_ylabel('return odds ratio', labelpad=2)

# ---------------------------------------------------------------- d: order of stays
ax = ax_mm(fig, W, H, 12.0, Y2, 20.1, H2, 'd', title='Order')
sh = pd.read_csv(K / 'null_shuffled_order.csv').set_index('quantity').value
for x, q, fc in ((0, 'share_observed', OBS), (1, 'share_shuffled', 'white')):
    v = 100 * sh[q]
    ax.errorbar([x], [v], yerr=[[v - 100 * sh[q + '_lo']], [100 * sh[q + '_hi'] - v]], color=OBS, marker='o', mfc=fc, mec=OBS, elinewidth=0.7)
    val(ax, x, v, f'{v:.1f}', dy=9)
rnd = 100 * sh['share_if_chosen_at_random']
ax.axhline(rnd, color=HIST, lw=1.2)
ax.text(1.45, rnd - 0.7, 'at random', color=HIST, fontsize=5.6, ha='right', va='top')
ax.set_xlim(-0.5, 1.5)
ax.set_ylim(34.7, 60)
ax.set_yticks([40, 50, 60])
ax.set_xticks([0, 1])
ax.set_xticklabels(['observed', 'shuffled'])
ax.set_xlabel('order of stays')
ax.set_ylabel('returns to most recent (%)', labelpad=2)

# ---------------------------------------------------------------- e: years spent in between
ax = ax_mm(fig, W, H, 52.3, Y2, 34.4, H2, 'e', title='Time spent in between')
ab = pd.read_csv(K / 'null_back_to_A_by_years_in_B.csv')
ab = ab[ab.version == 'observed']
ax.axhline(1, color='#C9C9C9', lw=0.7, zorder=1)
SER = {'placebo, flow-matched': (GREY, 's', 'white', 'never held, similar flows'),
       'placebo, skill neighbour': (GREY, '^', 'white', 'never held, similar skills'),
       'back to A': (OBS, 'o', OBS, 'back to A')}
for o, (col, mk, fc, lab) in SER.items():
    d = ab[ab.outcome == o]
    ax.plot(d.mean_years_in_B, d.rel_to_first_bin, color=col, marker=mk, mfc=fc, mec=col, ms=3.0, zorder=3 if o == 'back to A' else 2)
d = ab[ab.outcome == 'back to A']
val(ax, d.mean_years_in_B.iloc[0], 1, f'{d.share.iloc[0]:.1%}', dx=3, dy=-7)
val(ax, d.mean_years_in_B.iloc[-1], d.rel_to_first_bin.iloc[-1], f'{d.share.iloc[-1]:.1%}', dx=-5, dy=-6.5)
ax.set_xscale('log')
ax.set_xlim(0.34, 31)
ax.set_ylim(d.rel_to_first_bin.min() - 0.08, 1.25)      # room for the label under the last point
logticks(ax, 'x', [1, 3, 10, 30])
ax.set_yticks([0.8, 1.0, 1.2])
ax.set_xlabel('years spent in B')
ax.set_ylabel('share relative to < 1 year', labelpad=2)
he = [Line2D([], [], color=col, ls='none', marker=mk, mfc=fc, mec=col, ms=3.0, label=lab)
      for col, mk, fc, lab in (SER['back to A'], SER['placebo, flow-matched'], SER['placebo, skill neighbour'])]
ax.legend(handles=he, loc='lower left', fontsize=5.2, borderaxespad=0.1, handletextpad=0.2, labelspacing=0.15)

# ---------------------------------------------------------------- f: exponent by group
ax = ax_mm(fig, W, H, 102.9, Y2, 32.8, H2, 'f')
gr = pd.read_csv(K / 'kernel_by_group.csv').sort_values('d').reset_index(drop=True)
fig.text((102.9 - 9 + 3.4) / W, (Y2 + H2 + 4.6 - 0.25) / H, f'Exponent in {len(gr)} groups', fontsize=6.5, va='top', ha='left')
x = np.arange(len(gr))
ax.axhspan(ZETA - 0.1, ZETA + 0.1, color='#EBEBEB', lw=0, zorder=0)
ax.axhline(0, color='#C9C9C9', lw=0.7, zorder=1)
ax.vlines(x, gr.d_lo, gr.d_hi, color='#B5B5B5', lw=0.6, zorder=2)
ax.plot(x, gr.d, color=OBS, ls='none', marker='o', ms=2.4, mew=0, zorder=4)
ax.axhline(ZETA, color=FIT, ls=(0, (4, 2)), lw=1.0, zorder=3)
ax.text(len(gr) - 3, ZETA - 0.165, f'all switches {ZETA:.2f}', color=FIT, fontsize=5.6, ha='right', va='top')
lowg = gr.iloc[0]
ax.annotate(f'{lowg.group_var.replace("_", " ")} {lowg.group.replace("-", "–")}', (0, lowg.d), xytext=(9, -1), textcoords='offset points',
            fontsize=5.6, va='center', ha='left', arrowprops=dict(arrowstyle='-', lw=0.4, color='#555555', shrinkA=1, shrinkB=2))
ax.set_xlim(-3, len(gr) + 2)
ax.set_ylim(-0.21, 0.80)
ax.set_yticks([0, 0.25, 0.5, 0.75])
ax.set_yticklabels(['0.00', '0.25', '0.50', '0.75'])
ax.set_xticks([])
ax.set_xlabel('groups, ordered by exponent', labelpad=7.5)
ax.set_ylabel('exponent $\\zeta$', labelpad=2)

# ---------------------------------------------------------------- g: prefactor by industry
ax = ax_mm(fig, W, H, 149.6, Y2, 30.5, H2, 'g', title='Pull of each industry')
ind = pd.read_csv(K / 'kernel_by_industry.csv')
ind = ind[ind.reported == 1].sort_values('prefactor_zeta_fixed').reset_index(drop=True)
x = np.arange(len(ind))
ax.axhline(ind.prefactor_zeta_fixed.median(), color='#C9C9C9', lw=0.7, zorder=1)
ax.plot(x, ind.prefactor_zeta_fixed, color=OBS, ls='none', marker='o', ms=2.4, mew=0, zorder=3)


def name(r):
    v = r.prefactor_zeta_fixed
    return f"{r.industry.split(' & ')[0]} {v:.0f}" if v >= 10 else f"{r.industry.split(' & ')[0]} {v:.1f}"


arrow = dict(arrowstyle='-', lw=0.4, color='#555555', shrinkA=1, shrinkB=2)
ax.annotate(name(ind.iloc[-1]), (x[-1], ind.prefactor_zeta_fixed.iloc[-1]), xytext=(-5, 4), textcoords='offset points', fontsize=5.6,
            va='center', ha='right')
ax.annotate(name(ind.iloc[-2]), (x[-2], ind.prefactor_zeta_fixed.iloc[-2]), xytext=(-6, -8.5), textcoords='offset points', fontsize=5.6,
            va='center', ha='right', arrowprops=arrow)
ax.annotate(name(ind.iloc[0]), (x[0], ind.prefactor_zeta_fixed.iloc[0]), xytext=(7, -1), textcoords='offset points', fontsize=5.6,
            va='center', ha='left', arrowprops=arrow)
ax.set_yscale('log')
ax.set_ylim(1.39, 394)
logticks(ax, 'y', [2, 10, 100])
ax.set_xlim(-3, len(ind) + 2)
ax.set_xticks([])
ax.set_xlabel(f'{len(ind)} industries, ordered', labelpad=7.5)
ax.set_ylabel('prefactor of the industry', labelpad=2)

print('wrote', save(fig, 'fig_kernel', __file__), f' (kappa {KAPPA:.3f}, zeta {ZETA:.4f})')
