# -*- coding: utf-8 -*-
"""185: main-text figure on returns to earlier industries (fig/fig_memory.pdf, six panels).
Drawn from the tables of the results pack (share/career_results_pack_v2/2_memory); same size, fonts and
layout as the figure it replaces (183 x 122 mm). Every number printed on the figure is read from the tables.
usage: python scripts/185_fig_memory.py      -> paper/fig/fig_memory.{pdf,png}"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
try:
    from utils.figstyle import PACK, OBS, HIST, FIT, canvas, ax_mm, val, logticks, save
except ImportError:                        # run from the copy inside the results pack (9_figures/)
    from figstyle import PACK, OBS, HIST, FIT, canvas, ax_mm, val, logticks, save

M = PACK / '2_memory'
SMP = ('all_switches', 'excluding_former_employer')
FACE = {SMP[0]: OBS, SMP[1]: 'white'}
ORLIM, ORTICKS = (2.6, 24), [3, 5, 10, 20]
H1 = [Line2D([], [], color=OBS, marker='o', mfc=OBS, mec=OBS, label='all switches'),
      Line2D([], [], color=OBS, marker='o', mfc='white', mec=OBS, label='excl. former employer')]

orr = pd.read_csv(M / 'return_odds_ratios.csv')
fig, W, H = canvas(183, 122)
Y1, Y2, HA = 71.5, 10.5, 42.3


def errs(d):
    return [d.OR - d.ci_lo, d.ci_hi - d.OR]


def oraxis(ax, label='return odds ratio'):
    ax.set_yscale('log')
    ax.set_ylim(*ORLIM)
    logticks(ax, 'y', ORTICKS)
    ax.set_ylabel(label, labelpad=2)


# ---------------------------------------------------------------- a: by year
ax = ax_mm(fig, W, H, 12.0, Y1, 40.5, HA, 'a', title='Return odds ratio by year')
yr = pd.read_csv(M / 'return_odds_ratio_yearly.csv')
pooled = {s: orr[(orr.model == 'main') & (orr.term == 'history') & (orr['sample'] == s)].OR.iloc[0] for s in SMP}
for s in SMP:
    d = yr[yr['sample'] == s].sort_values('destination_year')
    ax.fill_between(d.destination_year, d.ci_lo, d.ci_hi, color='#D9D9D9', lw=0, zorder=1)
    ax.axhline(pooled[s], color=FIT, ls=(0, (4, 2)), lw=0.9, zorder=2)
    ax.plot(d.destination_year, d.OR, color=OBS, marker='o', mfc=FACE[s], mec=OBS, ms=3.2, zorder=3)
ax.text(2007.6, pooled[SMP[0]] * 1.045, f'{pooled[SMP[0]]:.2f}', color=FIT, fontsize=5.6, va='bottom', ha='left')
ax.text(2007.6, pooled[SMP[1]] / 1.045, f'{pooled[SMP[1]]:.2f}', color=FIT, fontsize=5.6, va='top', ha='left')
oraxis(ax)
ax.set_xlim(2007.2, 2024.8)
ax.set_xticks([2008, 2016, 2024])
ax.set_xlabel('year of the switch')
ax.legend(handles=H1, loc='lower left', fontsize=5.6, borderaxespad=0.2, handletextpad=0.5, labelspacing=0.25)

# ---------------------------------------------------------------- b: preference control
ax = ax_mm(fig, W, H, 71.6, Y1, 28.6, HA, 'b', title='Preference control')
pc = pd.read_csv(M / 'preference_controls_second_sample.csv')
pc = pc[pc.term == 'history_no_exit_requirement']
for s in SMP:
    d = pc[pc['sample'] == s].set_index('model').loc[['history_no_exit_requirement', 'history_no_exit_requirement + later_entry']]
    ax.errorbar([0, 1], d.OR, yerr=errs(d), color=OBS, marker='o', mfc=FACE[s], mec=OBS, elinewidth=0.7, zorder=3)
    up = s == SMP[0]
    for x, v in zip((0, 1), d.OR):
        val(ax, x, v, f'{v:.2f}', dy=7 if up else -7)
oraxis(ax, None)
ax.set_xlim(-0.6, 1.6)
ax.set_xticks([0, 1])
ax.set_xticklabels(['without', 'with'])
ax.set_xlabel('later-entry indicator')

# ---------------------------------------------------------------- c: role memory
ax = ax_mm(fig, W, H, 119.1, Y1, 24.7, HA, 'c', title='Role memory')
sr = pd.read_csv(M / 'same_role_premium.csv')
d = sr[sr.model == 'changer_split'].set_index('feature').loc[['ret_same_role', 'ret_diff_role']]
ax.errorbar([0, 1], d.OR, yerr=[d.OR - d.OR_lo, d.OR_hi - d.OR], color=OBS, marker='o', mfc=OBS, elinewidth=0.7)
val(ax, 0, d.OR.iloc[0], f'{d.OR.iloc[0]:.1f}', dx=9, dy=3)
val(ax, 1, d.OR.iloc[1], f'{d.OR.iloc[1]:.1f}', dx=0, dy=7)
oraxis(ax, 'odds ratio')
ax.set_xlim(-0.6, 1.6)
ax.set_xticks([0, 1])
ax.set_xticklabels(['same role', 'other role'])
ax.set_xlabel('industry return')

ax = ax_mm(fig, W, H, 160.6, Y1, 12.2, HA)
ra = pd.read_csv(M / 'role_return_audit.csv').set_index('metric')
r_or = float(ra.loc['OR_is_role_return_gated', 'value'])
lo, hi = [float(x) for x in ra.loc['OR_is_role_return_gated', 'notes'].split('95% CI ')[1].split(';')[0].split('-')]
ax.errorbar([0], [r_or], yerr=[[r_or - lo], [hi - r_or]], color=OBS, marker='o', mfc=OBS, elinewidth=0.7)
val(ax, 0, r_or, f'{r_or:.1f}', dy=8)
ax.set_yscale('log')
ax.set_ylim(2.85, 7.0)
logticks(ax, 'y', [3, 4, 5, 6])
ax.set_ylabel('odds ratio', labelpad=2)
ax.set_xlim(-1, 1)
ax.set_xticks([])
ax.set_xlabel('role return', labelpad=14.9)

# ---------------------------------------------------------------- d: time away and order
ax = ax_mm(fig, W, H, 12.0, Y2, 30.1, HA, 'd', title='Time away and order')
BANDS = ['history_left_0_2y', 'history_left_2_5y', 'history_left_5_10y', 'history_left_10y_plus']
for model, ls in (('decay_by_years_away', '-'), ('decay_by_years_away_exposure_adjusted', (0, (3, 1.6)))):
    for s in SMP:
        d = orr[(orr.model == model) & (orr['sample'] == s)].set_index('term').loc[BANDS]
        eb = ax.errorbar(range(4), d.OR, yerr=errs(d), color=OBS, marker='o', mfc=FACE[s], mec=OBS, elinewidth=0.7, zorder=3)
        eb[0].set_linestyle(ls)
        if model == 'decay_by_years_away':
            if s == SMP[0]:
                val(ax, 0, d.OR.iloc[0], f'{d.OR.iloc[0]:.1f}', dx=10, dy=1)
                val(ax, 3, d.OR.iloc[3], f'{d.OR.iloc[3]:.1f}', dx=2, dy=7)
            else:
                val(ax, 0, d.OR.iloc[0], f'{d.OR.iloc[0]:.1f}', dx=-2, dy=-7.5)
                val(ax, 3, d.OR.iloc[3], f'{d.OR.iloc[3]:.1f}', dx=9, dy=0)
ax.text(0.03, 0.035, 'adjusted for\ntime spent', transform=ax.transAxes, fontsize=5.6, va='bottom', ha='left', linespacing=0.95)
oraxis(ax)
ax.set_xlim(-0.45, 3.45)
ax.set_xticks(range(4))
ax.set_xticklabels(['<2', '2–5', '5–10', '10+'])
ax.set_xlabel('years since leaving')

ax = ax_mm(fig, W, H, 45.4, Y2, 12.9, HA)
for s in SMP:
    d = orr[(orr.model == 'recency') & (orr['sample'] == s)].set_index('term').loc[['history_most_recent', 'history_older']]
    ax.errorbar([0, 1], d.OR, yerr=errs(d), color=OBS, marker='o', mfc=FACE[s], mec=OBS, elinewidth=0.7, zorder=3)
    if s == SMP[0]:
        val(ax, 0, d.OR.iloc[0], f'{d.OR.iloc[0]:.1f}', dx=8, dy=3)
        val(ax, 1, d.OR.iloc[1], f'{d.OR.iloc[1]:.1f}', dx=5, dy=6)
ax.set_yscale('log')
ax.set_ylim(*ORLIM)
ax.set_yticks([])
ax.minorticks_off()
ax.spines['left'].set_visible(False)
ax.set_xlim(-0.6, 1.6)
ax.set_xticks([0, 1])
ax.set_xticklabels(['most\nrecent', 'earlier'], linespacing=0.9)

# ---------------------------------------------------------------- e: by order of leaving
ax = ax_mm(fig, W, H, 77.8, Y2, 40.5, HA, 'e', title='Return by order of leaving')
rk = pd.read_csv(M / 'return_by_recency_rank.csv')
rk = rk[rk.universe == 'two_or_more_returnable']
x = np.arange(1, 6)
for s in SMP:
    d = rk[rk['sample'] == s]
    se = np.sqrt(d.share_chosen * (1 - d.share_chosen) / d.n_candidates)
    ax.errorbar(x, 100 * d.share_chosen, yerr=196 * se, color=OBS, marker='o', mfc=FACE[s], mec=OBS, elinewidth=0.7, zorder=3)
d = rk[rk['sample'] == SMP[0]]
ax.plot(x, 100 * d.share_uniform, color=HIST, lw=1.2, zorder=2)
ax.plot([1], [100 * d.share_uniform.iloc[0]], color=HIST, marker='o', ms=2.2, zorder=2)
ax.annotate(f'{100 * d.share_chosen.iloc[0]:.0f}%', (1, 100 * d.share_chosen.iloc[0]), xytext=(9, 4), textcoords='offset points',
            fontsize=5.6, va='center', ha='left', arrowprops=dict(arrowstyle='-', lw=0.4, color='#555555', shrinkA=0, shrinkB=2))
ax.annotate(f'{100 * d.share_uniform.iloc[0]:.0f}%', (1, 100 * d.share_uniform.iloc[0]), xytext=(-1, -10), textcoords='offset points',
            fontsize=5.6, va='center', ha='center', color=HIST, arrowprops=dict(arrowstyle='-', lw=0.4, color=HIST, shrinkA=0, shrinkB=1))
ax.set_ylim(0, 69.5)
ax.set_yticks([0, 20, 40, 60])
ax.set_xlim(0.52, 5.48)
ax.set_xticks(x)
ax.set_xticklabels(['1', '2', '3', '4', '5+'])
ax.set_xlabel('order of leaving (1 = most recent)')
ax.set_ylabel('probability of return to it (%)', labelpad=2)
ax.legend(handles=H1 + [Line2D([], [], color=HIST, lw=1.2, label='at random')], loc='upper right', fontsize=5.6,
          borderaxespad=0.1, handletextpad=0.5, labelspacing=0.2)

# ---------------------------------------------------------------- f: by share of earlier time
ax = ax_mm(fig, W, H, 138.4, Y2, 40.5, HA, 'f', title='Return by time spent')
ts = pd.read_csv(M / 'return_by_tenure_share.csv')
ax.plot([0, 100], [0, 100], color=FIT, ls=(0, (4, 2)), lw=1.0, zorder=1)
d = ts[ts['sample'] == SMP[0]]
ax.plot(100 * d.f_mean, 100 * d.share_uniform, color=HIST, lw=1.2, zorder=2)
for s in SMP:
    e = ts[ts['sample'] == s]
    se = np.sqrt(e.share_chosen * (1 - e.share_chosen) / e.n_candidates)
    ax.errorbar(100 * e.f_mean + (0 if s == SMP[0] else 1.6), 100 * e.share_chosen, yerr=196 * se, color=OBS, ls='none', marker='o',
                mfc=FACE[s], mec=OBS, elinewidth=0.7, zorder=3)
ax.annotate(f'{100 * d.share_chosen.iloc[0]:.0f}%', (100 * d.f_mean.iloc[0], 100 * d.share_chosen.iloc[0]), xytext=(16, -14),
            textcoords='offset points', fontsize=5.6, va='center', ha='left',
            arrowprops=dict(arrowstyle='-', lw=0.4, color='#555555', shrinkA=0, shrinkB=3))
ax.annotate(f'{100 * d.share_chosen.iloc[-1]:.0f}%', (100 * d.f_mean.iloc[-1], 100 * d.share_chosen.iloc[-1]), xytext=(-4, 12),
            textcoords='offset points', fontsize=5.6, va='center', ha='center',
            arrowprops=dict(arrowstyle='-', lw=0.4, color='#555555', shrinkA=0, shrinkB=3))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_xlabel('share of earlier time in the industry (%)')
ax.set_ylabel('probability of return to it (%)', labelpad=2)
HF = [Line2D([], [], color=OBS, ls='none', marker='o', mfc=OBS, mec=OBS, label='all switches'),
      Line2D([], [], color=OBS, ls='none', marker='o', mfc='white', mec=OBS, label='excl. former employer'),
      Line2D([], [], color=FIT, ls=(0, (4, 2)), lw=1.0, label='in proportion to time'),
      Line2D([], [], color=HIST, lw=1.2, label='at random')]
ax.legend(handles=HF, loc='upper left', fontsize=5.6, borderaxespad=0.1, handletextpad=0.5, labelspacing=0.2)

print('wrote', save(fig, 'fig_memory', __file__))
