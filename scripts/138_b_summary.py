# -*- coding: utf-8 -*-
"""138: robustness experiment B summary. Collects the main-text numbers from the canonical
sample (95F parts 0-1) and the three 136 shards (b1 = parts 2-3, b2 = 4-5, b3 = 6-7), the
drop-unemployed variant of the role analyses, and the re-seeded sequence reconstructions.
The exploration laws (industry and role) are re-estimated per sample directly from moves20.
Outputs: outputs/138_b_summary/{b_main_numbers.csv, b_yearly.csv, figR6_samples.png/.pdf}"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import OUTPUTS

import numpy as np
import pandas as pd
import duckdb

OUT = OUTPUTS / '138_b_summary'
OUT.mkdir(parents=True, exist_ok=True)
SAMPLES = [('canonical', ''), ('b1', '_b1'), ('b2', '_b2'), ('b3', '_b3')]


def or_of(res, model, feat):
    r = res[(res.model == model) & (res.feat == feat)]
    return float(r.OR.iloc[0]) if len(r) else np.nan


def laws(tag):
    """industry P_new(S) and role P_new(R) from the sampled switches (definitions as in Methods)"""
    p = (OUTPUTS / f'107_canonical{tag}' / 'moves20.parquet').as_posix()
    con = duckdb.connect()
    ind = con.execute(f"""
        SELECT len(list_distinct(list_append(coalesce(list_transform(prior, x -> x.ind), []::VARCHAR[]), i))) AS S,
               count(*) AS n,
               sum(CASE WHEN coalesce(list_contains(list_transform(prior, x -> x.ind), j), FALSE) OR j = i THEN 0 ELSE 1 END) AS k
        FROM read_parquet('{p}') GROUP BY 1""").df()
    rol = con.execute(f"""
        WITH m AS (
          SELECT nxt_role,
                 list_filter(list_transform(prior, x -> x.role), x -> x IS NOT NULL) AS pr, cur_role
          FROM read_parquet('{p}')
          WHERE cur_role IS NOT NULL AND nxt_role IS NOT NULL AND cur_role != nxt_role)
        SELECT len(list_distinct(list_append(pr, cur_role))) AS R, count(*) AS n,
               sum(CASE WHEN list_contains(list_append(pr, cur_role), nxt_role) THEN 0 ELSE 1 END) AS k
        FROM m GROUP BY 1""").df()
    out = {}
    for name, t, col, lo, hi in (('ind', ind, 'S', 2, 8), ('role', rol, 'R', 2, 5)):
        f = t[t[col].between(lo, hi)]
        c = np.polyfit(np.log(f[col]), np.log(f.k / f.n), 1, w=np.sqrt(f.n))
        out[f'{name}_rho'], out[f'{name}_gamma'] = float(np.exp(c[1])), float(-c[0])
    return out


rows, yearly = [], []
for name, tag in SAMPLES:
    res = pd.read_csv(OUTPUTS / f'126_boomerang_or{tag}' / 'results.csv')
    sh = pd.read_csv(OUTPUTS / f'126_boomerang_or{tag}' / 'shares.csv').iloc[0]
    eta = pd.read_csv(OUTPUTS / f'127_role_ladder_v2{tag}' / 'coefs.csv').set_index('fit')
    top1 = pd.read_csv(OUTPUTS / f'127_role_ladder_v2{tag}' / 'top1.csv').set_index('variant').top1
    wr = pd.read_csv(OUTPUTS / f'129_role_recency_w{tag}' / 'results.csv').set_index('definition').w_r
    wf = pd.read_csv(OUTPUTS / f'111_walkforward{tag}' / 'yearly.csv')
    yo = pd.read_csv(OUTPUTS / f'126_boomerang_or{tag}' / 'yearly_all.csv')
    yx = pd.read_csv(OUTPUTS / f'126_boomerang_or{tag}' / 'yearly_excl_boom.csv')
    r = {'sample': name, 'n_switches': int(sh.n_switches),
         'OR_return': or_of(res, 'all/canonical_gated', 'ret_g'),
         'OR_return_lo': float(res[(res.model == 'all/canonical_gated') & (res.feat == 'ret_g')].ci_lo.iloc[0]),
         'OR_return_hi': float(res[(res.model == 'all/canonical_gated') & (res.feat == 'ret_g')].ci_hi.iloc[0]),
         'OR_return_no_rejoin': or_of(res, 'excl_boom/canonical_gated', 'ret_g'),
         'share_rejoin': float(sh.share_boom_dest_all),
         'OR_yearly_min': yo.OR.min(), 'OR_yearly_max': yo.OR.max(),
         'OR_yearly_no_rejoin_min': yx.OR.min(), 'OR_yearly_no_rejoin_max': yx.OR.max()}
    for b in ('b_0_2', 'b_2_5', 'b_5_10', 'b_10p'):
        r[f'OR_{b}'] = or_of(res, 'all/decay_bands', b)
        r[f'OR_{b}_no_rejoin'] = or_of(res, 'excl_boom/decay_bands', b)
    r['OR_most_recent'] = or_of(res, 'all/recency_origin_excluded', 'ret_recent2')
    r['OR_earlier'] = or_of(res, 'all/recency_origin_excluded', 'ret_older2')
    r['w'] = float(sh.w_recency_origin_excluded)
    r['share_most_recent'] = float(sh.share_return_to_most_recent)
    for s in ('0-2', '3-5', '6+'):
        r[f'eta_{s}'] = float(eta.loc[s, 'eta']); r[f'eta_{s}_se'] = float(eta.loc[s, 'eta_se'])
    r['eta_pooled'] = float(eta.loc['pooled', 'eta'])
    r['role_top1_prevalence'] = float(top1.loc['occupancy only'])
    r['role_top1_stage_eta'] = float(top1.loc['+ ladder (stage eta)'])
    r['role_top1_memory'] = float(top1.loc['+ memory (mu)'])
    r['w_r'] = float(wr.loc['current_role_excluded'])
    r['walkforward_top1_min'] = wf.top1.min(); r['walkforward_top1_max'] = wf.top1.max()
    r['walkforward_size_top1_max'] = wf.size_top1.max(); r['walkforward_recent_top1_max'] = wf.recent_top1.max()
    r['walkforward_beats_both_every_year'] = bool(((wf.top1 > wf.size_top1) & (wf.top1 > wf.recent_top1)).all())
    r.update(laws(tag))
    rows.append(r)
    for _, y in yo.iterrows():
        yearly.append({'sample': name, 'yr': int(y.yr), 'OR': y.OR, 'variant': 'all'})
    for _, y in yx.iterrows():
        yearly.append({'sample': name, 'yr': int(y.yr), 'OR': y.OR, 'variant': 'no_rejoin'})
    for _, y in wf.iterrows():
        yearly.append({'sample': name, 'yr': int(y.yr), 'OR': y.top1, 'variant': 'walkforward_top1'})

# drop-unemployed variant (canonical sample, role analyses only)
eta = pd.read_csv(OUTPUTS / '127_role_ladder_v2_noUnemp/coefs.csv').set_index('fit')
top1 = pd.read_csv(OUTPUTS / '127_role_ladder_v2_noUnemp/top1.csv').set_index('variant').top1
wr = pd.read_csv(OUTPUTS / '129_role_recency_w_noUnemp/results.csv').set_index('definition').w_r
r = {'sample': 'canonical, unemployed dropped'}
for s in ('0-2', '3-5', '6+'):
    r[f'eta_{s}'] = float(eta.loc[s, 'eta']); r[f'eta_{s}_se'] = float(eta.loc[s, 'eta_se'])
r['eta_pooled'] = float(eta.loc['pooled', 'eta'])
r['role_top1_prevalence'] = float(top1.loc['occupancy only'])
r['role_top1_stage_eta'] = float(top1.loc['+ ladder (stage eta)'])
r['role_top1_memory'] = float(top1.loc['+ memory (mu)'])
r['w_r'] = float(wr.loc['current_role_excluded'])
rows.append(r)


# sequence reconstruction: canonical seed 7 + seeds 8-10
def replay_mae(d):
    cv = pd.read_csv(d / 'curves.csv')
    cv = cv[cv.n >= 500]
    return {'replay_fresh_MAE': (cv.edu_fresh - cv.real_fresh).abs().mean(),
            'replay_fresh_MAE_blind': (cv.nm_fresh - cv.real_fresh).abs().mean(),
            'replay_S_MAE': (cv.edu_S - cv.real_S).abs().mean(),
            'replay_S_MAE_blind': (cv.nm_S - cv.real_S).abs().mean(),
            'replay_Rm_MAE': (cv.edu_Rm - cv.real_R).abs().mean(),
            'replay_k_max': int(cv.k.max())}
for seed, d in [(7, OUTPUTS / '120_replay_edu')] + [(s, OUTPUTS / f'120_replay_edu_seed{s}') for s in (8, 9, 10)]:
    if (d / 'curves.csv').exists():
        rows.append({'sample': f'replay seed {seed}' + (' (canonical)' if seed == 7 else ''), **replay_mae(d)})

tab = pd.DataFrame(rows)
tab.to_csv(OUT / 'b_main_numbers.csv', index=False)
pd.DataFrame(yearly).to_csv(OUT / 'b_yearly.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 80)
print(tab.set_index('sample').T.round(3).to_string())
print('DONE ->', OUT)

# ---------------------------------------------------------------- figure
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
INK2, GRID = '#52514e', '#e4e3df'
COL = {'canonical': '#0b0b0b', 'b1': '#2a78d6', 'b2': '#eb6834', 'b3': '#1baf7a'}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'legend.frameon': False})
main = tab[tab['sample'].isin(COL)].set_index('sample')
fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))


def dots(ax, items, title, ylabel, log=False):
    xs = np.arange(len(items))
    for k, (s, c) in enumerate(COL.items()):
        vals = [main.loc[s, col] for _, col in items]
        ax.plot(xs + (k - 1.5) * 0.12, vals, 'o', color=c, ms=6, label=s if s != 'canonical' else 'original (parts 0–1)')
    ax.set_xticks(xs); ax.set_xticklabels([lab for lab, _ in items], fontsize=8)
    ax.set_title(title, loc='left', fontweight='bold'); ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale('log')
    ax.grid(axis='x', visible=False)


dots(axes[0, 0], [('all moves', 'OR_return'), ('no rejoin', 'OR_return_no_rejoin'),
                  ('most recent', 'OR_most_recent'), ('earlier', 'OR_earlier')],
     'a  Return odds ratios', 'odds ratio', log=True)
axes[0, 0].legend(fontsize=7.5, loc='lower left')
dots(axes[0, 1], [('<2 y', 'OR_b_0_2'), ('2–5 y', 'OR_b_2_5'), ('5–10 y', 'OR_b_5_10'), ('≥10 y', 'OR_b_10p'),
                  ('<2 y*', 'OR_b_0_2_no_rejoin'), ('2–5 y*', 'OR_b_2_5_no_rejoin'),
                  ('5–10 y*', 'OR_b_5_10_no_rejoin'), ('≥10 y*', 'OR_b_10p_no_rejoin')],
     'b  Time since exit (* = no rejoin)', 'odds ratio', log=True)
ax = axes[0, 2]
for k, (s, c) in enumerate(COL.items()):
    xs = np.arange(3) + (k - 1.5) * 0.12
    e = [main.loc[s, f'eta_{b}'] for b in ('0-2', '3-5', '6+')]
    se = [main.loc[s, f'eta_{b}_se'] for b in ('0-2', '3-5', '6+')]
    ax.errorbar(xs, e, yerr=1.96 * np.array(se), fmt='o', color=c, ms=6, capsize=0, lw=1.4)
u = tab[tab['sample'] == 'canonical, unemployed dropped'].iloc[0]
ax.plot(np.arange(3) + 0.3, [u['eta_0-2'], u['eta_3-5'], u['eta_6+']], 'D', mfc='white', mec=INK2, ms=6,
        label='original, unemployed dropped')
ax.axhline(0, color=INK2, lw=0.8)
ax.set_xticks(range(3)); ax.set_xticklabels(['≤2 earlier jobs', '3–5', '6+'])
ax.set_title('c  Role hierarchy coefficient η by stage (95% CI)', loc='left', fontweight='bold')
ax.legend(fontsize=7.5, loc='upper left'); ax.grid(axis='x', visible=False)
dots(axes[1, 0], [('industry γ', 'ind_gamma'), ('role γ', 'role_gamma'), ('w', 'w'), ('w_r', 'w_r')],
     'd  Exploration exponents and recency weights', 'value')
ax = axes[1, 1]
for k, (s, c) in enumerate(COL.items()):
    t = pd.DataFrame(yearly)
    t = t[(t['sample'] == s) & (t.variant == 'walkforward_top1')]
    ax.plot(t.yr, t.OR, '-o', color=c, ms=3.5, lw=1.4, label=s)
ax.set_title('e  Annual refit: top-1 destination accuracy', loc='left', fontweight='bold')
ax.set_xlabel('test year'); ax.set_ylabel('top-1 accuracy')
ax = axes[1, 2]
rp = tab[tab['sample'].str.startswith('replay')].reset_index(drop=True)
labs = [s.replace('replay ', '').replace(' (canonical)', '\n(original)') for s in rp['sample']]
xs = np.arange(len(rp))
ax.bar(xs - 0.2, rp.replay_fresh_MAE, 0.38, color='#2a78d6', label='history-dependent model')
ax.bar(xs + 0.2, rp.replay_fresh_MAE_blind, 0.38, color='#c3c2b7', label='history-blind model')
for x, v1, v2 in zip(xs, rp.replay_fresh_MAE, rp.replay_fresh_MAE_blind):
    ax.text(x - 0.2, v1 + 0.004, f'{v1:.3f}', ha='center', fontsize=7.5, color=INK2)
    ax.text(x + 0.2, v2 + 0.004, f'{v2:.3f}', ha='center', fontsize=7.5, color=INK2)
ax.set_xticks(xs); ax.set_xticklabels(labs, fontsize=8)
ax.set_title('f  Sequence reconstruction, 120k workers per seed', loc='left', fontweight='bold')
ax.set_ylabel('MAE in exploration share'); ax.set_ylim(0, 0.30); ax.legend(fontsize=7.5, loc='upper center', ncol=2); ax.grid(axis='x', visible=False)
fig.suptitle('Robustness B: main estimates re-run on three disjoint 20% person samples (b1–b3) and three replay seeds',
             x=0.01, ha='left', fontsize=12, fontweight='bold')
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(OUT / 'figR6_samples.png', dpi=200, bbox_inches='tight', facecolor='white')
fig.savefig(OUT / 'figR6_samples.pdf', bbox_inches='tight', facecolor='white')
print('saved figR6_samples')
