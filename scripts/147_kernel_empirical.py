# -*- coding: utf-8 -*-
"""147: the empirical kernel. The single history indicator
is replaced by 15 indicators of the years since the industry was left
(single years 0-10, then 11-12, 13-15, 16-20, 21+); no functional form.
Menus carry the option's industry and two clocks:
  dates : destination start minus the end of the last spell there, in years (dates to the month)
  years : destination start year minus that spell's end year
Runs: all returns / without former-employer returns / without the first bin.
One row per earlier spell of every option is saved for the kernel fit (149).
Outputs: outputs/147_kernel_empirical/{kernel_bins.csv, summary.csv, menus.parquet,
hist.parquet, kernel_bins.png}"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import OUTPUTS
from utils.clogit import clogit
from utils.blocked import blocked_sets, redraw

import numpy as np
import pandas as pd

SRC = Path(os.environ.get('JOB_SPELL_DIR', OUTPUTS / '145_spells'))
OUT = Path(os.environ.get('JOB_KERNEL_OUT', OUTPUTS / '147_kernel_empirical'))
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.RandomState(0)
K = 9
EDGES = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 16, 21, np.inf])
LAB = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11-12', '13-15', '16-20', '21+']

mv = pd.read_parquet(SRC / 'switch20.parquet')
flows = pd.read_csv(SRC / 'flows_0824.csv')
dist = pd.read_csv(OUTPUTS / '106_dist_fix/dist_fixed.csv')[['i', 'j', 'd_asym_new']]
print(f'switches {len(mv):,}  workers {mv.PERSON_ID.nunique():,}', flush=True)

g = flows.merge(dist, on=['i', 'j'])
g = g[(g.i != g.j) & (g.F > 0) & (g.d_asym_new > 0)]
dest_by_i = {i: sub.j.to_numpy() for i, sub in g.groupby('i')}
dmap = {(r.i, r.j): r.d_asym_new for r in g.itertuples()}
dest_pop = g.groupby('j').F.sum().to_dict()

blk = blocked_sets(mv.PERSON_ID.to_numpy(), mv.nxt_sd.to_numpy(), mv.i.to_numpy())   # empty unless JOB_DROP_BLOCKED=1
rows, hist = [], []
for idx, r in enumerate(mv.itertuples()):
    i, j = r.i, r.j
    if i not in dest_by_i or (i, j) not in dmap:
        continue
    pool = dest_by_i[i]
    pool = pool[(pool != i) & (pool != j)]
    if len(pool) < 3:
        continue
    alts = redraw(rng.choice(pool, size=min(K, len(pool)), replace=False), pool, blk[idx])
    h = {}                                  # industry -> its earlier spells, in time order
    for p in (r.prior if r.prior is not None else []):
        if p['ind'] == i:
            continue
        ya = max((r.nxt_sd - p['ed']).days, 0) / 365.25
        yt = max((p['ed'] - p['sd']).days, 0) / 365.25
        ty = max(r.yr - p['ed'].year, 0)
        Ty = p['ed'].year - p['sd'].year
        h.setdefault(p['ind'], []).append((ya, yt, ty, Ty if Ty > 0 else 0.5, p['ek'],
                                           bool(p['sd_m']), bool(p['ed_m'])))
    for k in blk[idx]:                      # cannot be entered at this date, so not an industry to return to
        h.pop(k, None)
    recent = min(h, key=lambda k: h[k][-1][0]) if h else None
    for k, chosen in [(j, 1)] + [(a, 0) for a in alts]:
        d = dmap.get((i, k))
        if d is None:
            continue
        sp = h.get(k)
        if sp:
            ya, _, ty, _, ek, _, edm = sp[-1]
            rows.append((idx, r.PERSON_ID, r.yr, k, chosen, 1, np.log(d),
                         np.log(dest_pop.get(k, 1) + 1), ya, sum(s[1] for s in sp), ty, ek,
                         1 if k == recent else 0, bool(r.ret_fe), len(sp),
                         bool(r.nxt_sd_m) and edm))
            for n, s in enumerate(sp):
                hist.append((idx, k, n) + s)
        else:
            rows.append((idx, r.PERSON_ID, r.yr, k, chosen, 0, np.log(d),
                         np.log(dest_pop.get(k, 1) + 1), np.nan, 0.0, -1, '', 0,
                         bool(r.ret_fe), 0, False))
men = pd.DataFrame(rows, columns=['menu', 'person', 'yr', 'k', 'chosen', 'ret', 'ld', 'lpop',
                                  'years_away', 'years_spent', 'tau_y', 'ek', 'is_recent', 'fe',
                                  'n_sp', 'month_ok'])
del rows
men['ld_c'] = men.ld - men.ld.mean()
hist = pd.DataFrame(hist, columns=['menu', 'k', 's', 'ya', 'yt', 'tau_y', 'T_y', 'ek', 'sd_m', 'ed_m'])
men.to_parquet(OUT / 'menus.parquet')
hist.to_parquet(OUT / 'hist.parquet')
print(f'menus {men.menu.nunique():,}  options {len(men):,}  earlier spells {len(hist):,}', flush=True)

p146 = OUTPUTS / '146_spell_headline/menus.parquet'
if SRC == OUTPUTS / '145_spells' and p146.exists():
    old = pd.read_parquet(p146, columns=['menu', 'chosen', 'ret', 'years_away', 'ld'])
    same = (len(old) == len(men) and (old.menu.values == men.menu.values).all()
            and (old.chosen.values == men.chosen.values).all() and (old.ret.values == men.ret.values).all()
            and np.allclose(old.ld.values, men.ld.values)
            and np.allclose(old.years_away.fillna(-1).values, men.years_away.fillna(-1).values))
    print('menus identical to 146:', same, flush=True)
    del old

clock = {'dates': men.years_away.to_numpy(), 'years': men.tau_y.to_numpy().astype(float)}
has = men.ret.to_numpy() == 1
res, summ = [], []
for cname, tau in clock.items():
    b = np.full(len(men), -1)
    b[has] = np.searchsorted(EDGES, tau[has], side='right') - 1
    cols = [f'b{n}' for n in range(15)]
    X = pd.DataFrame({c: (b == n).astype(np.int8) for n, c in enumerate(cols)})
    df = pd.concat([men[['menu', 'person', 'chosen', 'fe', 'ld_c', 'lpop']], X], axis=1)
    df['bin'] = b
    df['tau'] = tau
    runs = {'all': df, 'no_former_employer': df[~df.fe]}
    d1 = df[df.bin != 0]
    runs['tau_ge_1'] = d1[d1.menu.isin(d1.menu[d1.chosen == 1])]
    for rname, d in runs.items():
        feats = [c for n, c in enumerate(cols) if not (rname == 'tau_ge_1' and n == 0)]
        th, se = clogit(d, feats + ['ld_c', 'lpop'])
        ch = d[(d.chosen == 1) & (d.bin >= 0)]
        n_ch = ch.groupby('bin').size()
        n_op = d[d.bin >= 0].groupby('bin').size()
        t_mean = ch.groupby('bin').tau.mean()
        for f, bb, s in zip(feats + ['ld_c', 'lpop'], th, se):
            n = int(f[1:]) if f.startswith('b') else -1
            res.append({'clock': cname, 'run': rname, 'feat': f, 'bin': LAB[n] if n >= 0 else '',
                        'tau_mean': t_mean.get(n, np.nan), 'n_chosen': n_ch.get(n, np.nan),
                        'n_options': n_op.get(n, np.nan), 'coef': bb, 'se': s, 'OR': np.exp(bb),
                        'ci_lo': np.exp(bb - 1.96 * s), 'ci_hi': np.exp(bb + 1.96 * s),
                        'menus': d.menu.nunique()})
        k1 = [x for x in res if x['clock'] == cname and x['run'] == rname and x['feat'].startswith('b')
              and x['feat'] != 'b0']
        o = np.array([x['OR'] for x in k1])
        t = np.array([x['tau_mean'] for x in k1])
        w = 1 / np.array([x['se'] for x in k1]) ** 2
        sl = np.polyfit(np.log(t), np.log(o), 1, w=np.sqrt(w))
        summ.append({'clock': cname, 'run': rname, 'menus': d.menu.nunique(),
                     'K_first_bin': next((x['OR'] for x in res if x['clock'] == cname and x['run'] == rname
                                          and x['feat'] == 'b0'), np.nan),
                     'K_1': o[0], 'K_5': o[4], 'K_10': o[9], 'K_21p': o[-1],
                     'steps_down_of_13': int((np.diff(o) < 0).sum()),
                     'loglog_slope_tau_ge_1': sl[0]})
        print(cname, rname, 'done', flush=True)
    del df, X, runs, d1
res = pd.DataFrame(res)
res.to_csv(OUT / 'kernel_bins.csv', index=False)
summ = pd.DataFrame(summ)
summ.to_csv(OUT / 'summary.csv', index=False)
print(summ.to_string(index=False, float_format=lambda v: f'{v:,.3f}'))
piv = res[res.feat.str.startswith('b')].pivot_table(index='bin', columns=['clock', 'run'], values='OR', sort=False)
print(piv.to_string(float_format=lambda v: f'{v:,.2f}'))

# quick look: K(tau) on log-log axes, dates clock
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=160)
style = {'all': ('#0072B2', 'o', 'all returns'),
         'no_former_employer': ('#D55E00', 's', 'without former-employer returns'),
         'tau_ge_1': ('#009E73', '^', 'without the first year')}
for rname, (col, mk, lab) in style.items():
    d = res[(res.clock == 'dates') & (res.run == rname) & res.feat.str.startswith('b')]
    ax.errorbar(d.tau_mean, d.OR, yerr=[d.OR - d.ci_lo, d.ci_hi - d.OR], color=col, marker=mk,
                ms=5, lw=1.5, capsize=2, label=lab)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel('years since the industry was left'); ax.set_ylabel('odds ratio of a held industry')
ax.set_xticks([0.5, 1, 2, 5, 10, 20]); ax.set_xticklabels(['0.5', '1', '2', '5', '10', '20'])
ax.set_yticks([5, 7, 10, 15, 20, 30]); ax.set_yticklabels(['5', '7', '10', '15', '20', '30'])
ax.minorticks_off()
ax.grid(True, color='#dddddd', lw=0.6); ax.set_axisbelow(True)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(OUT / 'kernel_bins.png')
print('\nDONE ->', OUT)
