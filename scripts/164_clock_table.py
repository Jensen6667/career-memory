# -*- coding: utf-8 -*-
"""164: exploration against career age and against S (102_role/v1_clock.csv, pack file
1_exploration/breadth_vs_career_age.csv). The archived table had no script; this one
reproduces its counts on the old extract.
Sample: industry switches of the 5% dated extract, 0 <= career age <= 60 (years from the worker's
first job start to the destination start); S = distinct industries before the switch, origin
included. Logits on 1.5M switches drawn at random, standard errors clustered by worker.
Default OUTPUTS: compares with the archived table, writes nothing. JOB_OUTPUTS_DIR=outputs_clean:
writes the table for the cleaned records."""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import ROOT, OUTPUTS

import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm

CLEAN = OUTPUTS.name != 'outputs'
SRC = (OUTPUTS / '95_e4_dated/moves_dated.parquet').as_posix()
AGE_L = ['0-2', '2-5', '5-10', '10-15', '15-20', '20+']
d = duckdb.sql(f"""
  SELECT PERSON_ID AS pid,
         len(list_distinct(list_append(coalesce(list_transform(prior, lambda x: x.ind), []::VARCHAR[]), i))) AS S,
         (NOT coalesce(list_contains(list_transform(prior, lambda x: x.ind), j), FALSE))::INT AS fresh,
         date_diff('day', least(coalesce(list_min(list_transform(prior, lambda x: x.sd)), sd), sd), nxt_sd) / 365.25 AS age
  FROM read_parquet('{SRC}') WHERE j != i AND sd IS NOT NULL AND nxt_sd IS NOT NULL""").df()
d = d[(d.age >= 0) & (d.age <= 60)].reset_index(drop=True)
print(f'switches {len(d):,}')
d['ab'] = pd.cut(d.age, [0, 2, 5, 10, 15, 20, 61], right=False, labels=AGE_L).astype(str)
d['sb'] = np.where(d.S >= 5, '5+', d.S.astype(str))
rows = []


def add(section, band, g, **kw):
    rows.append({'section': section, 'band': band, 'n': float(len(g)), 'p_new': g.fresh.mean(),
                 'mean_age': g.age.mean(), **kw})


def wls(x, y, w):
    b = np.polyfit(x, y, 1, w=np.sqrt(w))
    r = y - np.polyval(b, x)
    return b[0], np.exp(b[1]), 1 - (w * r ** 2).sum() / (w * (y - np.average(y, weights=w)) ** 2).sum()


for a in AGE_L:
    g = d[d.ab == a]; add('age_marginal', a, g, mean_S=g.S.mean())
for s in range(1, 10):
    g = d[d.S == s] if s < 9 else d[d.S >= 9]; add('S_marginal', str(s), g)
d['ay'] = np.floor(d.age)
for y in range(30):
    add('age_yearly', float(y), d[d.ay == y])
for a in AGE_L:
    for s in ['1', '2', '3', '4', '5+']:
        g = d[(d.ab == a) & (d.sb == s)]; add('age_x_S', f'{a}|S={s}', g, mean_S=g.S.mean())
t = pd.DataFrame(rows)
grid = t[t.section == 'age_x_S'].copy()
grid[['a', 's']] = grid.band.str.split('|S=', expand=True, regex=False)
for a in AGE_L:
    g = grid[grid.a == a]
    sl, _, r2 = wls(np.log(g.mean_S), np.log(g.p_new), g.n)
    rows.append({'section': 'gradients', 'band': f'age_band:{a}:log_S', 'n': g.n.sum(), 'slope': sl, 'r2': r2})
for s in ['1', '2', '3', '4', '5+']:
    g = grid[grid.s == s]
    sl, _, r2 = wls(np.log1p(g.mean_age), np.log(g.p_new), g.n)
    rows.append({'section': 'gradients', 'band': f'S_band:{s}:log1p_age', 'n': g.n.sum(), 'slope': sl,
                 'r2': r2 if s != '1' else np.nan})
sm_ = t[t.section == 'S_marginal']; am = t[t.section == 'age_marginal']; ayr = t[t.section == 'age_yearly']
pS = wls(np.log(sm_.band.astype(float)), np.log(sm_.p_new), sm_.n)
pA = wls(np.log1p(am.mean_age), np.log(am.p_new), am.n)
rows.append({'section': 'gradients', 'band': 'marginal:all:log_S', 'n': float(len(d)), 'slope': pS[0]})
rows.append({'section': 'gradients', 'band': 'marginal:all:log1p_age', 'n': float(len(d)), 'slope': pA[0]})

smp = d.sample(min(1_500_000, len(d)), random_state=0)
X = pd.DataFrame({'const': 1.0, 'logS': np.log(smp.S), 'log1p_age': np.log1p(smp.age)})
for name, cols in (('S only', ['const', 'logS']), ('age only', ['const', 'log1p_age']), ('joint', ['const', 'logS', 'log1p_age'])):
    r = sm.Logit(smp.fresh, X[cols]).fit(disp=0, cov_type='cluster', cov_kwds={'groups': pd.factorize(smp.pid)[0]})
    for c in cols:
        rows.append({'section': 'logit', 'band': f'{name}:{c}', 'coef': r.params[c], 'z': r.tvalues[c], 'mcfadden_r2': r.prsquared})
for lab, x, g in (('age, 6 bins', am.mean_age, am), ('age, yearly bins <30y', ayr.mean_age, ayr),
                  ('S, levels 1-9', sm_.band.astype(float), sm_)):
    b, a0, r2 = wls(np.log(x), np.log(g.p_new), g.n)
    e = np.polyfit(x, np.log(g.p_new), 1, w=np.sqrt(g.n)); re = np.log(g.p_new) - np.polyval(e, x)
    rows.append({'section': 'fits', 'band': lab, 'pow_a': a0, 'pow_b': b, 'pow_r2': r2, 'exp_a': np.exp(e[1]), 'exp_b': e[0],
                 'exp_r2': 1 - (g.n * re ** 2).sum() / (g.n * (np.log(g.p_new) - np.average(np.log(g.p_new), weights=g.n)) ** 2).sum()})
out = pd.DataFrame(rows, columns=['section', 'band', 'n', 'p_new', 'mean_age', 'mean_S', 'slope', 'r2', 'coef', 'z',
                                  'mcfadden_r2', 'pow_a', 'pow_b', 'pow_r2', 'exp_a', 'exp_b', 'exp_r2'])
lg = out[out.section == 'logit'].set_index('band').coef
print('logit: S only logS %.3f | joint logS %.3f (keeps %.1f%%) | age only %.3f | joint age %.3f (keeps %.1f%%)' % (
    lg['S only:logS'], lg['joint:logS'], 100 * lg['joint:logS'] / lg['S only:logS'],
    lg['age only:log1p_age'], lg['joint:log1p_age'], 100 * lg['joint:log1p_age'] / lg['age only:log1p_age']))
if not CLEAN:
    old = pd.read_csv(ROOT / 'outputs/102_role/v1_clock.csv')
    old['band'] = old.band.astype(str); o2 = out.copy(); o2['band'] = o2.band.astype(str)
    m = old.merge(o2, on=['section', 'band'], suffixes=('_old', '_new'), how='outer')
    for c in ['n', 'p_new', 'mean_age', 'slope', 'coef', 'pow_b', 'exp_b']:
        print(f'  {c:9s} rows compared {int((m[c + "_old"].notna() & m[c + "_new"].notna()).sum()):3d}, max |new - archived| = {(m[c + "_new"] - m[c + "_old"]).abs().max():.5f}')
else:
    out.to_csv(OUTPUTS / '102_role/v1_clock.csv', index=False)
    print(out[out.section.isin(['age_marginal', 'gradients', 'logit', 'fits'])].dropna(axis=1, how='all').round(4).to_string(index=False))
