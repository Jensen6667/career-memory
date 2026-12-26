# -*- coding: utf-8 -*-
"""184: before and after leaving out the industries that cannot be entered (183_feasible_pipeline.sh).
  before  outputs_clean/ (return section) and outputs/ (kernel section)
  after   outputs_feasible/
Two tables in outputs_feasible/184_before_after/:
  headline.csv  the quantities quoted in the main text, one row each (where, quantity, before, after)
  files.csv     every result table of the scripts that were run again: how many numeric cells changed and the
                largest relative change
usage: python scripts/184_before_after.py"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import ROOT

import numpy as np
import pandas as pd

OC, O, N = ROOT / 'outputs_clean', ROOT / 'outputs', ROOT / 'outputs_feasible'
OUT = N / '184_before_after'
OUT.mkdir(parents=True, exist_ok=True)
MEM = ['108_canonical_fits', '126_boomerang_or', '128_controls_noboom', '142_return_shares', '109_model_joint',
       '173_recorded_exit', '102_role', '138_b_summary'] + [f'{s}{t}' for t in ('_b1', '_b2', '_b3') for s in ('108_canonical_fits', '126_boomerang_or')]
KER = ['147_kernel_empirical', '148_nulls', '149_kernel_fit', '150_kernel_one_exponent', '151_kernel_exploration', '159_kernel_bootstrap',
       '162_kernel_by_group', '166_kernel_prediction', '167_kernel_by_industry', '174_kernel_law_figure', '177_kernel_grid',
       '179_kernel_grid_sqrt2']
rows = []


def csv(root, rel):
    return pd.read_csv(root / rel)


def add(where, what, fn, old_root, digits=2):
    r = {'where': where, 'quantity': what, 'digits': digits}
    for k, root in (('before', old_root), ('after', N)):
        try:
            r[k] = float(fn(root))
        except Exception as e:                                   # a table that is not there yet
            r[k] = np.nan
            r[k + '_note'] = type(e).__name__
    rows.append(r)


# ------------------------------------------------------------------ return section
r126 = lambda r: csv(r, '126_boomerang_or/results.csv').set_index(['model', 'feat'])
for m, lab in (('all', 'all switches'), ('excl_boom', 'excl. former employer')):
    for c, cl in (('OR', ''), ('ci_lo', ', lower'), ('ci_hi', ', upper')):
        add('return', f'odds ratio, earlier industry ({lab}){cl}', lambda r, m=m, c=c: r126(r).loc[(f'{m}/canonical_gated', 'ret_g'), c], OC)
    for b, bl in (('b_0_2', 'left < 2 years'), ('b_2_5', '2-5'), ('b_5_10', '5-10'), ('b_10p', '10+')):
        add('return', f'odds ratio, {bl} ({lab})', lambda r, m=m, b=b: r126(r).loc[(f'{m}/decay_bands', b), 'OR'], OC, 1)
    for b, bl in (('b_0_2', 'left < 2 years'), ('b_10p', '10+')):
        add('return', f'odds ratio adjusted for time spent, {bl} ({lab})', lambda r, m=m, b=b: r126(r).loc[(f'{m}/decay_bands_expo', b), 'OR'], OC, 1)


def feat(r, m, pat):
    d = csv(r, '126_boomerang_or/results.csv')
    d = d[(d.model == m)]
    return d[d.feat.str.contains(pat)].OR.iloc[0]


for m, lab in (('all', 'all switches'), ('excl_boom', 'excl. former employer')):
    add('return', f'odds ratio, most recently departed ({lab})', lambda r, m=m: feat(r, f'{m}/recency_origin_excluded', 'recent'), OC, 1)
    add('return', f'odds ratio, left earlier ({lab})', lambda r, m=m: feat(r, f'{m}/recency_origin_excluded', 'older'), OC, 1)
for f_, lab in (('yearly_all.csv', 'all switches'), ('yearly_excl_boom.csv', 'excl. former employer')):
    add('return', f'yearly odds ratio, lowest year ({lab})', lambda r, f_=f_: csv(r, f'126_boomerang_or/{f_}').OR.min(), OC, 1)
    add('return', f'yearly odds ratio, highest year ({lab})', lambda r, f_=f_: csv(r, f'126_boomerang_or/{f_}').OR.max(), OC, 1)
sh = lambda r: csv(r, '126_boomerang_or/shares.csv').iloc[0]
add('return', 'share of switches back to a former employer (%)', lambda r: 100 * sh(r).share_boom_dest_all, OC, 1)
add('return', 'number of returns (sample)', lambda r: sh(r).n_gated_returns, OC, 0)
add('return', 'recency weight w', lambda r: sh(r).w_recency_origin_excluded, OC)
c128 = lambda r: csv(r, '128_controls_noboom/results.csv').set_index(['model', 'feat']).OR
for m, lab in (('all', 'all switches'), ('excl_boom', 'excl. former employer')):
    add('return', f'second sample: odds ratio without later-entry indicator ({lab})', lambda r, m=m: c128(r)[(f'{m}/gated_ref', 'ret_g')], OC)
    add('return', f'second sample: with later-entry indicator ({lab})', lambda r, m=m: c128(r)[(f'{m}/taste_runaware_gated', 'ret_g')], OC)
add('return', 'second sample: with education affinity (workers with a major)', lambda r: c128(r)[('all/edu_gate', 'ret_g')], OC)
sr = lambda r: csv(r, '102_role/v2_samerole.csv').set_index(['model', 'feature']).OR
add('return', 'industry return, same role (role changers)', lambda r: sr(r)[('changer_split', 'ret_same_role')], OC, 1)
add('return', 'industry return, other role (role changers)', lambda r: sr(r)[('changer_split', 'ret_diff_role')], OC, 1)
add('return', 'ratio same role / other role', lambda r: sr(r)[('changer_split', 'same_minus_diff')], OC)
rk = lambda r: csv(r, '142_return_shares/return_by_recency_rank.csv').query("sample == 'all_switches' and universe == 'two_or_more_returnable'")
add('return', 'returns with 2+ earlier industries: to the most recent (%)', lambda r: 100 * rk(r).share_chosen.iloc[0], OC, 1)
add('return', 'the same if chosen at random (%)', lambda r: 100 * rk(r).share_uniform.iloc[0], OC, 1)
add('return', 'returns with 2+ earlier industries (n)', lambda r: rk(r).n_return_moves.iloc[0], OC, 0)
ts = lambda r: csv(r, '142_return_shares/return_by_tenure_share.csv').query("sample == 'all_switches'")
add('return', 'chosen when it holds about 5% of earlier time (%)', lambda r: 100 * ts(r).share_chosen.iloc[0], OC, 1)
add('return', 'chosen when it holds about 95% of earlier time (%)', lambda r: 100 * ts(r).share_chosen.iloc[-1], OC, 1)
bs = lambda r: csv(r, '138_b_summary/b_main_numbers.csv').set_index('sample')
for c in ('OR_return', 'OR_return_no_rejoin'):
    add('return', f'three further samples, lowest {c}', lambda r, c=c: bs(r).loc[['b1', 'b2', 'b3'], c].min(), OC)
    add('return', f'three further samples, highest {c}', lambda r, c=c: bs(r).loc[['b1', 'b2', 'b3'], c].max(), OC)
xr = lambda r: csv(r, '173_recorded_exit/results.csv').set_index(['model', 'feat']).OR
xs = lambda r: csv(r, '173_recorded_exit/shares.csv').set_index('kind')
add('return', 'last spell ended at its recorded date: odds ratio', lambda r: xr(r)[('all/by_spell_end', 'ek_rec')], OC)
add('return', 'the same, excl. former employer', lambda r: xr(r)[('excl_boom/by_spell_end', 'ek_rec')], OC)
add('return', 'last spell cut by the cleaning: odds ratio', lambda r: xr(r)[('all/by_spell_end', 'ek_trunc')], OC, 1)
add('return', 'no recorded end: odds ratio', lambda r: xr(r)[('all/by_spell_end', 'ek_open')], OC, 1)
add('return', 'share of returns to an industry whose last spell ended as recorded (%)', lambda r: 100 * xs(r).share_of_chosen_returns['ek=rec'], OC, 1)
add('return', 'share of held-before options whose last spell ended as recorded (%)', lambda r: 100 * xs(r).share_of_candidates['ek=rec'], OC, 1)
loo = lambda r: csv(r, '109_model_joint/loo.csv').OR
add('return', 'leave one large industry out, lowest', lambda r: loo(r).min(), OC)
add('return', 'leave one large industry out, highest', lambda r: loo(r).max(), OC)

# ------------------------------------------------------------------ kernel section
par = lambda r: csv(r, '150_kernel_one_exponent/params.csv').set_index(['model', 'param']).coef
add('kernel', 'kappa', lambda r: np.exp(par(r)[('ratio', 'ret')]), O)
add('kernel', 'zeta', lambda r: par(r)[('ratio', 'x')], O, 3)
bt = lambda r: csv(r, '159_kernel_bootstrap/intervals.csv').set_index('quantity')
add('kernel', 'zeta, lower', lambda r: bt(r).loc['ratio/all_years/d', 'ci_lo'], O, 3)
add('kernel', 'zeta, upper', lambda r: bt(r).loc['ratio/all_years/d', 'ci_hi'], O, 3)
add('kernel', 'separate exponents: time spent', lambda r: par(r)[('log-linear', 'lnT')], O, 3)
add('kernel', 'separate exponents: time away', lambda r: par(r)[('log-linear', 'lntau')], O, 3)
add('kernel', 'separate exponents: prefactor', lambda r: np.exp(par(r)[('log-linear', 'ret')]), O)
fm = lambda r: csv(r, '149_kernel_fit/forms.csv').set_index('form')
add('kernel', 'fit to 2019: zeta', lambda r: fm(r).loc['ratio', 'd_ratio'], O, 3)
add('kernel', 'fit to 2019: exponent of time spent', lambda r: fm(r).loc['log-linear', 'b_lnT'], O, 3)
add('kernel', 'fit to 2019: exponent of time away', lambda r: fm(r).loc['log-linear', 'c_lntau'], O, 3)
add('kernel', 'fit to 2019: chi2 one against two exponents', lambda r: fm(r).loc['ratio', 'lr_chi2_vs_loglinear'], O, 1)
add('kernel', 'share of the gain of the free 15 x 4 grid, 2020-24 (%)', lambda r: 100 * fm(r).loc['ratio', 'share_of_grid_gain_test'], O, 1)
add('kernel', 'the same with two exponents (%)', lambda r: 100 * fm(r).loc['log-linear', 'share_of_grid_gain_test'], O, 1)
of = lambda r: csv(r, '149_kernel_fit/offsets.csv').set_index(['T0', 'tau0'])
add('kernel', 'fit to 2019: zeta with constant 2 years', lambda r: of(r).loc[(2.0, 2.0), 'd'], O, 3)
cl = lambda r: csv(r, '174_kernel_law_figure/collapse.csv').iloc[0]
add('kernel', '24 cells: lowest odds ratio', lambda r: cl(r).OR_min, O, 1)
add('kernel', '24 cells: highest odds ratio', lambda r: cl(r).OR_max, O, 1)
add('kernel', '24 cells: largest gap to the kernel (%)', lambda r: 100 * cl(r).max_gap, O, 1)
add('kernel', '24 cells: median gap (%)', lambda r: 100 * cl(r).median_gap, O, 1)
add('kernel', '24 cells: share of variation explained (%)', lambda r: 100 * cl(r).r2_of_law_on_log_OR, O, 1)
em = lambda r: csv(r, '147_kernel_empirical/summary.csv').set_index(['clock', 'run'])
add('kernel', 'odds ratio, first year after leaving', lambda r: em(r).loc[('dates', 'all'), 'K_first_bin'], O, 1)
add('kernel', 'odds ratio, more than twenty years', lambda r: em(r).loc[('dates', 'all'), 'K_21p'], O, 1)
add('kernel', 'the same without former employers, first year', lambda r: em(r).loc[('dates', 'no_former_employer'), 'K_first_bin'], O, 1)
shf = lambda r: csv(r, '148_nulls/shuffle.csv').iloc[0]
add('kernel', 'returns to the most recent, observed (%)', lambda r: 100 * shf(r).share_observed, O, 1)
add('kernel', 'returns to the most recent, shuffled (%)', lambda r: 100 * shf(r).share_shuffled, O, 1)
add('kernel', 'returns to the most recent, at random (%)', lambda r: 100 * shf(r).share_if_chosen_at_random, O, 1)
add('kernel', 'observed minus shuffled (points)', lambda r: 100 * shf(r).gap, O, 2)
add('kernel', 'returns scored in the shuffle test (n)', lambda r: shf(r).returns_observed, O, 0)
abn = lambda r: csv(r, '148_nulls/abnext.csv').query("outcome == 'back to A' and version == 'observed'")
add('kernel', 'back to A after < 1 year in B (%)', lambda r: 100 * abn(r).share.iloc[0], O, 1)
add('kernel', 'back to A after 15+ years in B (%)', lambda r: 100 * abn(r).share.iloc[-1], O, 1)
gs = lambda r: csv(r, '162_kernel_by_group/summary.csv').iloc[0]
add('kernel', 'groups fitted', lambda r: gs(r).groups_fitted, O, 0)
add('kernel', 'groups with a positive exponent (%)', lambda r: 100 * gs(r).share_d_positive, O, 1)
add('kernel', 'groups within 0.1 of the pooled exponent (%)', lambda r: 100 * gs(r).share_within_0p1_of_pooled, O, 1)
add('kernel', 'lowest group exponent', lambda r: gs(r).d_min, O, 3)
add('kernel', 'highest group exponent', lambda r: gs(r).d_max, O, 3)
gy = lambda r: csv(r, '162_kernel_by_group/by_group.csv').query("group_var == 'career_age' and group == '0-2'").iloc[0]
add('kernel', 'exponent, first two years of a career', lambda r: gy(r).d, O, 3)
add('kernel', 'median group exponent', lambda r: gs(r).d_median, O, 3)
ins = lambda r: csv(r, '167_kernel_by_industry/summary.csv').iloc[0]
bi = lambda r: csv(r, '167_kernel_by_industry/by_industry.csv').set_index('industry').k_A0
add('kernel', 'industries reported', lambda r: ins(r).industries_reported, O, 0)
for ind_ in ('retail', 'veterinary', 'architecture & planning'):
    add('kernel', f'prefactor (zeta fixed): {ind_}', lambda r, ind_=ind_: bi(r)[ind_], O, 1)
add('kernel', 'industry prefactor (zeta fixed): lowest', lambda r: ins(r).k0_min, O, 1)
add('kernel', 'industry prefactor (zeta fixed): median', lambda r: ins(r).k0_median, O, 1)
add('kernel', 'industry prefactor (zeta fixed): highest', lambda r: ins(r).k0_max, O, 0)
add('kernel', 'common exponent when prefactors are free', lambda r: ins(r).common_d_A, O, 3)
gk = lambda r: csv(r, '177_kernel_grid/summary.csv').set_index('grid')
add('kernel', 'coarse grid: share of variation explained (%)', lambda r: 100 * gk(r).loc['coarse', 'r2_of_kernel_on_log_OR'], O, 1)
add('kernel', 'coarse grid: median gap (%)', lambda r: gk(r).loc['coarse', 'median_abs_gap_pct'], O, 1)
add('kernel', 'coarse grid: largest gap (%)', lambda r: gk(r).loc['coarse', 'max_abs_gap_pct'], O, 1)
lk = lambda r: csv(r, '179_kernel_grid_sqrt2/kernel_grid_sqrt2_loglik.csv').set_index('model')
add('kernel', 'share of the gain of the 11 x 11 grid, 2020-24 (%)', lambda r: 100 * lk(r).loc['ratio (the kernel)', 'share_of_gain_of_this_grid_test'], O, 1)
ex = lambda r: csv(r, '151_kernel_exploration/law.csv').set_index(['period', 'curve'])
add('kernel', 'exploration exponent implied by the kernel', lambda r: ex(r).loc[('all years', 'ratio'), 'gamma'], O, 3)
add('kernel', 'exploration exponent observed (same sample)', lambda r: ex(r).loc[('all years', 'observed'), 'gamma'], O, 3)
ht = lambda r: csv(r, '166_kernel_prediction/hits.csv').set_index('form')
add('kernel', 'prediction 2020-24, top 1, kernel (%)', lambda r: 100 * ht(r).loc['ratio', 'top1_all'], O, 2)
add('kernel', 'prediction 2020-24, top 1, indicator (%)', lambda r: 100 * ht(r).loc['indicator', 'top1_all'], O, 2)

h = pd.DataFrame(rows)
h['change_pct'] = 100 * (h.after / h.before - 1)
h.to_csv(OUT / 'headline.csv', index=False)
pd.set_option('display.width', 250)
pd.set_option('display.max_rows', 500)
pd.set_option('display.max_colwidth', 70)
print(h[['where', 'quantity', 'before', 'after', 'change_pct']].to_string(index=False, float_format=lambda v: f'{v:,.3f}'))

# ------------------------------------------------------------------ every table of the scripts run again
frows = []
for old_root, folders in ((OC, MEM), (O, KER)):
    for fo in folders:
        for f in sorted((N / fo).glob('*.csv')) if (N / fo).exists() else []:
            g = old_root / fo / f.name
            r = {'folder': fo, 'file': f.name, 'in_before': g.exists()}
            if g.exists():
                a, b = pd.read_csv(g), pd.read_csv(f)
                r['same_shape'] = a.shape == b.shape and list(a.columns) == list(b.columns)
                if r['same_shape']:
                    x, y = a.select_dtypes('number').to_numpy(float), b.select_dtypes('number').to_numpy(float)
                    ok = np.isfinite(x) & np.isfinite(y)
                    diff = ok & ~np.isclose(x, y, rtol=1e-9, atol=1e-12)
                    rel = np.abs(y[diff] / np.where(x[diff] == 0, np.nan, x[diff]) - 1)
                    r.update(numeric_cells=int(ok.sum()), cells_changed=int(diff.sum()),
                             median_rel_change_pct=100 * float(np.nanmedian(rel)) if diff.any() else 0.0,
                             max_rel_change_pct=100 * float(np.nanmax(rel)) if diff.any() and np.isfinite(rel).any() else 0.0)
                else:
                    r.update(rows_before=len(a), rows_after=len(b))
            frows.append(r)
fl = pd.DataFrame(frows)
fl.to_csv(OUT / 'files.csv', index=False)
print()
print(fl.to_string(index=False, float_format=lambda v: f'{v:,.2f}'))
print('\nheadline quantities', len(h), '| with both values', int((h.before.notna() & h.after.notna()).sum()), '->', OUT)

# ------------------------------------------------------------------ the industries left out, per sample
# in_cleaned_history: the industry is among the worker's earlier jobs after the cleaning (it was a possible return);
# otherwise the record there was a side job that step 2 of the cleaning dropped (it was offered as never held).
import duckdb
B = (O / '182_blocked_pairs/blocked_pairs.parquet').as_posix()
SAMPLES = ([('main', N / '107_canonical/moves20.parquet')]
           + [(f'further {t[-1]}', N / f'107_canonical{t}/moves20.parquet') for t in ('_b1', '_b2', '_b3')]
           + [('kernel', N / '145_spells/switch20.parquet')])
crow = []
for name, p in SAMPLES:
    q = f"""
    WITH m AS (SELECT PERSON_ID, nxt_sd, i, j,
                      coalesce(list_distinct(list_transform(prior, x -> x.ind)), CAST([] AS VARCHAR[])) AS held
               FROM read_parquet('{p.as_posix()}')),
         x AS (SELECT m.PERSON_ID, m.nxt_sd, m.i, list_contains(m.held, b.k) AS in_history, b.k = m.j AS is_dest,
                      b.ue_before >= m.nxt_sd AS running
               FROM m JOIN read_parquet('{B}') b ON m.PERSON_ID = b.PERSON_ID AND m.nxt_sd = b.nxt_sd AND m.i = b.i)
    SELECT (SELECT count(*) FROM m) AS switches, count(DISTINCT (PERSON_ID, nxt_sd, i)) AS switches_with_one,
           count(*) AS industries, sum(in_history::INT) AS in_cleaned_history, sum((NOT in_history)::INT) AS side_job_dropped,
           sum(running::INT) AS record_still_running, sum((NOT running)::INT) AS record_ended_within_a_month,
           sum(is_dest::INT) AS is_destination
    FROM x"""
    crow.append({'sample': name, **{k: int(v) for k, v in duckdb.sql(q).df().iloc[0].items()}})
bc = pd.DataFrame(crow)
bc.to_csv(OUT / 'blocked_counts.csv', index=False)
print()
print(bc.to_string(index=False))
