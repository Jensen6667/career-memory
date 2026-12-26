# -*- coding: utf-8 -*-
"""165: every headline number of the paper, before and after the cleaning of overlapping job
records. Reads the same result tables under outputs/ (before the cleaning) and under
outputs_clean/ (the rerun on cleaned records, 156-164) and puts the numbers side by side.
A quantity whose table has not been redone is left empty.
Output: outputs_clean/165_before_after/before_after.csv (+ console)"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import ROOT, OUTPUTS

import numpy as np
import pandas as pd

OLD = ROOT / 'outputs'
NEW = OUTPUTS if OUTPUTS.name != 'outputs' else ROOT / 'outputs_clean'      # JOB_OUTPUTS_DIR=outputs_feasible in 183
OUT = NEW / '165_before_after'
OUT.mkdir(parents=True, exist_ok=True)
rows = []


def add(block, name, f):
    v = []
    for root in (OLD, NEW):
        try:
            v.append(float(f(root)))
        except Exception:
            v.append(np.nan)
    rows.append({'block': block, 'quantity': name, 'paper': v[0], 'cleaned': v[1]})


def csv(root, rel, **kw):
    return pd.read_csv(root / rel, **kw)


# ---- Results 1
fit = lambda r: csv(r, '125_pnew_fullhist/fits.csv').query("file == 'pnew_fullpop.csv' and win == 'win2008_2024'").iloc[0]
pn = lambda r: csv(r, '125_pnew_fullhist/pnew_fullpop.csv').query("win == 'win2008_2024'")
add('1 exploration', 'industry switches 2008-2024', lambda r: pn(r).n.sum())
add('1 exploration', 'return share among switches with S >= 2', lambda r: 1 - pn(r).query('S >= 2').n_new.sum() / pn(r).query('S >= 2').n.sum())
add('1 exploration', 'law rho', lambda r: fit(r).rho)
add('1 exploration', 'law gamma', lambda r: fit(r).gamma)
for s in (2, 4, 8):
    add('1 exploration', f'P_new at S = {s}', lambda r, s=s: fit(r)[f'p{s}'])
forms = lambda r: csv(r, '133_functional_form/forms_industry.csv').set_index('form')
for f_ in ('power', 'power_floor', 'exponential', 'log_linear', 'crp'):
    add('1 exploration', f'functional form dAIC: {f_}', lambda r, f_=f_: forms(r).dAIC[f_])
    add('1 exploration', f'functional form held-out wMAE: {f_}', lambda r, f_=f_: forms(r).heldout_wMAE[f_])
sn = lambda r, p: csv(r, '133_functional_form/S_of_n.csv').query('population == @p')
for p in ('>=8 switches', '>=12 switches'):
    add('1 exploration', f'S after n switches, mean abs gap ({p})', lambda r, p=p: (sn(r, p).predicted_S - sn(r, p).mean_S).abs().mean())
gg = lambda r: csv(r, '135_heterogeneity/gamma_by_group.csv')
big = lambda r: gg(r).query("n_switches_S2_8 >= 1e6 and group_var != 'persons_8plus_switches'")
add('1 exploration', 'groups fitted', lambda r: len(gg(r)) - 1)
add('1 exploration', 'gamma, smallest among groups with >= 1M switches', lambda r: big(r).gamma.min())
add('1 exploration', 'gamma, largest among groups with >= 1M switches', lambda r: big(r).gamma.max())
for g_ in ('0-2', '2-5', '5-10', '10-15', '15-20', '20+'):
    add('1 exploration', f'gamma, career age {g_}', lambda r, g_=g_: gg(r).query("group_var == 'career_age' and group == @g_").gamma.iloc[0])
add('1 exploration', 'gamma, workers with >= 8 switches', lambda r: gg(r).query("group_var == 'persons_8plus_switches'").gamma.iloc[0])
life = lambda r: csv(r, 'fig3_data/lifecycle_stage.csv').set_index('stage')
for s in (1, 9):
    add('1 exploration', f'exploration share, {s}{"+" if s == 9 else ""} earlier jobs', lambda r, s=s: life(r).fresh_share[s])
    add('1 exploration', f'return share where possible, {s}{"+" if s == 9 else ""} earlier jobs', lambda r, s=s: life(r).ret_among_elig[s])
ck = lambda r: csv(r, '102_role/v1_clock.csv').query("section == 'logit'").set_index('band').coef
add('1 exploration', 'logit: S keeps this share of its stand-alone coefficient', lambda r: ck(r)['joint:logS'] / ck(r)['S only:logS'])
add('1 exploration', 'logit: career age keeps this share', lambda r: ck(r)['joint:log1p_age'] / ck(r)['age only:log1p_age'])
rl = lambda r: csv(r, '109_model_joint/role_pnew_canonical.csv')


def role_law(r):
    d = rl(r); d = d[d.R.between(2, 5)]
    b = np.polyfit(np.log(d.R), np.log(d.p_new), 1, w=np.sqrt(d.n))
    return np.exp(b[1]), -b[0]


add('1 exploration', 'role law prefactor (R 2-5)', lambda r: role_law(r)[0])
add('1 exploration', 'role law exponent (R 2-5)', lambda r: role_law(r)[1])

# ---- Results 2-4 and robustness B: the table of 138
b = lambda r: csv(r, '138_b_summary/b_main_numbers.csv').set_index('sample')
try:
    cols = [c for c in b(OLD).columns]
except Exception:
    cols = []
for c in cols:
    # the replay columns of the main sample sit on their own row of 138's table
    row = 'replay seed 7 (canonical)' if c.startswith('replay_') else 'canonical'
    add('2-4 main numbers (canonical sample)', c, lambda r, c=c, row=row: b(r).loc[row, c])
for c in ('OR_return', 'OR_return_no_rejoin', 'OR_most_recent', 'w', 'eta_0-2', 'eta_3-5', 'eta_6+', 'ind_gamma', 'role_top1_memory'):
    for s in ('b1', 'b2', 'b3'):
        add('robustness B (other samples)', f'{c} [{s}]', lambda r, c=c, s=s: b(r).loc[s, c])
for c in ('eta_0-2', 'eta_3-5', 'eta_6+', 'w_r', 'role_top1_memory'):
    add('robustness B (unemployed dropped)', c, lambda r, c=c: b(r).loc['canonical, unemployed dropped', c])
for c in [c for c in cols if c.startswith('replay_')]:
    for s in (8, 9, 10):
        add('robustness B (replay seeds)', f'{c} [seed {s}]', lambda r, c=c, s=s: b(r).loc[f'replay seed {s}', c])

# ---- Results 2 extras
ctl = lambda r: csv(r, '128_controls_noboom/results.csv')
for m_, f_ in (('all/gated_ref', 'ret_g'), ('all/taste_runaware_gated', 'ret_g'), ('excl_boom/gated_ref', 'ret_g'),
               ('excl_boom/taste_runaware_gated', 'ret_g'), ('all/edu_gate', 'ret_g'), ('all/edu_gate', 'edu')):
    add('2 memory', f'second sample OR: {m_} / {f_}', lambda r, m_=m_, f_=f_: ctl(r).query('model == @m_ and feat == @f_').OR.iloc[0])
loo = lambda r: csv(r, '109_model_joint/loo.csv')
add('2 memory', 'leave-one-industry-out: rows', lambda r: len(loo(r)))

sr = lambda r: csv(r, '102_role/v2_samerole.csv').set_index(['model', 'feature']).OR
for f_, nm in (('ret_same_role', 'same role'), ('ret_diff_role', 'other role'), ('same_minus_diff', 'ratio same / other')):
    add('2 memory', f'industry return among role changers: {nm} (paper: 100,000 switches; cleaned: 500,000)', lambda r, f_=f_: sr(r)[('changer_split', f_)])
rr = lambda r: csv(r, '102_role/v3_mirror.csv').set_index('metric').value
add('2 memory', 'role-space return odds ratio', lambda r: rr(r)['OR_is_role_return_gated'])

# ---- Results 3
v4 = lambda r: csv(r, '102_role/v4_hierarchy.csv')
add('3 hierarchy', 'role changes in the 5% extract', lambda r: v4(r).volume_total.sum() / 2)
add('3 hierarchy', 'score spread, top minus bottom (excl. unemployed)', lambda r: v4(r).potential_exUnemp.max() - v4(r).potential_exUnemp.min())
add('3 hierarchy', 'Spearman(score, stage gain), excl. unemployed', lambda r: v4(r).query("role != 'unemployed'")[['potential_exUnemp', 'stage_gain_log']].corr(method='spearman').iloc[0, 1])
add('3 hierarchy', 'Pearson(score, growth), excl. unemployed', lambda r: v4(r).query("role != 'unemployed'")[['potential_exUnemp', 'growth_slope_2000_2023']].corr().iloc[0, 1])
tk = lambda r: csv(r, '143_next_role_topk/next_role_topk.csv').query("stage == 'all'").set_index(['variant', 'k']).accuracy
for v_ in ('occupancy only', '+ ladder (stage eta)', '+ memory (mu)'):
    add('3 hierarchy', f'next role top-3: {v_}', lambda r, v_=v_: tk(r)[(v_, 3)])

# ---- Results 4
l1 = lambda r: csv(r, '100_simulate_eval/l1_person.csv')
add('4 model', 'frozen evaluation: rows of person-level exit table', lambda r: len(l1(r)))
dt = lambda r: csv(r, '100_simulate_eval/dest_topk.csv').query("year == 'pooled'").set_index('model')
for m_ in ('epr', 'aggmix'):
    add('4 model', f'frozen evaluation top-1, pooled: {m_}', lambda r, m_=m_: dt(r).top1[m_])
    add('4 model', f'frozen evaluation top-3, pooled: {m_}', lambda r, m_=m_: dt(r).top3[m_])
hz = lambda r: csv(r, 'fig5_data/hazard_bands.csv').set_index(['tenure_band', 'is_home']).hazard
for t_ in ('0-1', '3-5', '10+'):
    for h_ in (False, True):
        add('4 model', f'yearly exit rate, tenure {t_}, {"held before" if h_ else "not held before"}', lambda r, t_=t_, h_=h_: hz(r)[(t_, h_)])
ed = lambda r: csv(r, '124_top3/results.csv')
add('4 model', 'education ablation: rows', lambda r: len(ed(r)))

d = pd.DataFrame(rows)
d['change'] = d.cleaned - d.paper
d['change_pct'] = 100 * (d.cleaned / d.paper - 1)
d.to_csv(OUT / 'before_after.csv', index=False)
pd.set_option('display.width', 250)
print(d.to_string(index=False, float_format=lambda v: f'{v:,.4f}'))
print('\nquantities', len(d), '| redone', int(d.cleaned.notna().sum()), '| not redone', int(d.cleaned.isna().sum()))
