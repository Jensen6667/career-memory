# -*- coding: utf-8 -*-
"""172: the tables of the Supplementary Information, written as LaTeX from the result
tables under outputs_feasible/, so that no number in the SI is typed by hand. Each file in paper/si/tables/ holds one tabular (or longtable)
and is \\input by paper/si/supplementary.tex.
usage: python scripts/172_si_tables.py"""
import io
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import ROOT

import numpy as np
import pandas as pd

O = OC = ROOT / 'outputs_feasible'         # every table is in this tree (183)
PK = ROOT / 'share' / 'career_results_pack_v2'
T = ROOT / 'paper' / 'si' / 'tables'
T.mkdir(parents=True, exist_ok=True)
NUM = {}                                   # numbers quoted in the SI text, written to numbers.tex as macros


def esc(s):
    return str(s).replace('\\', '').replace('&', r'\&').replace('%', r'\%').replace('_', ' ').replace('#', r'\#')


def n0(v):
    return '--' if pd.isna(v) else f'{int(round(v)):,}'.replace(',', '{,}')


def f(v, d=2):
    return '--' if pd.isna(v) else f'{v:.{d}f}'.replace('-', '$-$')


def ci(v, lo, hi, d=2):
    return '--' if pd.isna(v) else f'{f(v, d)} ({f(lo, d)}--{f(hi, d)})'


def write(name, align, head, rows, long_caption=None, label=None, prehead=None):
    body = [' & '.join(r) + r' \\' if isinstance(r, (list, tuple)) else r for r in rows]
    if long_caption is None:
        s = ([rf'\begin{{tabular}}{{{align}}}', r'\toprule'] + list(prehead or []) + [' & '.join(head) + r' \\', r'\midrule'] + body
             + [r'\bottomrule', r'\end{tabular}'])
    else:
        h = ' & '.join(head) + r' \\'
        s = [rf'\begin{{longtable}}{{{align}}}', rf'\caption{{{long_caption}}}\label{{{label}}}\\', r'\toprule', h, r'\midrule', r'\endfirsthead',
             r'\toprule', h, r'\midrule', r'\endhead', r'\bottomrule', r'\endfoot'] + body + [r'\end{longtable}']
    (T / f'{name}.tex').write_text('\n'.join(s) + '\n', encoding='utf-8')
    print(f'{name}: {len(rows)} rows')


# ------------------------------------------------------------------ 1. cleaning of overlapping records
b = pd.read_csv(O / '145_spells/book.csv').drop(columns='shard').sum()
g = pd.read_csv(io.StringIO((OC / '95G_dated_clean/book_all.txt').read_text().split('---')[0])).drop(columns='shard').sum()
raw = pd.read_csv(OC.parent / 'outputs' / '152_person_summary' / 'book.csv').iloc[0]
pct = lambda a, tot: f'{100 * a / tot:.1f}\\%'
write('tab01_cleaning', 'lrr', ['', 'Number', 'Share'], [
    ['Job records with a start date, an industry and an employer', n0(b.n_rec), ''],
    ['Workers', n0(b.n_person), ''],
    [r'\quad records with a recorded end date', n0(b.rec_end_recorded), pct(b.rec_end_recorded, b.n_rec)],
    [r"\quad records without one: current job, or the worker's last record", n0(b.rec_end_current), pct(b.rec_end_current, b.n_rec)],
    [r'\quad records without one: closed at the start of the next record', n0(b.rec_end_open), pct(b.rec_end_open, b.n_rec)],
    r'\midrule',
    ['Step 1: same-industry stretches after merging', n0(b.n_merged_spell), ''],
    [r'\quad made of more than one record', n0(b.merged_spell_multi_rec), pct(b.merged_spell_multi_rec, b.n_merged_spell)],
    ['Step 2: stretches lying inside another stretch, dropped', n0(b.spell_nested_dropped), pct(b.spell_nested_dropped, b.n_merged_spell)],
    [r'\quad job records in them', n0(b.rec_nested_dropped), pct(b.rec_nested_dropped, b.n_rec)],
    ['Spells kept', n0(b.n_spell), ''],
    [r'\quad ending at their recorded end date', n0(b.spell_end_rec), pct(b.spell_end_rec, b.n_spell)],
    [r'\quad Step 3: cut at the start of the next spell', n0(b.spell_end_trunc), pct(b.spell_end_trunc, b.n_spell)],
    [r'\quad without a recorded end, closed at the next record', n0(b.spell_end_open), pct(b.spell_end_open, b.n_spell)],
    [r'\quad ongoing', n0(b.spell_end_cur), pct(b.spell_end_cur, b.n_spell)],
    ['Step 4: jobs kept inside the spells', n0(g.n_job), pct(g.n_job, g.n_rec)],
    r'\midrule',
    ['Transitions (change of industry or of role)', n0(g.n_transition), ''],
    ['Industry switches, all years', n0(g.n_switch), ''],
    ['Industry switches, destination job starting in 2008--2024', n0(g.n_switch_0824), ''],
    ['Role changes', n0(g.n_role_change), ''],
    ['Workers with at least one industry switch', n0(b.n_person_switch), pct(b.n_person_switch, b.n_person)],
    r'\midrule',
    ['Without cleaning: industry switches, all years', n0(raw.n_switch_all_years), ''],
    ['Without cleaning: industry switches, 2008--2024', n0(raw.n_switch_0824), ''],
])
NUM.update(nrec=n0(b.n_rec), nworker=n0(b.n_person), nspell=n0(b.n_spell), njob=n0(g.n_job), nswitch=n0(g.n_switch_0824),
           nswitchraw=n0(raw.n_switch_0824), nestedpct=f'{100 * b.rec_nested_dropped / b.n_rec:.1f}',
           droppct=f'{100 * (1 - g.n_switch_0824 / raw.n_switch_0824):.1f}')
# how the earlier spell ended (173): shares among the held-before options of the choice sample and odds ratios
xs = pd.read_csv(OC / '173_recorded_exit/shares.csv').set_index('kind')
xr = pd.read_csv(OC / '173_recorded_exit/results.csv').set_index(['model', 'feat'])
xo = lambda m_, f_: ci(xr.OR[(m_, f_)], xr.ci_lo[(m_, f_)], xr.ci_hi[(m_, f_)])
XK = [('rec', 'Ended at its recorded end date'), ('trunc', 'Cut at the start of the next spell (step 3)'),
      ('open', 'No recorded end; closed at the next record')]
write('tab01b_exit_kind', 'lrrcc', ['Last spell in the industry', 'Options', 'Returns', 'All switches', 'Excluding former employer'],
      [[lab, f'{100 * xs.share_of_candidates["ek=" + k]:.1f}\\%', f'{100 * xs.share_of_chosen_returns["ek=" + k]:.1f}\\%',
        xo('all/by_spell_end', 'ek_' + k), xo('excl_boom/by_spell_end', 'ek_' + k)] for k, lab in XK]
      + [r'\midrule', ['All industries held before', '100\\%', '100\\%', xo('all/one_indicator', 'ret_g'), xo('excl_boom/one_indicator', 'ret_g')]])
NUM.update(exitrec=f'{100 * xs.share_of_chosen_returns["ek=rec"]:.1f}', exittrunc=f'{100 * xs.share_of_chosen_returns["ek=trunc"]:.1f}',
           exitopen=f'{100 * xs.share_of_chosen_returns["ek=open"]:.1f}', exitrecor=f(xr.OR[('all/by_spell_end', 'ek_rec')], 2),
           exitrecorx=f(xr.OR[('excl_boom/by_spell_end', 'ek_rec')], 2), exittruncor=f(xr.OR[('all/by_spell_end', 'ek_trunc')], 1),
           exitopenor=f(xr.OR[('all/by_spell_end', 'ek_open')], 1), exitopenorx=f(xr.OR[('excl_boom/by_spell_end', 'ek_open')], 1))

# ------------------------------------------------------------------ 2. exploration by S, forms, fitting range
pn = pd.read_csv(OC / '125_pnew_fullhist/pnew_fullpop.csv').query("win == 'win2008_2024'")
fit = pd.read_csv(OC / '125_pnew_fullhist/fits.csv').query("file == 'pnew_fullpop.csv' and win == 'win2008_2024'").iloc[0]
rows = []
for r in pn[pn.S <= 15].itertuples():
    rows.append([str(r.S), n0(r.n), n0(r.n_new), f(r.n_new / r.n, 3), f(fit.rho * r.S ** -fit.gamma, 3) if r.S >= 2 else '--'])
write('tab02_pnew_by_S', 'rrrrr', ['$S$', 'Switches', 'Explorations', r'$P_{\mathrm{new}}$', 'Law'], rows)
NUM.update(rho=f'{fit.rho:.3f}', gamma=f'{fit.gamma:.3f}', nfit=n0(fit.n_S2_8))
FL = {'power': r'power law, $\rho S^{-\gamma}$', 'power_floor': r'power law with a floor, $c+\rho S^{-\gamma}$',
      'log_linear': r'logarithmic, $a-b\ln S$', 'exponential': r'exponential, $a\,e^{-b(S-1)}$', 'crp': r'hyperbolic, $\theta/(\theta+S)$'}
ff = pd.read_csv(OC / '133_functional_form/forms_industry.csv').sort_values('AIC')
rows = [[FL[r.form], str(r.n_params), ', '.join(f(v, 3) for v in eval(r.params_fit)), n0(r.dAIC), n0(r.dBIC), f(r.heldout_wMAE, 3)] for r in ff.itertuples()]
write('tab03_forms', 'lrlrrr', ['Form', 'Parameters', 'Estimates', r'$\Delta$AIC', r'$\Delta$BIC', 'Error at $S=6$--15'], rows)
# the same comparison for roles: fitted over R = 2-5, and over R = 2-4 with R = 5 held out
fr = pd.read_csv(OC / '133_functional_form/forms_role.csv').sort_values('AIC')
FLR = {k: v.replace('S', 'R') for k, v in FL.items()}
write('tab03d_forms_role', 'lrlrrr', ['Form', 'Parameters', 'Estimates', r'$\Delta$AIC', r'$\Delta$BIC', 'Error at $R=5$'],
      [[FLR[r.form], str(r.n_params), ', '.join(f(v, 3) for v in eval(r.params_fit)), f(r.dAIC, 1), f(r.dBIC, 1), f(r.heldout_wMAE, 3)] for r in fr.itertuples()])
frs = fr.set_index('form')
NUM.update(rformlog=f(frs.dAIC['log_linear'] - frs.dAIC['power'], 1), rformexp=f(frs.dAIC['exponential'] - frs.dAIC['power'], 0))
rs = pd.read_csv(OC / '133_functional_form/range_sensitivity.csv')
write('tab03b_range', 'lrrr', ['Fitting range of $S$', r'$\rho$', r'$\gamma$', 'Switches'],
      [[r.fit_range.replace('-', '--'), f(r.rho, 3), f(r.gamma, 3), n0(r.n_switches)] for r in rs.itertuples()])
sn = pd.read_csv(OC / '133_functional_form/S_of_n.csv')
rows = []
for n in range(1, 13):
    a, c = sn[(sn.population == '>=8 switches') & (sn.n == n)], sn[(sn.population == '>=12 switches') & (sn.n == n)]
    rows.append([str(n)] + ([f(a.mean_S.iloc[0]), f(a.predicted_S.iloc[0])] if len(a) else ['--', '--'])
                + ([f(c.mean_S.iloc[0]), f(c.predicted_S.iloc[0])] if len(c) else ['--', '--']))
write('tab03c_S_of_n', 'rrrrr', ['Switch', r'Observed ($\geq 8$)', r'Law ($\geq 8$)', r'Observed ($\geq 12$)', r'Law ($\geq 12$)'], rows)
for p_, k_ in (('>=8 switches', 'snA'), ('>=12 switches', 'snB')):
    q = sn[sn.population == p_]
    NUM[k_ + 'n'] = n0(q.persons.iloc[0]); NUM[k_ + 'gap'] = f((q.predicted_S - q.mean_S).abs().mean(), 2)

# ------------------------------------------------------------------ 3. groups
gg = pd.read_csv(PK / '6_robustness/C_gamma_by_group.csv')
VL = {'career_age': 'Career age (years)', 'cohort': 'Year of first job', 'period': 'Year of the switch', 'origin_naics': 'Sector of origin employer',
      'origin_role': 'Role in origin job', 'employer_size': 'Size of origin employer', 'region': 'Region of origin employer',
      'cip_family': 'College major', 'stem': 'STEM major', 'persons_8plus_switches': 'Workers with at least eight switches'}
rows = []
for gv in VL:
    q = gg[gg.group_var == gv]
    if gv == 'career_age':
        q = q.set_index('group').loc[['0-2', '2-5', '5-10', '10-15', '15-20', '20+']].reset_index()
    rows.append(rf'\multicolumn{{6}}{{l}}{{\textit{{{VL[gv]}}}}} \\')
    for r in q.itertuples():
        rows.append([r'\quad ' + esc(r.group_label), n0(r.n_switches_S2_8), f(r.rho, 3), f(r.gamma, 3),
                     f'{f(r.gamma_lo, 3)}--{f(r.gamma_hi, 3)}', f'{f(r.p_new_S2, 2)} / {f(r.p_new_S8, 2)}'])
write('tab04_groups', 'p{5.4cm}rrrrr', ['Group', 'Switches', r'$\rho$', r'$\gamma$', r'95\% interval', r'$P_{\mathrm{new}}$ at $S=2$ / 8'], rows,
      long_caption=r'\textbf{The exploration law within groups of switches.} Power law fitted by binomial maximum likelihood over $S=2$--8 within each group; '
                   r'switches counted over the same range. Groups with fewer than 50{,}000 switches in that range are not fitted.', label='tab:groups')
big = gg[(gg.n_switches_S2_8 >= 1e6) & (gg.group_var != 'persons_8plus_switches')]
NUM.update(ngroups=str(len(gg) - 1), gmin=f(big.gamma.min(), 2), gmax=f(big.gamma.max(), 2),
           gfixed=f(gg[gg.group_var == 'persons_8plus_switches'].gamma.iloc[0], 3))

# ------------------------------------------------------------------ 4. career age and S
ck = pd.read_csv(OC / '102_role/v1_clock.csv')
lg = ck[ck.section == 'logit'].copy()
lg[['model', 'term']] = lg.band.str.split(':', expand=True)
TL = {'const': 'Constant', 'logS': r'$\ln S$', 'log1p_age': r'$\ln(1+\mathrm{career\ age})$'}
ML = {'S only': '$S$ only', 'age only': 'Career age only', 'joint': 'Both'}
write('tab05_clock_logit', 'llrrr', ['Model', 'Term', 'Coefficient', '$z$', r"McFadden's $R^2$"],
      [[ML[r.model], TL[r.term], f(r.coef, 3), f(r.z, 1), f(r.mcfadden_r2, 4)] for r in lg.itertuples()])
gr = ck[ck.section == 'age_x_S'].copy()
gr[['age', 'S']] = gr.band.str.split('|S=', expand=True, regex=False)
pv = gr.pivot(index='age', columns='S', values='p_new').loc[['0-2', '2-5', '5-10', '10-15', '15-20', '20+'], ['1', '2', '3', '4', '5+']]
write('tab05b_clock_grid', 'lrrrrr', ['Career age (years)', '$S=1$', '2', '3', '4', r'$\geq 5$'],
      [[a.replace('-', '--')] + [f(v, 3) for v in pv.loc[a]] for a in pv.index])
c_ = lg.set_index('band').coef
NUM.update(keepS=f'{100 * c_["joint:logS"] / c_["S only:logS"]:.1f}', keepAge=f'{100 * c_["joint:log1p_age"] / c_["age only:log1p_age"]:.1f}')

# ------------------------------------------------------------------ 5. return odds ratios
r126 = pd.read_csv(OC / '126_boomerang_or/results.csv')
r126[['sample', 'spec']] = r126.model.str.split('/', expand=True)
r128 = pd.read_csv(OC / '128_controls_noboom/results.csv')
r128[['sample', 'spec']] = r128.model.str.split('/', expand=True)


def cell(df, sample, spec, feat, with_ci=True):
    q = df[(df['sample'] == sample) & (df.spec == spec) & (df.feat == feat)]
    if not len(q):
        return '--'
    q = q.iloc[0]
    return ci(q.OR, q.ci_lo, q.ci_hi) if with_ci and pd.notna(q.ci_lo) else f(q.OR)


yr = {s: pd.read_csv(OC / f'126_boomerang_or/{fn}') for s, fn in (('all', 'yearly_all.csv'), ('excl_boom', 'yearly_excl_boom.csv'))}
rows = []
for lab, df, spec, feat in (
        ('Industry held before', r126, 'canonical_gated', 'ret_g'), ('YEARLY', None, None, None),
        ('Left less than 2 years ago', r126, 'decay_bands', 'b_0_2'), ('Left 2--5 years ago', r126, 'decay_bands', 'b_2_5'),
        ('Left 5--10 years ago', r126, 'decay_bands', 'b_5_10'), ('Left 10 or more years ago', r126, 'decay_bands', 'b_10p'),
        ('Same four, adjusted for time spent: $<2$', r126, 'decay_bands_expo', 'b_0_2'), (r'\quad 2--5', r126, 'decay_bands_expo', 'b_2_5'),
        (r'\quad 5--10', r126, 'decay_bands_expo', 'b_5_10'), (r'\quad $\geq 10$', r126, 'decay_bands_expo', 'b_10p'),
        ('Industry left most recently', r126, 'recency_origin_excluded', 'ret_recent2'),
        ('Industries left earlier', r126, 'recency_origin_excluded', 'ret_older2'),
        ('Second sample: industry held before', r128, 'canonical_ref', 'ret_u'),
        (r'\quad with the later-entry indicator added', r128, 'taste_runaware', 'ret_u'),
        ('Workers with a major: industry held before', r128, 'gated_ref_hm', 'ret_g'),
        (r'\quad with education affinity added', r128, 'edu_gate', 'ret_g'),
        (r'\quad education affinity itself (per s.d.)', r128, 'edu_gate', 'edu')):
    if lab == 'YEARLY':
        rows.append(['Same, estimated year by year (range)'] + [f'{f(yr[s].OR.min())}--{f(yr[s].OR.max())}' for s in ('all', 'excl_boom')])
    else:
        rows.append([lab, cell(df, 'all', spec, feat), cell(df, 'excl_boom', spec, feat)])
write('tab06_return_or', 'lcc', ['Specification', 'All switches', 'Excluding former employer'], rows)
sh = pd.read_csv(OC / '126_boomerang_or/shares.csv').iloc[0]
nm = lambda df, s, spec: n0(df[(df['sample'] == s) & (df.spec == spec)].menus.max())
import duckdb
NUM['nmenuworkers'] = n0(duckdb.sql(f"SELECT count(DISTINCT PERSON_ID) FROM read_parquet('{(OC / '107_canonical/moves20.parquet').as_posix()}')").fetchone()[0])
NUM.update(orall=cell(r126, 'all', 'canonical_gated', 'ret_g', with_ci=False), orallx=cell(r126, 'excl_boom', 'canonical_gated', 'ret_g', with_ci=False))
NUM.update(nmenus=nm(r126, 'all', 'canonical_gated'), nmenusx=nm(r126, 'excl_boom', 'canonical_gated'),
           fepct=f'{100 * sh.share_boom_dest_all:.1f}', feretpct=f'{100 * sh.share_boom_dest_among_gated_returns:.1f}',
           w=f'{sh.w_recency_origin_excluded:.2f}', recentpct=f'{100 * sh.share_return_to_most_recent:.1f}',
           nsec=nm(r128, 'all', 'canonical_ref'), nsecx=nm(r128, 'excl_boom', 'canonical_ref'),
           nmaj=nm(r128, 'all', 'edu_gate'), nmajx=nm(r128, 'excl_boom', 'edu_gate'))
ya = yr['all'].merge(yr['excl_boom'], on='yr', suffixes=('', '_x'))
write('tab07_yearly', 'rrr', ['Year of the switch', 'All switches', 'Excluding former employer'],
      [[str(int(r.yr)), f(r.OR), f(r.OR_x)] for r in ya.itertuples()])
loo = pd.read_csv(OC / '109_model_joint/loo.csv')
write('tab07b_loo', 'lr', ['Industry left out', 'Return odds ratio'], [[esc(r.left_out), f(r.OR)] for r in loo.itertuples()])
NUM.update(loomin=f(loo.OR.min()), loomax=f(loo.OR.max()))
# the industries that cannot be entered (182, 184): counts in the choice sample, and the two estimates with them left in
bc = pd.read_csv(OC / '184_before_after/blocked_counts.csv').set_index('sample').loc['main']
w126 = pd.read_csv(ROOT / 'outputs_clean' / '126_boomerang_or/results.csv')
w126[['sample', 'spec']] = w126.model.str.split('/', expand=True)
orv = lambda df, spec, feat: float(df[(df['sample'] == 'all') & (df.spec == spec) & (df.feat == feat)].OR.iloc[0])
NUM.update(blkind=n0(bc.industries), blksw=n0(bc.switches_with_one), blkswpct=f'{100 * bc.switches_with_one / bc.switches:.1f}',
           blkheldpct=f'{100 * bc.in_cleaned_history / bc.industries:.0f}', orallwith=f(orv(w126, 'canonical_gated', 'ret_g')),
           ornear=f(orv(r126, 'decay_bands', 'b_0_2'), 1), ornearwith=f(orv(w126, 'decay_bands', 'b_0_2'), 1))

# ------------------------------------------------------------------ 6. four samples
bm = pd.read_csv(OC / '138_b_summary/b_main_numbers.csv').set_index('sample')
Q = [('n_switches', 'Sampled switches', 0), ('OR_return', 'Return odds ratio', 2), ('OR_return_no_rejoin', r'\quad excluding former employer', 2),
     ('OR_b_0_2', 'Left less than 2 years ago', 1), ('OR_b_10p', 'Left 10 or more years ago', 1),
     ('OR_most_recent', 'Industry left most recently', 1), ('OR_earlier', 'Industries left earlier', 1),
     ('ind_gamma', r'Exploration exponent $\gamma$ (sample)', 3), ('role_gamma', 'Exploration exponent for roles', 3),
     ('eta_0-2', r'$\eta$, at most two earlier jobs', 3), ('eta_3-5', r'$\eta$, three to five', 3), ('eta_6+', r'$\eta$, six or more', 3)]
# the SI has no section on the generative model or on next-role prediction, so their quantities are not rows of
# this table, tab08b or tab19; tab14b_role_topk is still written below but is not in the SI
write('tab08_samples', 'lrrrr', ['', 'Main sample', 'Sample 2', 'Sample 3', 'Sample 4'],
      [[lab] + [n0(bm.loc[s, c]) if d == 0 else f(bm.loc[s, c], d) for s in ('canonical', 'b1', 'b2', 'b3')] for c, lab, d in Q])
others = bm.loc[['b1', 'b2', 'b3']]
NUM.update(orbmin=f(others.OR_return.min()), orbmax=f(others.OR_return.max()), orbxmin=f(others.OR_return_no_rejoin.min()),
           orbxmax=f(others.OR_return_no_rejoin.max()), wfall=str(int(bm.loc[['canonical', 'b1', 'b2', 'b3'], 'walkforward_beats_both_every_year'].astype(str).eq('True').sum())))
un = bm.loc['canonical, unemployed dropped']
write('tab08b_unemployed', 'lrr', ['', 'All records', "Without `unemployed' records"],
      [[lab, f(bm.loc['canonical', c], 3), f(un[c], 3)] for c, lab in (('eta_0-2', r'$\eta$, at most two earlier jobs'), ('eta_3-5', r'$\eta$, three to five'),
                                                                  ('eta_6+', r'$\eta$, six or more'))])

# ------------------------------------------------------------------ 7. memory kernel
kb = pd.read_csv(PK / '8_kernel/kernel_by_years_away.csv')
NUM['nkmenus'] = n0(kb[kb.run == 'all_returns'].n_choice_sets.iloc[0])
# overlap of the kernel sample (145) with the destination-choice sample (107): switches matched on worker, origin, destination and start date
_sw = {k: f"SELECT PERSON_ID, i, j, nxt_sd FROM read_parquet('{(OC / p).as_posix()}')" for k, p in (('m', '107_canonical/moves20.parquet'), ('k', '145_spells/switch20.parquet'))}
_cnt = lambda q: duckdb.sql(f'SELECT count(*) FROM ({q})').fetchone()[0]
NUM.update(nsampboth=n0(_cnt(f"{_sw['m']} INTERSECT ALL {_sw['k']}")), nsamponlymain=n0(_cnt(f"{_sw['m']} EXCEPT ALL {_sw['k']}")),
           nsamponlykernel=n0(_cnt(f"{_sw['k']} EXCEPT ALL {_sw['m']}")))
assert n0(_cnt(_sw['m'])) == NUM['nmenus'] and n0(_cnt(_sw['k'])) == NUM['nkmenus'], 'sample files and the reported sample sizes differ'
pv = {r: q.set_index('years_away') for r, q in kb.groupby('run')}
order = list(pv['all_returns'].index)
rows = []
for yb in order:
    a, x, d_ = pv['all_returns'].loc[yb], pv['excluding_former_employer'].loc[yb], pv['first_year_dropped']
    rows.append([str(yb).replace('-', '--').replace('+', ' or more'), n0(a.n_chosen), ci(a.odds_ratio, a.ci_lo, a.ci_hi, 1), ci(x.odds_ratio, x.ci_lo, x.ci_hi, 1),
                 ci(d_.loc[yb].odds_ratio, d_.loc[yb].ci_lo, d_.loc[yb].ci_hi, 1) if yb in d_.index else '--'])
write('tab09_kernel_bins', 'lrccc', ['Years since leaving', 'Returns', 'All returns', 'Excluding former employer', 'First year dropped'], rows)
kp = pd.read_csv(PK / '8_kernel/kernel_parameters_bootstrap.csv').set_index('quantity')
kq = lambda q, d=3: ci(kp.estimate[q], kp.ci_lo[q], kp.ci_hi[q], d)
write('tab09b_kernel_params', 'lc', ['Quantity', r'Estimate (95\% interval)'], [
    [r'Ratio form, all years: prefactor $\kappa$', kq('ratio/all_years/a', 2)], [r'\quad exponent $\zeta$', kq('ratio/all_years/d')],
    [r'Ratio form, switches to 2019: prefactor $\kappa$', kq('ratio/through_2019/a', 2)], [r'\quad exponent $\zeta$', kq('ratio/through_2019/d')],
    [r'Two exponents, all years: prefactor', kq('loglinear/all_years/a', 2)], [r'\quad exponent on $1+T$', kq('loglinear/all_years/b_lnT')],
    [r'\quad exponent on $1+\tau$', kq('loglinear/all_years/c_lntau')],
    [r'Slope of $\ln K$ on $\ln\tau$ beyond one year: all returns', kq('bins/all/slope_tau_ge_1')],
    [r'\quad excluding former employer', kq('bins/no_former_employer/slope_tau_ge_1')]])
NUM.update(kK=f(kp.estimate['ratio/all_years/a'], 1), kd=f(kp.estimate['ratio/all_years/d'], 2), kdlo=f(kp.ci_lo['ratio/all_years/d'], 3),
           kdhi=f(kp.ci_hi['ratio/all_years/d'], 3), kslope=f(kp.estimate['bins/all/slope_tau_ge_1'], 2),
           kslopex=f(kp.estimate['bins/no_former_employer/slope_tau_ge_1'], 2))
# the law next to the odds ratios estimated freely in cells of years away x length of stay
ks = pd.read_csv(PK / '8_kernel/kernel_by_stay_length.csv')
k1 = ks[ks.model == 'decay by stay class']
SC = ['stays up to 2 years', '3 to 5 years', '6 years or more']
rows = []
for ya_ in k1.years_away.drop_duplicates():
    r_ = [str(ya_).replace('<', '$<$').replace('-', '--').replace('+', ' or more')]
    for sc_ in SC:
        q = k1[(k1.years_away == ya_) & (k1.stay_class == sc_)].iloc[0]
        r_ += [ci(q.OR, q.ci_lo, q.ci_hi, 1), f(q.OR_ratio_form, 1)]
    rows.append(r_)
write('tab09c_kernel_stay', 'lcrcrcr', ['Years since leaving', 'Estimated', 'Eq.', 'Estimated', 'Eq.', 'Estimated', 'Eq.'], rows,
      prehead=[r' & \multicolumn{2}{c}{Spent up to 2 years} & \multicolumn{2}{c}{3 to 5 years} & \multicolumn{2}{c}{6 years or more} \\',
               r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}'])
k2 = ks[ks.model == 'years spent at 2-5 years away']
write('tab09d_kernel_spent', 'lrcr', ['Years spent in the industry', 'Returns', 'Estimated', 'Eq.'],
      [[str(r.years_spent).replace('<', '$<$').replace('-', '--').replace('+', ' or more'), n0(r.n_chosen), ci(r.OR, r.ci_lo, r.ci_hi, 1), f(r.OR_ratio_form, 1)]
       for r in k2.itertuples()])
kc = pd.read_csv(PK / '8_kernel/kernel_constant_sensitivity.csv').set_index(['T0', 'tau0'])
ke = pd.read_csv(PK / '8_kernel/exploration_implied_by_kernel_law.csv').query("period == 'all years'").set_index('curve')
NUM.update(kdone=f(kc.d[(1.0, 1.0)], 2), kdtwo=f(kc.d[(2.0, 2.0)], 2), kimplied=f(ke.gamma['ratio'], 2), kobsgamma=f(ke.gamma['observed'], 2),
           # the largest gap is rounded up, so that "within x%" is true of every cell
           kcellmaxgap=str(int(np.ceil(100 * (k1.OR_ratio_form / k1.OR - 1).abs().max()))), kcellmedgap=f(100 * (k1.OR_ratio_form / k1.OR - 1).abs().median(), 0))
kl = pd.read_csv(O / '174_kernel_law_figure/collapse.csv').iloc[0]        # the 24 free estimates against the law (174)
NUM.update(kcollapser=f(100 * kl.r2_of_law_on_log_OR, 0), kcollapseslope=f(kl.free_line_slope, 2), kcollapsepre=f(kl.free_line_prefactor, 1),
           kcollapsefold=f(kl.ratio_max / kl.ratio_min, 0))
kf = pd.read_csv(PK / '8_kernel/kernel_forms.csv').set_index('form')
# numbers quoted in the sentences of the kernel section
ka, kshare = pv['all_returns'].odds_ratio, kf.share_of_free_grid_gain_test
NUM.update(kfirst=f(ka.iloc[0], 0), klast=f(ka.iloc[-1], 0), kcellmin=f(k1.OR.min(), 0), kcellmax=f(k1.OR.max(), 0),
           kgridshare=f(100 * kshare['ratio'], 0), kgridsep=f(100 * (kshare['log-linear'] - kshare['ratio']), 1),
           ksumexp=f(abs(kp.estimate['loglinear/all_years/b_lnT'] + kp.estimate['loglinear/all_years/c_lntau']), 2))
KL = [('no history', 'No history term', '--'), ('indicator', 'Held before (one indicator)', r'$e^{b}$'),
      ('rank rule', 'Most recently left / left earlier', 'two indicators'), ('free bins', '15 bins of years away', 'free'),
      ('exponential', r'Integrated exponential, summed over stays', r'$1+\kappa\sum A_{\exp}(\tau,T)$'),
      ('exponential + floor', r'\quad with a floor', r'$1+c+\kappa\sum A_{\exp}(\tau,T)$'),
      ('kernel', r'Integrated power law, summed over stays', r'$1+\kappa\sum A(\tau,T)$'),
      ('kernel + floor', r'\quad with a floor', r'$1+c+\kappa\sum A(\tau,T)$'),
      ('log-linear', 'Two exponents', r'$\kappa(1+T)^{\zeta_1}(1+\tau)^{\zeta_2}$'), ('ratio', 'Ratio form', r'$\kappa[(1+T)/(1+\tau)]^{\zeta}$'),
      ('free grid', r'15 bins of $\tau$ $\times$ 4 bins of $T$', 'free')]
write('tab10_kernel_forms', 'llrrr', ['History term', '$K$ for a held industry', 'Parameters', 'Gain', 'Share of free grid'],
      [[lab, frm, str(int(kf.n_history_parameters[k])), f(kf.gain_test_per_1000_switches_vs_indicator[k], 2),
        '--' if k == 'no history' else f'{100 * kf.share_of_free_grid_gain_test[k]:.0f}\\%'.replace('-', '$-$')] for k, lab, frm in KL])
ns = pd.read_csv(PK / '8_kernel/null_shuffled_order.csv').set_index('quantity').value.astype(float)
write('tab11_null_shuffle', 'lr', ['', ''], [
    ['Workers with four or more stays', n0(ns.workers_4plus_stays)], ['Returns observed', n0(ns.returns_observed)],
    ['Share of returns to the industry left most recently: observed', f'{100 * ns.share_observed:.1f}\\%'],
    [r'\quad after shuffling the middle stays', f'{100 * ns.share_shuffled:.1f}\\%'],
    [r'\quad difference (95\% interval)', f'{100 * ns.gap:.1f} ({100 * ns.gap_lo:.1f}--{100 * ns.gap_hi:.1f}) points'],
    [r'\quad if the returned-to industry were drawn at random', f'{100 * ns.share_if_chosen_at_random:.1f}\\%']])
NUM.update(shobs=f'{100 * ns.share_observed:.1f}', shshuf=f'{100 * ns.share_shuffled:.1f}', shgap=f'{100 * ns.gap:.1f}')
ab = pd.read_csv(PK / '8_kernel/null_back_to_A_by_years_in_B.csv')
ab['col'] = ab.outcome + ' | ' + ab.version
cols = [c for c in ('back to A | observed', 'back to A | same mix of A-B pairs', 'placebo, flow-matched | observed',
                    'placebo, skill neighbour | observed', 'back to A | 4+ stays, observed', 'back to A | 4+ stays, shuffled order') if c in set(ab.col)]
pvab = ab[ab.col.isin(cols)].pivot(index='bin', columns='col', values='share')
bins = [x for x in ab.bin.unique() if x in pvab.index]
CL = {c: (c.replace('back to A | observed', 'Observed').replace('back to A | same mix of A-B pairs', 'Same A--B mix')
          .replace('placebo, flow-matched | observed', 'Similar flow').replace('placebo, skill neighbour | observed', 'Skill neighbour')
          .replace('back to A | 4+ stays, observed', 'Observed').replace('back to A | 4+ stays, shuffled order', 'Shuffled')) for c in cols}
assert len(cols) == 6, cols
NUM.update(nabseq=f(ab[ab.col == 'back to A | observed'].n.sum() / 1e6, 1), nabseqfour=f(ab[ab.col == 'back to A | 4+ stays, observed'].n.sum() / 1e6, 1))
write('tab11b_null_abnext', 'l' + 'r' * len(cols), ['Years in B'] + [esc(CL[c]) for c in cols],
      [[str(bn).replace('<', '$<$').replace('-', '--')] + [f'{100 * pvab.loc[bn, c]:.1f}' if pd.notna(pvab.loc[bn, c]) else '--' for c in cols] for bn in bins],
      prehead=[r' & \multicolumn{2}{c}{Back to A} & \multicolumn{2}{c}{Placebo destination} & \multicolumn{2}{c}{Back to A, four or more stays} \\',
               r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}'])
ki = pd.read_csv(PK / '8_kernel/kernel_by_industry.csv')
# prefactors with the exponent held at the pooled value, as in the main text and its figure; the version with a
# common exponent estimated together with the prefactors (column prefactor) is only quoted in the text
ki = ki[ki.reported == 1].sort_values('prefactor_zeta_fixed', ascending=False)
row = lambda r: [esc(r.industry), n0(r.chosen_returns), f(r.prefactor_zeta_fixed, 1), f'{f(r.exponent_own, 2)} ({f(r.exponent_own_se, 2)})']
write('tab12_kernel_industry', 'lrrr', ['Industry held before', 'Returns', r'Prefactor $\kappa_j$', 'Own exponent (s.e.)'],
      [row(r) for r in ki.head(15).itertuples()] + [r'\midrule'] + [row(r) for r in ki.tail(15).itertuples()])
ks = pd.read_csv(O / '167_kernel_by_industry/summary.csv').iloc[0]
kdiff = 100 * (ki.prefactor_zeta_fixed / ki.prefactor - 1).abs().max()      # largest change of a prefactor between the two versions, per cent
assert kdiff < np.ceil(kdiff), kdiff
NUM.update(kimin=f(ki.prefactor_zeta_fixed.min(), 1), kimax=f(ki.prefactor_zeta_fixed.max(), 0), kimed=f(ki.prefactor_zeta_fixed.median(), 1), kin=str(len(ki)),
           kijoint=f(ks.common_d_A, 2), kidiff=str(int(np.ceil(kdiff))),
           kiown=f(100 * (ks.loglik_B - ks.loglik_A) / (ks.loglik_A - ks.loglik_common), 1))
kg = pd.read_csv(PK / '8_kernel/kernel_by_group.csv')
rows = []
for gv in list(VL)[:-1]:
    q = kg[kg.group_var == gv]
    rows.append([VL[gv], str(len(q)), f(q.d.min(), 2), f(q.d.median(), 2), f(q.d.max(), 2), f(q.k.min(), 1), f(q.k.max(), 1)])
write('tab12b_kernel_groups', 'lrrrrrr', ['Grouping', 'Groups', r'Smallest $\zeta$', 'Median', 'Largest', r'Smallest $\kappa$', 'Largest'], rows)
NUM.update(kgn=str(len(kg)), kgmed=f(kg.d.median(), 2), kgwithin=f'{100 * ((kg.d - kp.estimate["ratio/all_years/d"]).abs() <= 0.1).mean():.0f}',
           kgyoung=f(kg[(kg.group_var == 'career_age') & (kg.group == '0-2')].d.iloc[0], 2))
# the kernel under other specifications, and where it departs from the free estimates
# (180_kernel_deviations and the grid of 179, both on the choice sets of the paper)
kr = pd.read_csv(O / '180_kernel_deviations/kernel_refits.csv').set_index(['sample', 'returns_to_former_employer'])
r0, rx, rc = kr.loc[('all', 'kept')], kr.loc[('all', 'removed')], kr.loc[('C', 'kept')]
assert abs(r0.zeta - kp.estimate['ratio/all_years/d']) < 1e-4 and abs(r0.kappa - kp.estimate['ratio/all_years/a']) < 1e-3, 'kernel_refits.csv is not on the choice sets of the paper'
spec = lambda lab, r: [lab, f(r.kappa, 1), f(r.zeta, 2), f(r.exponent_spent, 2), f(-r.exponent_away, 2)]
write('tab09e_kernel_specs', 'lrrrr', ['Specification', r'$\kappa$', r'$\zeta$', r'Exponent of $1+T$', r'Exponent of $1+\tau$'], [
    spec('All switches (the main estimate)', r0),
    spec('Without switches back to a former employer', rx),
    spec('Internships, student and seasonal jobs set apart', rc),
    ['A prefactor for each industry', '--', f(ks.common_d_A, 2), '--', '--'],
    ['Switches up to 2019', f(kp.estimate['ratio/through_2019/a'], 1), f(kc.d[(1.0, 1.0)], 2), f(kc.b_lnT[(1.0, 1.0)], 2), f(kc.c_lntau[(1.0, 1.0)], 2)],
    [r'\quad with two years added to each duration', '--', f(kc.d[(2.0, 2.0)], 2), f(kc.b_lnT[(2.0, 2.0)], 2), f(kc.c_lntau[(2.0, 2.0)], 2)]])
zs = [r0.zeta, rx.zeta, rc.zeta, ks.common_d_A, kc.d[(1.0, 1.0)], kc.d[(2.0, 2.0)]]
assert abs(r0.exponent_spent - kp.estimate['loglinear/all_years/b_lnT']) < 1e-4 and abs(r0.exponent_away + kp.estimate['loglinear/all_years/c_lntau']) < 1e-4
fe = pd.read_csv(O / '180_kernel_deviations/former_employer_share.csv')
fe = fe[fe.months_spent == 'all'].set_index('months_away')
assert fe.n_chosen.sum() == r0.returns_fitted
fes = lambda bins: 100 * (fe.share_former_employer[bins] * fe.n_chosen[bins]).sum() / fe.n_chosen[bins].sum()     # per cent of returns that go to a former employer
NUM.update(kdmin=f(min(zs), 2), kdmax=f(max(zs), 2), kdx=f(rx.zeta, 2), kKx=f(rx.kappa, 1), kspent=f(r0.exponent_spent, 2), kaway=f(-r0.exponent_away, 2),
           kxspent=f(rx.exponent_spent, 2), kxaway=f(-rx.exponent_away, 2), kdc=f(rc.zeta, 2),
           kfeall=f(100 * (1 - rx.returns_fitted / r0.returns_fitted), 0), kfenear=f(fes(['0-5', '5-12']), 0),
           kfefar=f(fes(['180-259', '259-372', '372+']), 0))
gx = pd.read_csv(O / '179_kernel_grid_sqrt2/kernel_grid_sqrt2.csv')
gx = gx[(gx.estimable == 1) & (gx.n_chosen >= 200)].copy()
gx['gap'] = 100 * (gx.OR_kernel / gx.OR - 1)
brief = gx[(gx.T_bin == 1) & (gx.tau_hi_m <= 36)]          # held for under five months, left up to three years ago
assert len(brief) == 4
NUM.update(kfgcells=str(len(gx)), kfgwithin=f(100 * (gx.gap.abs() <= 20).mean(), 0), kfgmed=f(gx.gap.abs().median(), 0),
           # the largest gap is rounded up, so that "at most x%" is true of every cell
           kfgmax=str(int(np.ceil(gx.gap.abs().max()))))
sk = pd.read_csv(O / '180_kernel_deviations/short_stays_by_kind.csv')
sk = sk[sk.months_spent == '0-5']
KINDS = [('internship (title)', 'Internship'), ('student or seasonal job (title)', 'Student or seasonal job'),
         ('other, May-June to July-Sept', 'Other, over a summer'), ('other', 'Other')]
AW = ['5-12', '12-22', '22-36']
nk = sk.groupby('kind').n_options.sum()
assert set(nk.index) == {k for k, _ in KINDS}, nk
rows = []
for k, lab in KINDS:
    r_ = [lab, f'{100 * nk[k] / nk.sum():.0f}\\%']
    for aw in AW:
        q = sk[(sk.kind == k) & (sk.months_away == aw)].iloc[0]
        r_ += [ci(q.OR, q.ci_lo, q.ci_hi, 1), f(q.kernel, 1)] if q.n_chosen >= 100 else ['--', f(q.kernel, 1)]
    rows.append(r_)
write('tab09f_kernel_brief', 'lrcrcrcr', ['Kind of stay', 'Share', 'Estimated', 'Eq.', 'Estimated', 'Eq.', 'Estimated', 'Eq.'], rows,
      prehead=[r' & & \multicolumn{2}{c}{Left 5--12 months ago} & \multicolumn{2}{c}{12--22 months ago} & \multicolumn{2}{c}{22--36 months ago} \\',
               r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}'])
qi = sk[(sk.kind == 'internship (title)') & sk.months_away.isin(AW)]
qo = sk[sk.kind.isin(['other', 'other, May-June to July-Sept']) & sk.months_away.isin(AW)]
assert len(qi) == 3 and len(qo) == 6 and (qi.n_chosen >= 100).all() and (qo.n_chosen >= 100).all()
cp = pd.read_csv(O / '180_kernel_deviations/composition.csv')
cp = cp[(cp.by == 'months spent (single stays)') & (cp.bin == '0-5')].iloc[0]
assert cp.options == nk.sum() and abs(cp.internship - nk['internship (title)'] / nk.sum()) < 1e-9, 'short_stays_by_kind.csv and composition.csv count different stays'
gs = pd.read_csv(O / '180_kernel_deviations/grid_summary.csv').set_index('sample')
assert int(gs.cells_200plus['all']) == len(gx) and abs(gs.largest_abs_gap_pct['all'] - gx.gap.abs().max()) < 1e-6, 'the grid of 180 is not that of 179'
gd = pd.read_csv(O / '180_kernel_deviations/grids.csv')
# the equation relative to the free estimate (per cent) in the four cells of `brief`, on all switches and with
# internships, student and seasonal jobs set apart: it is below the estimate in every one of them
short = lambda s: gd[(gd['sample'] == s) & (gd.T_bin == 1) & (gd.tau_bin <= 4)].kernel_vs_free_pct
assert len(short('all')) == len(short('C')) == 4 and (short('all') < 0).all() and (short('C') < 0).all()
assert np.allclose(np.sort(short('all').to_numpy()), np.sort(brief.gap.to_numpy()), atol=1e-6)
NUM.update(kinternpct=f(100 * nk['internship (title)'] / nk.sum(), 0),
           kbriefnotitle=f(100 * cp.no_title, 0), kinternlo=f((qi.OR / qi.kernel).min(), 1), kinternhi=f((qi.OR / qi.kernel).max(), 1),
           kinternfe=f(100 * (qi.share_former_employer * qi.n_chosen).sum() / qi.n_chosen.sum(), 0),
           # the largest gap is rounded up, so that "within x%" is true of every cell
           kbriefother=str(int(np.ceil(100 * (qo.OR / qo.kernel - 1).abs().max()))),
           kbriefgaplo=f(short('all').abs().min(), 0), kbriefgaphi=f(short('all').abs().max(), 0),
           kbriefcgaplo=f(short('C').abs().min(), 0), kbriefcgaphi=f(short('C').abs().max(), 0),
           kcwithin=f(100 * gs.share_within_20pct['C'], 0))

# ------------------------------------------------------------------ 8. role hierarchy and role choice
v4 = pd.read_csv(OC / '102_role/v4_hierarchy.csv')
pot = pd.read_csv(OC / '127_role_ladder_v2/potential.csv').set_index('role').potential_pre2020
NUM['nrolechg'] = n0(v4.volume_total.sum() / 2)
v4 = v4[v4.role != 'unemployed'].sort_values('potential_exUnemp', ascending=False)
write('tab13_role_scores', 'lrrrrrrr', ['Role', 'Score', 'Score, to 2019', 'Role changes', 'Share, 1--2', '3--5', r'$\geq 6$', 'Log gain'],
      [[esc(r.role), f(r.potential_exUnemp, 3), f(pot.get(r.role, np.nan), 3), n0(r.volume_total), f(100 * r.share_stage_0_2, 2), f(100 * r.share_stage_3_5, 2),
        f(100 * r.share_stage_6p, 2), f(r.stage_gain_log, 2)] for r in v4.itertuples()])
NUM.update(spread=f(v4.potential_exUnemp.max() - v4.potential_exUnemp.min(), 2),
           spear=f(v4[['potential_exUnemp', 'stage_gain_log']].corr(method='spearman').iloc[0, 1], 2),
           growthcorr=f(v4[['potential_exUnemp', 'growth_slope_2000_2023']].corr().iloc[0, 1], 2))
# scores against growth in five windows of years, for roles and for industries (178); the windows are written out in the SI text
gw = pd.read_csv(OC / '178_role_growth_check/growth_by_window.csv')
for sp_, p_ in (('roles', ''), ('industries', 'i')):
    g_ = gw[gw.space == sp_]
    assert list(g_.window) == ['2000-2023', '2005-2023', '2008-2024', '2010-2019', '2012-2022'], 'windows differ from those named in the SI text'
    NUM.update({p_ + 'growthlo': f(g_.pearson_score_growth.min(), 2), p_ + 'growthhi': f(g_.pearson_score_growth.max(), 2),
                p_ + 'growthshare': f(100 * g_.share_of_imbalance_from_growth_differences.max(), 0)})
NUM['ihfit'] = f(100 * gw[gw.space == 'industries'].share_of_imbalance_from_score_differences.iloc[0], 1)
assert NUM['growthlo'] == NUM['growthcorr'], 'the 2000-2023 window of 178 should be the lowest and equal the correlation from 102'
# the same with growth measured as the change between an earlier and a later part of the period; the three splits are written out in the SI text
gs = pd.read_csv(OC / '178_role_growth_check/growth_by_split.csv')
for sp_, p_ in (('roles', ''), ('industries', 'i')):
    g_ = gs[gs.space == sp_]
    assert list(g_.earlier + ' ' + g_.later) == ['2008-2015 2016-2024', '2008-2013 2020-2024', '2000-2011 2012-2023'], 'splits differ from those named in the SI text'
    NUM.update({p_ + 'gsplitlo': f(g_.pearson_score_growth.min(), 2), p_ + 'gsplithi': f(g_.pearson_score_growth.max(), 2),
                p_ + 'gsplitshare': f(100 * g_.share_of_imbalance_from_growth_differences.max(), 0)})
co = pd.read_csv(OC / '127_role_ladder_v2/coefs.csv').set_index('fit')
SL = {'0-2': 'At most two earlier jobs', '3-5': 'Three to five', '6+': 'Six or more', 'pooled': 'All stages pooled'}
write('tab14_role_choice', 'lrrr', ['Career stage', 'Role changes', r'$\eta$ (s.e.)', r'$\mu$ (s.e.)'],
      [[SL[k], n0(co.n_moves[k]), f'{f(co.eta[k], 3)} ({f(co.eta_se[k], 3)})', f'{f(co.mu[k], 3)} ({f(co.mu_se[k], 3)})'] for k in SL])
tk = pd.read_csv(OC / '143_next_role_topk/next_role_topk.csv').query("stage == 'all'")
VV = [('occupancy only', 'Prevalence in the destination industry'), ('+ ladder (stage eta)', r'\quad with the score, by stage'),
      ('+ memory (mu)', r'\quad with roles held before')]
write('tab14b_role_topk', 'lrrrrr', ['Model', '$k=1$', '2', '3', '4', '5'],
      [[lab] + [f(100 * tk[(tk.variant == v) & (tk.k == k)].accuracy.iloc[0], 1) for k in range(1, 6)] for v, lab in VV])
NUM.update(nroletrain=n0(co.n_moves['pooled']), nroletest=n0(tk.n_moves.max()))

# ------------------------------------------------------------------ 9. model parameters and evaluation
# (tab15-tab18b and their macros are still written, but supplementary.tex does not include them)
ex = pd.read_csv(OC / '171_exit_law/params.csv').set_index('param')
import json
mp = json.load(open(OC / '171_exit_law/model_parameters_clean.json'))
e = lambda p: f'{f(ex.value[p], 3)} ({f(ex.se[p], 3)})'
write('tab15_parameters', 'llll', ['Rule', 'Parameter', 'Value', 'Estimated from'], [
    ['Leaving the industry', '$h_0$', e('h0'), 'yearly exit rates, 2006--2019'], ['', r'$\lambda$', e('lambda'), ''], ['', '$c$', e('c'), ''],
    ['Exploring or returning', r'$\rho$', f(mp['rho'], 3), 'all switches, 2008--2024'], ['', r'$\gamma$', f(mp['gamma'], 3), ''],
    ['Choice of a new industry', r'$\alpha$ (size)', f(mp['edu'][0], 2), 'explorations before 2020'], ['', r'$\beta$ (skill distance)', f(mp['edu'][1], 1), ''],
    ['', r'$\delta$ (education affinity)', f(mp['edu'][2], 2), ''],
    ['Choice among industries held before', '$w$', f(mp['w'], 2), 'returns with two or more options'],
    ['Keeping the role at an industry switch', '$q$', f(mp['keep'], 3), 'switches with both roles recorded'],
    ['Exploring or returning, roles', r'$\rho_r$', f(mp['rho_r'], 3), 'role-changing switches'], ['', r'$\gamma_r$', f(mp['gam_r'], 3), ''],
    ['Choice of a new role', r'$\eta$, $\leq 2$ earlier jobs', f(mp['eta'][0], 3), 'role changes before 2020'], ['', r'$\eta$, 3--5', f(mp['eta'][1], 3), ''],
    ['', r'$\eta$, $\geq 6$', f(mp['eta'][2], 3), ''], ['Choice among roles held before', '$w_r$', f(mp['w_r'], 2), 'role returns with two or more options'],
    r'\midrule',
    ['History-blind comparison', r'$\alpha$ (size)', f(mp['base'][0], 2), 'as above, without the education term'],
    ['', r'$\beta$ (skill distance)', f(mp['base'][1], 1), '']])
wf = pd.read_csv(OC / '111_walkforward/yearly.csv').merge(pd.read_csv(OC / '111_walkforward/params.csv'), on='yr')
write('tab16_walkforward', 'rrrrrrrrrr', ['Test year', 'Switches', 'Rules', 'Size only', 'Most recent', r'$\rho$', r'$\gamma$', r'$\alpha$', r'$\beta$', '$w$'],
      [[str(int(r.yr)), n0(r.n), f(r.top1, 3), f(r.size_top1, 3), f(r.recent_top1, 3), f(r.rho, 3), f(r.gamma, 3), f(r.alpha, 2), f(r.beta, 1), f(r.w, 2)] for r in wf.itertuples()])
l1 = pd.read_csv(OC / '100_simulate_eval/l1_person.csv')
dt = pd.read_csv(OC / '100_simulate_eval/dest_topk.csv').pivot(index='year', columns='model', values=['top1', 'top3', 'n'])
rows = []
for r in l1.itertuples():
    y = str(r.year)
    rows.append([y.capitalize() if y == 'pooled' else y, n0(r.n), f(r.auc, 3), f(100 * r.pred_rate, 2), f(100 * r.actual_rate, 2), n0(dt.loc[y, ('n', 'epr')]),
                 f(dt.loc[y, ('top1', 'epr')], 3), f(dt.loc[y, ('top1', 'aggmix')], 3), f(dt.loc[y, ('top3', 'epr')], 3), f(dt.loc[y, ('top3', 'aggmix')], 3)])
write('tab17_frozen', 'lrrrrrrrrr', ['Year', 'Worker-years', 'AUC', r'Predicted (\%)', r'Observed (\%)', 'Switches', 'Rules', 'Aggregate', 'Rules', 'Aggregate'], rows,
      prehead=[r' & \multicolumn{4}{c}{Leaving the industry} & & \multicolumn{2}{c}{Ranked first} & \multicolumn{2}{c}{Among first three} \\',
               r'\cmidrule(lr){2-5}\cmidrule(lr){7-8}\cmidrule(lr){9-10}'])
ea = pd.read_csv(OC / '124_top3/results.csv').set_index('model')
write('tab17b_education', 'lrrr', ['', 'Top-ranked', 'Top three', 'Switches'],
      [[lab, f(ea.top1[k], 3), f(ea.top3[k], 3), n0(ea.n[k])] for k, lab in (('with edu', 'With the education term'), ('no edu', 'Without it'))])
cv = pd.read_csv(OC / '120_replay_edu/curves.csv')
write('tab18_replay', 'rrrrrrrrrr', ['Switch', 'Workers', 'Obs.', 'Rules', 'Blind', 'Obs.', 'Rules', 'Blind', 'Obs.', 'Rules'],
      [[str(int(r.k)), n0(r.n), f(r.real_fresh, 3), f(r.edu_fresh, 3), f(r.nm_fresh, 3), f(r.real_S, 2), f(r.edu_S, 2), f(r.nm_S, 2), f(r.real_R, 2), f(r.edu_Rm, 2)] for r in cv.itertuples()])
rp = bm[bm.index.str.startswith('replay')]
write('tab18b_replay_seeds', 'lrrrrr', ['Draw of workers', 'Exploration, rules', 'Exploration, blind', 'Industries, rules', 'Industries, blind', 'Roles, rules'],
      [[esc(k.replace('replay seed ', 'Seed ').replace(' (canonical)', '')), f(r.replay_fresh_MAE, 3), f(r.replay_fresh_MAE_blind, 3), f(r.replay_S_MAE, 3),
        f(r.replay_S_MAE_blind, 3), f(r.replay_Rm_MAE, 3)] for k, r in rp.iterrows()])
NUM.update(auc=f(l1.set_index('year').auc['pooled'], 2), topone=f(100 * dt.loc['pooled', ('top1', 'epr')], 1), toponeagg=f(100 * dt.loc['pooled', ('top1', 'aggmix')], 1),
           wfmin=f(wf.top1.min(), 2), wfmax=f(wf.top1.max(), 2), wfsize=f(wf.size_top1.max(), 2), wfrecent=f(wf.recent_top1.max(), 2),
           hzero=f(ex.value['h0'], 3), lam=f(ex.value['lambda'], 2), cc=f(ex.value['c'], 2))

# ------------------------------------------------------------------ 10. with and without cleaning
ba = pd.read_csv(OC / '165_before_after/before_after.csv').set_index('quantity')
BA = [('industry switches 2008-2024', 'Industry switches, 2008--2024', 0), ('return share among switches with S >= 2', r'Share of returns among switches with $S\geq 2$', 3),
      ('law rho', r'Exploration law: $\rho$', 3), ('law gamma', r'\quad $\gamma$', 3), ('P_new at S = 2', r'$P_{\mathrm{new}}$ at $S=2$', 3),
      ('P_new at S = 8', r'$P_{\mathrm{new}}$ at $S=8$', 3), ('gamma, workers with >= 8 switches', r'$\gamma$, workers with at least eight switches', 3),
      ('logit: S keeps this share of its stand-alone coefficient', r'Share of the $\ln S$ coefficient kept when career age is added', 3),
      ('role law exponent (R 2-5)', 'Exploration exponent for roles', 3),
      ('OR_return', 'Return odds ratio', 2), ('OR_return_no_rejoin', r'\quad excluding former employer', 2), ('share_rejoin', 'Share of switches that rejoin a former employer', 3),
      ('OR_b_0_2', 'Left less than 2 years ago', 1), ('OR_b_2_5', 'Left 2--5 years ago', 1), ('OR_b_5_10', 'Left 5--10 years ago', 1), ('OR_b_10p', 'Left 10 or more years ago', 1),
      ('OR_most_recent', 'Industry left most recently', 1), ('OR_earlier', 'Industries left earlier', 1),
      ('role-space return odds ratio', 'Return odds ratio for roles', 2),
      ('role changes in the 5% extract', r'Role changes (5\% of workers)', 0), ('eta_0-2', r'$\eta$, at most two earlier jobs', 3), ('eta_3-5', r'$\eta$, three to five', 3),
      ('eta_6+', r'$\eta$, six or more', 3)]
rows = []
for k, lab, d in BA:
    r = ba.loc[k]
    r = r.iloc[0] if isinstance(r, pd.DataFrame) else r
    rows.append([lab, n0(r.paper) if d == 0 else f(r.paper, d), n0(r.cleaned) if d == 0 else f(r.cleaned, d)])
write('tab19_cleaning_effect', 'lrr', ['', 'Records as reported', 'Cleaned records'], rows)

# ------------------------------------------------------------------ 11. which earlier industry; role memory; hierarchy fit
rk = pd.read_csv(OC / '142_return_shares/return_by_recency_rank.csv').query("universe == 'two_or_more_returnable'")
pv = rk.pivot(index='recency_rank', columns='sample', values=['n_candidates', 'share_chosen', 'share_uniform'])
write('tab07c_recency_rank', 'lrrrrrr', ['Order of leaving', 'Industries', 'Chosen', 'At random', 'Industries', 'Chosen', 'At random'],
      [[('1 (most recent)' if str(k) == '1' else str(k).replace('+', ' or more'))]
       + sum([[n0(pv.loc[k, ('n_candidates', s)]), f(100 * pv.loc[k, ('share_chosen', s)], 1), f(100 * pv.loc[k, ('share_uniform', s)], 1)]
              for s in ('all_switches', 'excluding_former_employer')], []) for k in pv.index])
ts = pd.read_csv(OC / '142_return_shares/return_by_tenure_share.csv').query("sample == 'all_switches'")
write('tab07d_time_share', 'lrrrrr', ['Share of earlier time', 'Mean share', 'Industries', 'Chosen', 'At random', 'In proportion to time'],
      [[r.f_bin.replace('-', '--'), f(100 * r.f_mean, 1), n0(r.n_candidates), f(100 * r.share_chosen, 1), f(100 * r.share_uniform, 1),
        f(100 * r.share_time_proportional, 1)] for r in ts.itertuples()])
NUM.update(rkfirst=f(100 * pv.loc[pv.index[0], ('share_chosen', 'all_switches')], 0), rkunif=f(100 * pv.loc[pv.index[0], ('share_uniform', 'all_switches')], 0),
           nretmulti=n0(rk[rk['sample'] == 'all_switches'].n_return_moves.iloc[0]),
           tslow=f(100 * ts.share_chosen.iloc[0], 0), tshigh=f(100 * ts.share_chosen.iloc[-1], 0))
sr = pd.read_csv(OC / '102_role/v2_samerole.csv').set_index(['model', 'feature'])
g3 = lambda m_, f_: ci(sr.OR[(m_, f_)], sr.OR_lo[(m_, f_)], sr.OR_hi[(m_, f_)])
write('tab07e_same_role', 'lrccc', ['Workers', 'Switches', 'Earlier job in the current role', 'In another role', 'Ratio'],
      [[lab, n0(sr.n_menus[(m_ + '_split', 'ret_same_role')]), g3(m_ + '_split', 'ret_same_role'), g3(m_ + '_split', 'ret_diff_role'), g3(m_ + '_split', 'same_minus_diff')]
       for m_, lab in (('all', 'All'), ('changer', 'Had changed role before'), ('stayer', 'Had not'))])
rr = pd.read_csv(OC / '102_role/v3_mirror.csv').set_index('metric')
NUM.update(roleor=f(float(rr.value['OR_is_role_return_gated']), 2), roleorci=str(rr.notes['OR_is_role_return_gated']).split('95% CI ')[1].split(';')[0].replace('-', '--'),
           srsame=f(sr.OR[('changer_split', 'ret_same_role')], 1), srdiff=f(sr.OR[('changer_split', 'ret_diff_role')], 1),
           srratio=f(sr.OR[('changer_split', 'same_minus_diff')], 2))
fl = pd.read_csv(OC / '102_role/role_flows.csv')
v4a = pd.read_csv(OC / '102_role/v4_hierarchy.csv')
sc = dict(zip(v4a.role, v4a.potential_exUnemp))
Fm = {(a_, b_): n_ for a_, b_, n_ in fl[['cur_role', 'nxt_role', 'n']].itertuples(index=False)}
rl_ = sorted(r for r in sc if r != 'unemployed')
num = den = agree = tot = 0.0
for i_, a_ in enumerate(rl_):
    for b_ in rl_[i_ + 1:]:
        if (a_, b_) in Fm and (b_, a_) in Fm:
            y_ = np.log(Fm[(a_, b_)] / Fm[(b_, a_)]); p_ = sc[b_] - sc[a_]; w_ = Fm[(a_, b_)] + Fm[(b_, a_)]
            num += w_ * (y_ - p_) ** 2; den += w_ * y_ ** 2
            net = abs(Fm[(a_, b_)] - Fm[(b_, a_)]); tot += net; agree += net * (np.sign(y_) == np.sign(p_))
NUM.update(hfit=f(100 * (1 - num / den), 1), hsign=f(100 * agree / tot, 0), rrho=f(bm.loc['canonical', 'role_rho'], 2), rgam=f(bm.loc['canonical', 'role_gamma'], 2),
           replayk=str(int(cv.k.max())), nreplay=n0(cv.n.iloc[0]), keep=f(mp['keep'], 3),
           rpfresh=f(rp.replay_fresh_MAE.iloc[0], 3), rpfreshblind=f(rp.replay_fresh_MAE_blind.iloc[0], 3), rps=f(rp.replay_S_MAE.iloc[0], 2),
           rpsblind=f(rp.replay_S_MAE_blind.iloc[0], 2), rprole=f(rp.replay_Rm_MAE.iloc[0], 2), eduone=f(ea.top1['with edu'], 3), eduzero=f(ea.top1['no edu'], 3))
assert NUM['hfit'] == f(100 * gw[gw.space == 'roles'].share_of_imbalance_from_score_differences.iloc[0], 1), 'share from the role scores: 178 and 102 differ'

(T / 'numbers.tex').write_text(''.join(f'\\newcommand{{\\N{k}}}{{{v}}}\n' for k, v in NUM.items()), encoding='utf-8')
print('macros', len(NUM))
