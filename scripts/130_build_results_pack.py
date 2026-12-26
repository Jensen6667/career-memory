# -*- coding: utf-8 -*-
"""130: assemble the results pack (share/career_results_pack/).
Copies the final result tables behind Results 1-4 / Fig 1-4 under plain names, drops
superseded or degenerate rows, and bundles the figure scripts and current figures.
README.md is written by hand next to this script's output. Re-run after any refit."""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import ast
import json
import shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import ROOT, OUTPUTS

import numpy as np
import pandas as pd

PACK = ROOT / 'share' / 'career_results_pack'
if PACK.exists():
    shutil.rmtree(PACK)
for d in ('1_exploration', '2_memory', '3_hierarchy', '4_model', '5_extra', 'scripts', 'figures'):
    (PACK / d).mkdir(parents=True)

# ---------------- 5. flow tables (131, full population) ----------------
for fn in ('industry_switch_matrix_2008_2024.csv', 'industry_switch_matrix_by_year.csv',
           'role_share_by_year.csv', 'role_share_by_stage.csv',
           'role_flows_by_year.csv', 'role_flows_by_stage.csv'):
    shutil.copy(OUTPUTS / '131_flow_tables' / fn, PACK / '5_extra' / fn)
for fn in ('employers.csv', 'firm_flows.csv'):           # employer-level flows
    shutil.copy(OUTPUTS / '132_firm_flows' / fn, PACK / '5_extra' / fn)
# directed skill distance used in the paper (106, Methods eq. for d(i->j)); all ordered pairs
sd = pd.read_csv(OUTPUTS / '106_dist_fix/dist_fixed.csv')[['i', 'j', 'd_asym_new']]
sd.columns = ['origin_industry', 'destination_industry', 'd_directed']
sd = sd.sort_values(['origin_industry', 'destination_industry']).reset_index(drop=True)
sm = pd.read_csv(OUTPUTS / '131_flow_tables/industry_switch_matrix_2008_2024.csv')
frame = set(sm.origin_industry) | set(sm.destination_industry)
assert len(sd) == 147 * 146 and set(sd.origin_industry) == frame == set(sd.destination_industry)
assert (sd.origin_industry != sd.destination_industry).all() and (sd.d_directed >= 0).all()
sd.to_csv(PACK / '5_extra/industry_skill_distance.csv', index=False)
# skills behind the distance: 20 per industry by share and by idf x share. They come from a rebuilt
# skill pool, so the tables are shipped only if that pool reproduces the paper's distances
rb = pd.read_csv(OUTPUTS / '144_skill_pool_rebuild/dist_rebuilt.csv').rename(
    columns={'i': 'origin_industry', 'j': 'destination_industry'})
chk = sd.merge(rb, on=['origin_industry', 'destination_industry'], validate='one_to_one')
assert len(chk) == len(sd) and np.corrcoef(chk.d_directed, chk.d_asym)[0, 1] > 0.999
assert 0.9 < (chk.d_asym / chk.d_directed).min() and (chk.d_asym / chk.d_directed).max() < 1.1
for fn, by in (('industry_top_skills.csv', 'share'), ('industry_top_weighted_skills.csv', 'weighted_share')):
    t = pd.read_csv(OUTPUTS / '144_skill_pool_rebuild' / fn, keep_default_na=False)
    assert len(t) == 147 * 20 and set(t.industry) == frame and (t.skill != '').all()
    assert (t['rank'].values.reshape(147, 20) == np.arange(1, 21)).all()
    assert ((t.share > 0) & (t.share < 1)).all() and (t.idf >= 0).all()
    assert (np.diff(t[by].values.reshape(147, 20), axis=1) <= 0).all()      # ranked by this column
    if by == 'weighted_share':
        assert np.allclose(t.weighted_share, t.share * t.idf)
    shutil.copy(OUTPUTS / '144_skill_pool_rebuild' / fn, PACK / '5_extra' / fn)

# ---------------- 1. exploration ----------------
d = pd.read_csv(OUTPUTS / '125_pnew_fullhist/pnew_fullpop.csv')
d['p_new'] = d.n_new / d.n
d.rename(columns={'win': 'window'}).to_csv(PACK / '1_exploration/exploration_pnew_by_S.csv', index=False)
f = pd.read_csv(OUTPUTS / '125_pnew_fullhist/fits.csv')
f = f[f.file == 'pnew_fullpop.csv'].drop(columns=['file']).rename(columns={'win': 'window'})
f.to_csv(PACK / '1_exploration/exploration_law_fits.csv', index=False)
shutil.copy(OUTPUTS / 'fig3_data/lifecycle_stage.csv', PACK / '1_exploration/lifecycle_by_stage.csv')
j = json.load(open(OUTPUTS / 'fig1_v2_data.json'))
pd.DataFrame({'job_changes': [int(k) for k in j['switch_hist']],
              'share_of_movers_pct': list(j['switch_hist'].values())}) \
  .to_csv(PACK / '1_exploration/job_changes_per_mover.csv', index=False)
shutil.copy(OUTPUTS / '102_role/v1_clock.csv', PACK / '1_exploration/breadth_vs_career_age.csv')
shutil.copy(OUTPUTS / '109_model_joint/role_pnew_canonical.csv', PACK / '1_exploration/role_pnew_by_R.csv')

# ---------------- 2. memory ----------------
r = pd.read_csv(OUTPUTS / '126_boomerang_or/results.csv')
keep = {'canonical_gated': 'main', 'decay_bands': 'decay_by_years_away',
        'decay_bands_expo': 'decay_by_years_away_exposure_adjusted',
        'recency_origin_excluded': 'recency'}
r[['sample', 'model']] = r.model.str.split('/', expand=True)
r = r[r.model.isin(keep)].copy()
r['model'] = r.model.map(keep)
r['sample'] = r['sample'].map({'all': 'all_switches', 'excl_boom': 'excluding_former_employer'})
r['feat'] = r.feat.replace({'ret_g': 'history', 'ld_c': 'log_skill_distance', 'lpop': 'log_destination_size',
                            'b_0_2': 'history_left_0_2y', 'b_2_5': 'history_left_2_5y',
                            'b_5_10': 'history_left_5_10y', 'b_10p': 'history_left_10y_plus',
                            'ret_x_lexpo': 'history_x_log_exposure',
                            'ret_recent2': 'history_most_recent', 'ret_older2': 'history_older'})
r.rename(columns={'feat': 'term', 'menus': 'n_choice_sets'}) \
 .to_csv(PACK / '2_memory/return_odds_ratios.csv', index=False)
ys = []
for s, fn in (('all_switches', 'yearly_all.csv'), ('excluding_former_employer', 'yearly_excl_boom.csv')):
    y = pd.read_csv(OUTPUTS / f'126_boomerang_or/{fn}')
    y['sample'] = s
    y['ci_lo'] = np.exp(np.log(y.OR) - 1.96 * y.se); y['ci_hi'] = np.exp(np.log(y.OR) + 1.96 * y.se)
    ys.append(y[['sample', 'yr', 'OR', 'ci_lo', 'ci_hi']])
pd.concat(ys).rename(columns={'yr': 'destination_year'}).to_csv(PACK / '2_memory/return_odds_ratio_yearly.csv', index=False)
pd.read_csv(OUTPUTS / '109_model_joint/loo.csv').rename(columns={'left_out': 'industry_left_out'}) \
  .to_csv(PACK / '2_memory/leave_one_industry_out.csv', index=False)
c = pd.read_csv(OUTPUTS / '128_controls_noboom/results.csv')
c[['sample', 'model']] = c.model.str.split('/', expand=True)
c['sample'] = c['sample'].map({'all': 'all_switches', 'excl_boom': 'excluding_former_employer'})
c['model'] = c.model.map({'canonical_ref': 'history_no_exit_requirement',
                          'taste_runaware': 'history_no_exit_requirement + later_entry',
                          'gated_ref': 'history', 'decay_bands': 'decay_by_years_away', 'recency': 'recency',
                          'taste_runaware_gated': 'history + later_entry',
                          'gated_ref_hm': 'history (workers with a major)',
                          'edu_gate': 'history + education_affinity (workers with a major)'})
c['feat'] = c.feat.replace({'ret_g': 'history', 'ret_u': 'history_no_exit_requirement', 'fut3': 'later_entry',
                            'edu': 'education_affinity_z', 'ld_c': 'log_skill_distance',
                            'lpop': 'log_destination_size', 'b_0_2': 'history_left_0_2y',
                            'b_2_5': 'history_left_2_5y', 'b_5_10': 'history_left_5_10y',
                            'b_10p': 'history_left_10y_plus', 'ret_recent': 'history_most_recent',
                            'ret_older': 'history_older'})
c.rename(columns={'feat': 'term', 'menus': 'n_choice_sets'}) \
 .to_csv(PACK / '2_memory/preference_controls_second_sample.csv', index=False)
sh = pd.read_csv(OUTPUTS / '126_boomerang_or/shares.csv')
sh = sh[['n_switches', 'share_boom_dest_all', 'n_gated_returns', 'share_boom_dest_among_gated_returns',
         'w_recency_origin_excluded', 'share_return_to_most_recent', 'n_return_moves_for_w']]
sh.columns = ['n_switches', 'share_rejoining_former_employer', 'n_returns',
              'share_of_returns_rejoining_former_employer', 'recency_weight_w',
              'share_of_returns_to_most_recent_industry', 'n_returns_used_for_w']
sh.to_csv(PACK / '2_memory/former_employer_and_recency_weight.csv', index=False)
for fn in ('return_by_tenure_share.csv', 'return_by_recency_rank.csv'):   # 142, raw counts for Fig. 2 d1/d2
    shutil.copy(OUTPUTS / '142_return_shares' / fn, PACK / '2_memory' / fn)
shutil.copy(OUTPUTS / '102_role/v3_mirror.csv', PACK / '2_memory/role_return_audit.csv')
shutil.copy(OUTPUTS / '102_role/v2_samerole.csv', PACK / '2_memory/same_role_premium.csv')

# ---------------- 3. hierarchy ----------------
shutil.copy(OUTPUTS / '102_role/role_flows.csv', PACK / '3_hierarchy/role_flows.csv')
v4 = pd.read_csv(OUTPUTS / '102_role/v4_hierarchy.csv')
p = pd.read_csv(OUTPUTS / '127_role_ladder_v2/potential.csv')
s = v4[['role', 'potential_exUnemp', 'volume_total', 'growth_slope_2000_2023',
        'share_stage_0_2', 'share_stage_3_5', 'share_stage_6p', 'stage_gain_log']] \
    .rename(columns={'potential_exUnemp': 'score_all_years', 'volume_total': 'n_role_changes'})
s = s.merge(p[['role', 'potential_pre2020']].rename(columns={'potential_pre2020': 'score_pre2020'}),
            on='role', how='left')
s.sort_values('score_all_years', ascending=False).to_csv(PACK / '3_hierarchy/role_scores.csv', index=False)
co = pd.read_csv(OUTPUTS / '127_role_ladder_v2/coefs.csv').rename(columns={'fit': 'career_stage'})
co.to_csv(PACK / '3_hierarchy/stage_coefficients.csv', index=False)
shutil.copy(OUTPUTS / '127_role_ladder_v2/top1.csv', PACK / '3_hierarchy/next_role_top1.csv')
shutil.copy(OUTPUTS / '143_next_role_topk/next_role_topk.csv', PACK / '3_hierarchy/next_role_topk.csv')
# the same evaluation by destination industry (143): three variants, k = 1 and 3
TOPK_VARIANTS = ['occupancy only', '+ ladder (stage eta)', '+ memory (mu)']
tk = pd.read_csv(OUTPUTS / '143_next_role_topk/next_role_topk.csv')
ti = pd.read_csv(OUTPUTS / '143_next_role_topk/next_role_topk_by_industry.csv')
ti = ti[ti.variant.isin(TOPK_VARIANTS) & ti.k.isin([1, 3])].copy()
ti['variant'] = pd.Categorical(ti.variant, TOPK_VARIANTS, ordered=True)
ti = ti.sort_values(['destination_industry', 'variant', 'k']).reset_index(drop=True)
assert len(ti) == 147 * 3 * 2
chk = ti.groupby(['variant', 'k'], observed=True)[['n_moves', 'n_hit']].sum()
ref = tk[tk.stage == 'all'].set_index(['variant', 'k'])[['n_moves', 'n_hit']]
assert all((chk.loc[ix] == ref.loc[ix]).all() for ix in chk.index), 'by-industry top-k does not add up'
ti.to_csv(PACK / '3_hierarchy/next_role_topk_by_industry.csv', index=False)

# ---------------- 4. model ----------------
shutil.copy(OUTPUTS / 'fig5_data/hazard_bands.csv', PACK / '4_model/hazard_bands.csv')
pd.read_csv(OUTPUTS / '100_simulate_eval/l1_person.csv').to_csv(PACK / '4_model/frozen_eval_exit_auc.csv', index=False)
pd.read_csv(OUTPUTS / '100_simulate_eval/dest_topk.csv') \
  .replace({'model': {'epr': 'history_dependent', 'aggmix': 'aggregate_choice_model'}}) \
  .to_csv(PACK / '4_model/frozen_eval_destination.csv', index=False)
pd.read_csv(OUTPUTS / '111_walkforward/yearly.csv') \
  .rename(columns={'yr': 'test_year', 'top1': 'model_top1', 'size_top1': 'size_only_top1',
                   'recent_top1': 'most_recent_industry_top1'}) \
  .to_csv(PACK / '4_model/walkforward_yearly.csv', index=False)
pd.read_csv(OUTPUTS / '111_walkforward/params.csv').rename(columns={'yr': 'test_year'}) \
  .to_csv(PACK / '4_model/walkforward_params.csv', index=False)
cv = pd.read_csv(OUTPUTS / '120_replay_edu/curves.csv')
cv = cv[[c for c in cv.columns if not c.endswith('_rw')]]
cv = cv.rename(columns={'k': 'switch_index', 'real_fresh': 'observed_exploration_share',
                        'edu_fresh': 'model_exploration_share', 'nm_fresh': 'history_blind_exploration_share',
                        'real_S': 'observed_distinct_industries', 'edu_S': 'model_distinct_industries',
                        'nm_S': 'history_blind_distinct_industries',
                        'real_R': 'observed_distinct_roles', 'edu_Rm': 'model_distinct_roles',
                        'role_obs_share': 'share_steps_with_recorded_role'})
cv = cv[['switch_index', 'n', 'observed_exploration_share', 'model_exploration_share',
         'history_blind_exploration_share', 'observed_distinct_industries', 'model_distinct_industries',
         'history_blind_distinct_industries', 'observed_distinct_roles', 'model_distinct_roles',
         'share_steps_with_recorded_role']]
cv.to_csv(PACK / '4_model/replay_curves.csv', index=False)
pd.read_csv(OUTPUTS / '124_top3/results.csv').to_csv(PACK / '4_model/education_ablation.csv', index=False)

# ---------------- 6. robustness checks A-C (133 / 138 / 135) ----------------
RB = PACK / '6_robustness'
RB.mkdir()
# A: functional form of the exploration law
fa = []
for space, fn, fit_rng, ext_col, ext_rng, held_col, held_rng in (
        ('industry', 'forms_industry.csv', (2, 8), 'extrap_fit_2_5_params', (2, 5), 'heldout_nll_6_15', (6, 15)),
        ('role', 'forms_role.csv', (2, 5), 'extrap_fit_2_4_params', (2, 4), 'heldout_nll_5_6', (5, 6))):
    ff = pd.read_csv(OUTPUTS / '133_functional_form' / fn)
    held_col = next(c for c in ff.columns if c.startswith('heldout_nll_'))     # the role curve's last R can differ
    held_rng = tuple(int(x) for x in held_col.split('_')[-2:])
    for _, r in ff.iterrows():
        th, th2 = ast.literal_eval(r.params_fit), ast.literal_eval(r[ext_col])
        rec = {'space': space, 'form': r.form, 'n_params': int(r.n_params),
               'fit_S_min': fit_rng[0], 'fit_S_max': fit_rng[1]}
        rec.update({f'param_{k + 1}': (th[k] if k < len(th) else np.nan) for k in range(3)})
        rec.update({'neg_loglik': r.nll, 'AIC': r.AIC, 'BIC': r.BIC, 'dAIC': r.dAIC, 'dBIC': r.dBIC,
                    'extrap_fit_S_min': ext_rng[0], 'extrap_fit_S_max': ext_rng[1]})
        rec.update({f'extrap_param_{k + 1}': (th2[k] if k < len(th2) else np.nan) for k in range(3)})
        rec.update({'heldout_S_min': held_rng[0], 'heldout_S_max': held_rng[1],
                    'heldout_neg_loglik': r[held_col], 'heldout_wMAE': r.heldout_wMAE})
        fa.append(rec)
pd.DataFrame(fa).to_csv(RB / 'A_functional_forms.csv', index=False)
rs = pd.read_csv(OUTPUTS / '133_functional_form/range_sensitivity.csv')
rs[['fit_S_min', 'fit_S_max']] = rs.fit_range.str.split('-', expand=True).astype(int)
rs[['fit_S_min', 'fit_S_max', 'rho', 'gamma', 'n_switches']].to_csv(RB / 'A_fit_range_sensitivity.csv', index=False)
pd.read_csv(OUTPUTS / '133_functional_form/S_of_n.csv')[['population', 'n', 'persons', 'mean_S', 'predicted_S']] \
  .rename(columns={'n': 'switch_index', 'mean_S': 'observed_mean_S', 'predicted_S': 'law_predicted_S'}) \
  .to_csv(RB / 'A_S_of_n_fixed_population.csv', index=False)

# B: main estimates on the canonical sample and three further samples; replay seeds
b = pd.read_csv(OUTPUTS / '138_b_summary/b_main_numbers.csv')
bn = {'n_switches': 'n_switches',
      'OR_return': 'return_or', 'OR_return_lo': 'return_or_ci_lo', 'OR_return_hi': 'return_or_ci_hi',
      'OR_return_no_rejoin': 'return_or_excl_former_employer',
      'share_rejoin': 'share_of_switches_to_former_employer',
      'OR_yearly_min': 'return_or_yearly_min', 'OR_yearly_max': 'return_or_yearly_max',
      'OR_yearly_no_rejoin_min': 'return_or_yearly_min_excl_former_employer',
      'OR_yearly_no_rejoin_max': 'return_or_yearly_max_excl_former_employer',
      'OR_b_0_2': 'return_or_left_0_2y', 'OR_b_0_2_no_rejoin': 'return_or_left_0_2y_excl_former_employer',
      'OR_b_2_5': 'return_or_left_2_5y', 'OR_b_2_5_no_rejoin': 'return_or_left_2_5y_excl_former_employer',
      'OR_b_5_10': 'return_or_left_5_10y', 'OR_b_5_10_no_rejoin': 'return_or_left_5_10y_excl_former_employer',
      'OR_b_10p': 'return_or_left_10y_plus', 'OR_b_10p_no_rejoin': 'return_or_left_10y_plus_excl_former_employer',
      'OR_most_recent': 'return_or_most_recent', 'OR_earlier': 'return_or_older',
      'w': 'recency_weight_w', 'share_most_recent': 'share_of_returns_to_most_recent_industry',
      'eta_0-2': 'eta_stage_0_2', 'eta_0-2_se': 'eta_stage_0_2_se',
      'eta_3-5': 'eta_stage_3_5', 'eta_3-5_se': 'eta_stage_3_5_se',
      'eta_6+': 'eta_stage_6_plus', 'eta_6+_se': 'eta_stage_6_plus_se', 'eta_pooled': 'eta_pooled',
      'role_top1_prevalence': 'next_role_top1_prevalence',
      'role_top1_stage_eta': 'next_role_top1_plus_score_by_stage',
      'role_top1_memory': 'next_role_top1_plus_role_history',
      'w_r': 'role_recency_weight_w_r',
      'walkforward_top1_min': 'walkforward_top1_min', 'walkforward_top1_max': 'walkforward_top1_max',
      'walkforward_size_top1_max': 'walkforward_size_only_top1_max',
      'walkforward_recent_top1_max': 'walkforward_most_recent_industry_top1_max',
      'walkforward_beats_both_every_year': 'walkforward_beats_both_baselines_every_year',
      'ind_rho': 'industry_law_rho', 'ind_gamma': 'industry_law_gamma',
      'role_rho': 'role_law_rho', 'role_gamma': 'role_law_gamma'}
replay_cols = [c for c in b.columns if c.startswith('replay_')]
assert set(b.columns) == set(bn) | set(replay_cols) | {'sample'}, 'unmapped column in b_main_numbers'
cols = {'canonical': 'canonical', 'b1': 'b1', 'b2': 'b2', 'b3': 'b3',
        'canonical, unemployed dropped': 'canonical_unemployed_dropped'}
m = b[b['sample'].isin(cols)].set_index('sample').loc[list(cols), list(bn)].rename(columns=bn)
m['walkforward_beats_both_baselines_every_year'] = \
    m['walkforward_beats_both_baselines_every_year'].map(lambda v: np.nan if pd.isna(v) else float(str(v) == 'True'))
m = m.astype(float).T.rename(columns=cols)
m.index.name = 'quantity'
m.to_csv(RB / 'B_resample_main_numbers.csv')
# next-role top-k (k = 1..5) on the four samples (143 run with each sample tag)
bt = []
for smp, tag in (('canonical', ''), ('b1', '_b1'), ('b2', '_b2'), ('b3', '_b3')):
    t = pd.read_csv(OUTPUTS / f'143_next_role_topk{tag}/next_role_topk.csv')
    t = t[(t.stage == 'all') & t.variant.isin(TOPK_VARIANTS)].drop(columns='stage')
    t.insert(0, 'sample', smp)
    bt.append(t)
bt = pd.concat(bt)
bt['variant'] = pd.Categorical(bt.variant, TOPK_VARIANTS, ordered=True)
bt['sample'] = pd.Categorical(bt['sample'], ['canonical', 'b1', 'b2', 'b3'], ordered=True)
bt = bt.sort_values(['sample', 'variant', 'k']).reset_index(drop=True)
assert len(bt) == 4 * 3 * 5
for smp in ('canonical', 'b1', 'b2', 'b3'):          # k = 1 must equal the top-1 already in B_resample_main_numbers
    for var, q in zip(TOPK_VARIANTS, ('next_role_top1_prevalence', 'next_role_top1_plus_score_by_stage',
                                      'next_role_top1_plus_role_history')):
        got = bt[(bt['sample'] == smp) & (bt.variant == var) & (bt.k == 1)].accuracy.iloc[0]
        assert abs(got - m.loc[q, smp]) < 1e-6, (smp, var, got, m.loc[q, smp])
bt.to_csv(RB / 'B_resample_next_role_topk.csv', index=False)
y = pd.read_csv(OUTPUTS / '138_b_summary/b_yearly.csv')
y['series'] = y.variant.map({'all': 'return_or_all_switches', 'no_rejoin': 'return_or_excluding_former_employer',
                             'walkforward_top1': 'walkforward_top1'})
assert y.series.notna().all()
y.rename(columns={'yr': 'year', 'OR': 'value'})[['sample', 'series', 'year', 'value']] \
 .to_csv(RB / 'B_resample_yearly.csv', index=False)
rp = b[b['sample'].str.startswith('replay')]
pd.DataFrame({'seed': rp['sample'].str.extract('([0-9]+)')[0].astype(int).to_numpy(),
              'exploration_share_MAE_model': rp.replay_fresh_MAE.to_numpy(),
              'exploration_share_MAE_history_blind': rp.replay_fresh_MAE_blind.to_numpy(),
              'distinct_industries_MAE_model': rp.replay_S_MAE.to_numpy(),
              'distinct_industries_MAE_history_blind': rp.replay_S_MAE_blind.to_numpy(),
              'distinct_roles_MAE_model': rp.replay_Rm_MAE.to_numpy(),
              'max_switch_index': rp.replay_k_max.astype(int).to_numpy()}) \
  .to_csv(RB / 'B_replay_seeds.csv', index=False)

# C: the exploration law within groups (full population)
g = pd.read_csv(OUTPUTS / '135_heterogeneity/gamma_by_group.csv')
nz = pd.read_csv(ROOT / 'docs' / 'naics_sectors.csv', dtype=str)
sector = dict(zip(nz.naics2, nz.sector))
g.insert(2, 'group_label', [sector.get(x, x) if gv == 'origin_naics' else x for gv, x in zip(g.group_var, g.group)])
g.to_csv(RB / 'C_gamma_by_group.csv', index=False)
pd.read_csv(OUTPUTS / '135_heterogeneity/pnew_curves_by_group.csv').rename(columns={'grp': 'group'}) \
  .to_csv(RB / 'C_pnew_curves_by_group.csv', index=False)

# quick-look figures for A-C (layout reference only)
QL = PACK / 'figures' / 'robustness_quicklook'
QL.mkdir()
for d_, pat in (('137_robustness_figs', 'figR*'), ('138_b_summary', 'figR6_samples.*')):
    for src in sorted((OUTPUTS / d_).glob(pat)):
        shutil.copy(src, QL / src.name)

# ---------------- 7. one row per worker (152; the pack ships a random 2M of them) ----------------
PP = PACK / '7_person'
PP.mkdir()
a = pd.read_csv(OUTPUTS / '152_person_summary/pnew.csv')
b = pd.read_csv(OUTPUTS / '125_pnew_fullhist/pnew_fullpop.csv')
b = b[b.win == 'win2008_2024'].merge(a, on='S', suffixes=('', '_152'))      # 125 stops at S = 30
# same switches as 1_exploration (two builds of the cleaned records can differ by a few dozen switches)
assert len(b) >= 20 and ((b.n - b.n_152).abs() <= 1e-4 * b.n + 50).all() and ((b.n_new - b.n_new_152).abs() <= 1e-4 * b.n + 50).all()
t = pd.read_csv(OUTPUTS / '152_person_summary/person_summary.csv', keep_default_na=False)
assert len(t) == 2_000_000 and t.person_id.is_unique and (t.n_switches >= 2).all()
assert (t.n_explore + t.n_return == t.n_switches).all() and (t.S_final >= t.S_start + t.n_explore).all()
assert (t.n_return_most_recent <= t.n_return).all() and (t.n_return_former_employer <= t.n_return).all()
assert (t.years_top1 <= t.years_top2 + 0.011).all() and (t.years_top2 <= t.years_total + 0.011).all()
assert set(t.stem) == {'STEM', 'non-STEM', 'other', 'no major'} and set(t.top1_industry) <= frame
shutil.copy(OUTPUTS / '152_person_summary/person_summary.csv', PP / 'person_summary.csv')

# ---------------- scripts + figures ----------------
for fn in ('fig1_law.py', 'fig2_memory.py', 'fig3_roles.py', 'fig4_redesign.py',
           'figure_common.py', 'figure_ppt_reuse.py', '137_robustness_figs.py', '138_b_summary.py'):
    src = ROOT / 'scripts' / fn
    if src.exists():
        shutil.copy(src, PACK / 'scripts' / fn)
for fn in ('fig1.pdf', 'fig1_preview.png', 'fig2.pdf', 'fig2_preview.png',
           'fig3.pdf', 'fig3_preview.png', 'fig4.pdf', 'fig4_preview.png'):
    src = ROOT / 'figures' / fn
    if src.exists():
        shutil.copy(src, PACK / 'figures' / fn)

# hand-written README lives outside the pack (the pack folder is rebuilt from scratch)
shutil.copy(ROOT / 'share' / 'README_career_results_pack.md', PACK / 'README.md')

for pth in sorted(PACK.rglob('*')):
    if pth.is_file():
        print(f'{pth.relative_to(PACK)}  ({pth.stat().st_size/1024:.0f} KB)')
