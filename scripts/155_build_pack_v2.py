# -*- coding: utf-8 -*-
"""155: results pack on the cleaned records (share/career_results_pack_v2/).
Runs 130_build_results_pack.py statement by statement with OUTPUTS = outputs_clean/ (the
parallel output tree of the rerun on cleaned records) and PACK = share/career_results_pack_v2,
so every table gets the same file name, columns and checks as in the first pack. A statement
whose input has not been redone yet fails and is skipped; the script lists what was written
and what is still missing. The figure scripts and figures of the first pack are not copied.
usage: JOB_OUTPUTS_DIR=outputs_clean python scripts/155_build_pack_v2.py"""
import ast
import os
import shutil
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import ROOT, OUTPUTS

assert OUTPUTS.name != 'outputs', 'run with JOB_OUTPUTS_DIR=outputs_clean'
V2 = ROOT / 'share' / 'career_results_pack_v2'
src = (Path(__file__).parent / '130_build_results_pack.py').read_text(encoding='utf-8')
tree = ast.parse(src)
ns = {'__name__': '__pack_v2__', '__file__': str(Path(__file__).parent / '130_build_results_pack.py')}
failed = []
for node in tree.body:
    code = ast.get_source_segment(src, node)
    if code.startswith(("shutil.copy(ROOT / 'share' / 'README_career_results_pack.md'", "for fn in ('fig1_law.py'",
                        "for fn in ('fig1.pdf'", 'QL = ', 'QL.mkdir()', 'for d_, pat in',
                        'for pth in sorted(PACK.rglob')):
        continue                                             # README, old figures and figure scripts: not for v2
    if 'rmtree' in code:
        assert ns.get('PACK') == V2, 'refusing to remove anything but the v2 folder'
    try:
        exec(compile(ast.Module([node], []), '130_build_results_pack.py', 'exec'), ns)
    except Exception as e:                                   # input not redone yet (or a check that fails)
        failed.append((node.lineno, type(e).__name__, str(e)[:110], code.split('\n')[0][:90]))
        continue
    if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', '') == 'PACK':
        ns['PACK'] = V2

# ---------------- 8. memory kernel (145-151, 159, 162, 167; cleaned records; tables under outputs/) ----------------
import numpy as np
import pandas as pd
K = V2 / '8_kernel'
K.mkdir(exist_ok=True)
O = OUTPUTS if (OUTPUTS / '147_kernel_empirical').exists() else ROOT / 'outputs'
iv = pd.read_csv(O / '159_kernel_bootstrap/intervals.csv').set_index('quantity')
kb = pd.read_csv(O / '147_kernel_empirical/kernel_bins.csv')
kb = kb[(kb.clock == 'dates') & kb.feat.str.match('b[0-9]+$')].copy()
q = 'bins/' + kb.run + '/' + kb.feat
kb['ci_lo'], kb['ci_hi'] = q.map(iv.ci_lo).to_numpy(), q.map(iv.ci_hi).to_numpy()      # bootstrap over workers, 200 draws
assert kb.ci_lo.notna().all() and np.allclose(kb.OR, q.map(iv.estimate), rtol=2e-3)
kb['run'] = kb.run.map({'all': 'all_returns', 'no_former_employer': 'excluding_former_employer', 'tau_ge_1': 'first_year_dropped'})
kb[['run', 'bin', 'tau_mean', 'n_chosen', 'n_options', 'OR', 'ci_lo', 'ci_hi', 'menus']].rename(
    columns={'bin': 'years_away', 'tau_mean': 'mean_years_away', 'OR': 'odds_ratio', 'menus': 'n_choice_sets'})   .to_csv(K / 'kernel_by_years_away.csv', index=False)
f = pd.read_csv(O / '149_kernel_fit/forms.csv')
f['gain_test_per_1000_switches_vs_indicator'] = 1000 * f.gain_test_vs_indicator
f.drop(columns=['gain_fit_vs_indicator', 'gain_test_vs_indicator']).rename(columns={
    'history_params': 'n_history_parameters', 'll_fit': 'loglik_per_switch_fit_through_2019',
    'll_test': 'loglik_per_switch_test_2020_2024', 'b_dist': 'coef_log_skill_distance', 'b_size': 'coef_log_size',
    'b': 'coef_held', 'b_recent': 'coef_most_recently_left', 'b_older': 'coef_left_earlier', 'a': 'log_prefactor',
    'b_lnT': 'exponent_years_spent', 'c_lntau': 'exponent_years_away', 'd_ratio': 'exponent_ratio',
    'lr_chi2_vs_loglinear': 'lr_chi2_one_vs_two_exponents', 'c': 'floor_c', 'lam': 'lambda_exponential',
    'share_of_grid_gain_test': 'share_of_free_grid_gain_test'}).to_csv(K / 'kernel_forms.csv', index=False)
iv[iv.index.str.contains('ratio/|loglinear/|slope')].reset_index()[['quantity', 'scale', 'estimate', 'ci_lo', 'ci_hi', 'draws']]   .to_csv(K / 'kernel_parameters_bootstrap.csv', index=False)
shutil.copy(O / '149_kernel_fit/offsets.csv', K / 'kernel_constant_sensitivity.csv')
shutil.copy(O / '149_kernel_fit/calib.csv', K / 'kernel_calibration_2020_2024.csv')
shutil.copy(O / '150_kernel_one_exponent/cells.csv', K / 'kernel_by_stay_length.csv')
sh = pd.read_csv(O / '148_nulls/shuffle.csv')
sh[[c for c in sh.columns if not c.startswith('sql_')]].T.reset_index().set_axis(['quantity', 'value'], axis=1)   .to_csv(K / 'null_shuffled_order.csv', index=False)
shutil.copy(O / '148_nulls/abnext.csv', K / 'null_back_to_A_by_years_in_B.csv')
shutil.copy(O / '162_kernel_by_group/by_group.csv', K / 'kernel_by_group.csv')
bi = pd.read_csv(O / '167_kernel_by_industry/by_industry.csv')
bi['reported'] = (bi.chosen_returns >= 300).astype(int)
bi.rename(columns={'k_A': 'prefactor', 'logk_se_A': 'log_prefactor_se', 'k_B': 'prefactor_own_exponent',
                   'd_B': 'exponent_own', 'd_se_B': 'exponent_own_se',
                   'k_A0': 'prefactor_zeta_fixed', 'logk_se_A0': 'log_prefactor_se_zeta_fixed'}).sort_values('prefactor', ascending=False)   [
    ['industry', 'held_options', 'chosen_returns', 'prefactor', 'log_prefactor_se', 'prefactor_own_exponent', 'exponent_own', 'exponent_own_se',
     'return_rate_when_held', 'reported', 'prefactor_zeta_fixed', 'log_prefactor_se_zeta_fixed']].to_csv(K / 'kernel_by_industry.csv', index=False)   # the two columns of model A0 go last
shutil.copy(O / '151_kernel_exploration/by_S.csv', K / 'exploration_implied_by_kernel_by_S.csv')
shutil.copy(O / '151_kernel_exploration/law.csv', K / 'exploration_implied_by_kernel_law.csv')
shutil.copy(O / '151_kernel_exploration/by_gap_S3.csv', K / 'exploration_by_years_since_last_exit_S3.csv')
shutil.copy(OUTPUTS / '165_before_after/before_after.csv', V2 / '_before_after.csv')

# ---------------- return odds ratio by how the earlier spell ended (173); model parameters (171) ----------------
import json
xr = pd.read_csv(OUTPUTS / '173_recorded_exit/results.csv')
xs = pd.read_csv(OUTPUTS / '173_recorded_exit/shares.csv').set_index('kind')
EK = {'ek_rec': ('rec', 'ended at its recorded end date'), 'ek_trunc': ('trunc', 'cut at the start of the next spell'),
      'ek_open': ('open', 'no recorded end; closed at the next record'), 'ret_g': (None, 'any (one indicator)')}
rows = []
for r in xr[xr.model.str.endswith(('by_spell_end', 'one_indicator')) & xr.feat.isin(EK)].itertuples():
    k, lab = EK[r.feat]
    rows.append({'sample': {'all': 'all_switches', 'excl_boom': 'excluding_former_employer'}[r.model.split('/')[0]], 'last_spell_ended': lab,
                 'share_of_held_before_options': xs.share_of_candidates['ek=' + k] if k else 1.0,
                 'share_of_returns': xs.share_of_chosen_returns['ek=' + k] if k else 1.0,
                 'odds_ratio': r.OR, 'ci_lo': r.ci_lo, 'ci_hi': r.ci_hi, 'n_choice_sets': r.menus})
pd.DataFrame(rows).to_csv(V2 / '6_robustness' / 'D_return_by_spell_end.csv', index=False)
ex = pd.read_csv(OUTPUTS / '171_exit_law/params.csv').set_index('param')
mp = json.load(open(OUTPUTS / '171_exit_law/model_parameters_clean.json'))
MP = [('leaving the industry', 'h0', ex.value['h0'], ex.se['h0']), ('leaving the industry', 'lambda', ex.value['lambda'], ex.se['lambda']),
      ('leaving the industry', 'c', ex.value['c'], ex.se['c']), ('exploring or returning', 'rho', mp['rho'], np.nan),
      ('exploring or returning', 'gamma', mp['gamma'], np.nan), ('choice of a new industry', 'alpha (size)', mp['edu'][0], np.nan),
      ('choice of a new industry', 'beta (skill distance)', mp['edu'][1], np.nan),
      ('choice of a new industry', 'delta (education affinity)', mp['edu'][2], np.nan),
      ('history-blind comparison model (size and skill distance only)', 'alpha (size)', mp['base'][0], np.nan),
      ('history-blind comparison model (size and skill distance only)', 'beta (skill distance)', mp['base'][1], np.nan),
      ('choice among industries held before', 'w', mp['w'], np.nan), ('keeping the role at an industry switch', 'q', mp['keep'], np.nan),
      ('exploring or returning, roles', 'rho_r', mp['rho_r'], np.nan), ('exploring or returning, roles', 'gamma_r', mp['gam_r'], np.nan),
      ('choice of a new role', 'eta, at most two earlier jobs', mp['eta'][0], np.nan), ('choice of a new role', 'eta, three to five', mp['eta'][1], np.nan),
      ('choice of a new role', 'eta, six or more', mp['eta'][2], np.nan), ('choice among roles held before', 'w_r', mp['w_r'], np.nan)]
pd.DataFrame(MP, columns=['rule', 'parameter', 'value', 'se']).to_csv(V2 / '4_model' / 'model_parameters.csv', index=False)
shutil.copy(OUTPUTS / '171_exit_law/cells.csv', V2 / '4_model' / 'exit_law_fit.csv')
for fn_, to_ in (('kernel_law.png', 'sketch_kernel_law.png'), ('kernel_law.pdf', 'sketch_kernel_law.pdf'), ('collapse.csv', 'kernel_law_collapse.csv')):
    shutil.copy(O / '174_kernel_law_figure' / fn_, K / to_)

# ---------------- whole-cohort counts quoted in the text (175); the code of the kernel sketch (174) ----------------
shutil.copy(OUTPUTS / '175_text_counts/persons.csv', V2 / '1_exploration' / 'cohort_counts_workers.csv')
shutil.copy(OUTPUTS / '175_text_counts/returns.csv', V2 / '1_exploration' / 'cohort_counts_returns.csv')
shutil.copy(Path(__file__).parent / '174_kernel_law_figure.py', K / 'sketch_kernel_law.py')

# ---------------- the kernel on a grid of years away x years spent (177); role scores against growth and by period (178) ----------------
shutil.copy(O / '177_kernel_grid/grid.csv', K / 'kernel_grid_tau_T.csv')
shutil.copy(O / '177_kernel_grid/summary.csv', K / 'kernel_grid_summary.csv')
shutil.copy(O / '177_kernel_grid/kernel_grid.png', K / 'sketch_kernel_grid.png')
shutil.copy(Path(__file__).parent / '177_kernel_grid.py', K / 'sketch_kernel_grid.py')
for fn_, to_ in (('growth_by_window.csv', 'role_score_growth_by_window.csv'), ('stability_by_period.csv', 'role_score_stability_by_period.csv'),
                 ('scores_by_period.csv', 'role_scores_by_period.csv'), ('growth_by_split.csv', 'role_score_growth_by_split.csv')):
    shutil.copy(OUTPUTS / '178_role_growth_check' / fn_, V2 / '3_hierarchy' / to_)
# the grid of 179: 11 x 11 cells in months, edges with 1 + years growing by sqrt(2)
for fn_ in ('kernel_grid_sqrt2.csv', 'kernel_grid_sqrt2_excl_former_employer.csv', 'kernel_grid_sqrt2_loglik.csv'):
    shutil.copy(O / '179_kernel_grid_sqrt2' / fn_, K / fn_)
shutil.copy(O / '179_kernel_grid_sqrt2/kernel_grid_sqrt2.png', K / 'sketch_kernel_grid_sqrt2.png')

# ---------------- choice sets without the industries that cannot be entered (183, 184) ----------------
if (OUTPUTS / '184_before_after' / 'headline.csv').exists():
    shutil.copy(OUTPUTS / '184_before_after' / 'headline.csv', V2 / '_before_after_20261211.csv')
    shutil.copy(OUTPUTS / '184_before_after' / 'blocked_counts.csv', V2 / '6_robustness' / 'E_industries_that_cannot_be_entered.csv')

for d in ('scripts', 'figures'):
    if (V2 / d).exists():
        shutil.rmtree(V2 / d)
for d in sorted(p for p in V2.iterdir() if p.is_dir()):
    if not any(d.iterdir()):
        d.rmdir()
readme = ROOT / 'share' / 'README_career_results_pack_v2.md'
if readme.exists():
    shutil.copy(readme, V2 / 'README.md')
changes = ROOT / 'share' / 'CHANGES_FOR_FIGURES_v2.md'      # what changed for the figure scripts
if changes.exists():
    shutil.copy(changes, V2 / 'CHANGES_FOR_FIGURES.md')

old = ROOT / 'share' / 'career_results_pack'
have = {p.relative_to(V2).as_posix() for p in V2.rglob('*') if p.is_file()}
want = {p.relative_to(old).as_posix() for p in old.rglob('*') if p.is_file()
        and not p.relative_to(old).as_posix().startswith(('scripts/', 'figures/'))}
print(f'written {len(have)} files; in the first pack {len(want)}')
print('\nNOT YET in v2:')
for f in sorted(want - have):
    print('  ', f)
print('\nstatements of 130 that did not run:')
for ln, et, msg, first in failed:
    print(f'  line {ln}: {et}: {msg} | {first}')
(V2 / '_build_status.txt').write_text(
    'written:\n' + '\n'.join(sorted(have)) + '\n\nnot yet redone on the cleaned records:\n'
    + '\n'.join(sorted(want - have)) + '\n', encoding='utf-8')
