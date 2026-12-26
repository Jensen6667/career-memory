# -*- coding: utf-8 -*-
"""100: 3-layer career simulator: fit on <=2019, freeze, evaluate 2020-2024. Runs locally
on the parquets returned by 99_person_year.sql (HPC) + the 98 tensors + gravity distances.

Layers (all inputs strictly t-1):
  L1 hazard      : P(leave current industry run in t | at risk at Dec-31 t-1),
                   frozen per (tenure_band x is_home) cell = train average (2006-2019 mean
                   of yearly rates).
  L3 destination : (aggregate mix) conditional logit fitted on flow years <=2019 from the
                   98 f/m/n tensors:
                   u = a*lnN_j(t-1) + gs*ln d_sym + ga*ln d_asym + beta*ln(1+M_ij(t-1)).
                   (person-level) EPR form on top of the same kernel: explore with
                   P_new = min(1, rho*S^-gamma) over never-held candidates weighted exp(u),
                   else preferential return over previously-held, most-recent weight w_r.
                   rho/gamma/w_r fitted on eval_sample switch years 2018-2019 only.

Expectations checked at the end (P1-P4): (1) hazard declines with tenure, lower for is_home;
(2) person AUC > 0.60; (3) aggregate O_i MAPE <= last-rate baseline; (4) the L3 chain loses
to persistence F(t-1).
"""
import sys; sys.stdout.reconfigure(encoding='utf-8')
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.paths import OUTPUTS, ROOT

BANDS = ['0-1', '1-2', '2-3', '3-5', '5-10', '10+']
TRAIN_YEARS = list(range(2006, 2020))   # switch years
TEST_YEARS  = list(range(2020, 2025))
EPR_FIT_YEARS = [2018, 2019]            # train tail present in eval_sample

ap = argparse.ArgumentParser()
ap.add_argument('--l99',     default=str(OUTPUTS / '99_person_year'))
ap.add_argument('--tensors', default=str(OUTPUTS / '98_yearly_tensors'))
ap.add_argument('--gravity', default=str(ROOT / 'slides' / 'data' / 'gravity_full.csv'))
ap.add_argument('--out',     default=str(OUTPUTS / '100_simulate_eval'))
args = ap.parse_args()
L99, OUT = Path(args.l99), Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)

cells = pd.read_parquet(L99 / 'hazard_cells.parquet')
hbi   = pd.read_parquet(L99 / 'hazard_cells_by_ind.parquet')
far   = pd.read_parquet(L99 / 'flows_at_risk.parquet')
ev    = pd.read_parquet(L99 / 'eval_sample.parquet')
n = pd.read_parquet(Path(args.tensors) / 'n_by_year.parquet')
f = pd.read_parquet(Path(args.tensors) / 'f_by_year.parquet')
m = pd.read_parquet(Path(args.tensors) / 'm_by_year.parquet')
g = pd.read_csv(args.gravity)[['i', 'j', 'd_sym', 'd_asym']]
for df in (n, f, m, g, hbi, far, ev):
    for c in ('i', 'j', 'cur_industry', 'dest_industry'):
        if c in df.columns:
            df[c] = df[c].astype('object').where(df[c].isna(), df[c].astype(str))

# ================= (i) L1 hazard: fit on train, freeze =================
cells['rate'] = cells['n_left'] / cells['n_at_risk']
tr = cells[cells['year'].isin(TRAIN_YEARS)]
haz = tr.groupby(['tenure_band', 'is_home'], as_index=False).agg(
    rate_mean=('rate', 'mean'),
    n_left=('n_left', 'sum'), n_at_risk=('n_at_risk', 'sum'))
haz['rate_pooled'] = haz['n_left'] / haz['n_at_risk']
haz['tenure_band'] = pd.Categorical(haz['tenure_band'], BANDS, ordered=True)
haz = haz.sort_values(['is_home', 'tenure_band']).reset_index(drop=True)
haz.to_csv(OUT / 'hazard_train_cells.csv', index=False)
print('frozen hazard (train-mean per cell):')
print(haz.pivot(index='tenure_band', columns='is_home', values='rate_mean').round(4).to_string())
RATE = {(b, h): r for b, h, r in zip(haz['tenure_band'].astype(str), haz['is_home'], haz['rate_mean'])}

# check 1: monotone decline with tenure + home < away per band
mono, home_lower = True, True
for h in (False, True):
    seq = [RATE[(b, h)] for b in BANDS]
    mono &= all(seq[k] >= seq[k + 1] for k in range(len(seq) - 1))
for b in BANDS:
    home_lower &= RATE[(b, True)] < RATE[(b, False)]
print(f'P1 hazard declines with tenure: {mono}; is_home lower in every band: {home_lower}')

# ================= (ii) destination clogit (train only) =====
n_l = n.rename(columns={'i': 'j', 'N': 'N_j'})
rows = []
for t in TRAIN_YEARS + TEST_YEARS:
    p = g.copy(); p['year'] = t
    p = p.merge(n_l[n_l['year'] == t - 1][['j', 'N_j']], on='j', how='left')
    p = p.merge(m[m['year'] == t - 1][['i', 'j', 'M']], on=['i', 'j'], how='left')
    p = p.merge(f[f['year'] == t][['i', 'j', 'F']], on=['i', 'j'], how='left')
    p = p.merge(far[far['year'] == t][['i', 'j', 'F_ar']], on=['i', 'j'], how='left')
    p = p.merge(far[far['year'] == t - 1][['i', 'j', 'F_ar']].rename(columns={'F_ar': 'F_ar_lag'}),
                on=['i', 'j'], how='left')
    rows.append(p)
panel = pd.concat(rows, ignore_index=True)
panel[['M', 'F', 'F_ar', 'F_ar_lag']] = panel[['M', 'F', 'F_ar', 'F_ar_lag']].fillna(0)
assert panel['N_j'].notna().all() and (panel['N_j'] > 0).all()
panel['lnN']  = np.log(panel['N_j'])
panel['lnds'] = np.log(panel['d_sym'])
panel['lnda'] = np.log(panel['d_asym'])
panel['lnM1'] = np.log1p(panel['M'])
panel = panel.sort_values(['year', 'i', 'j']).reset_index(drop=True)
panel['grp'] = panel.groupby(['year', 'i'], sort=False).ngroup()
FEATS = ['lnN', 'lnds', 'lnda', 'lnM1']

def fit_clogit(df, feats):
    X = df[feats].to_numpy(float); Fw = df['F'].to_numpy(float); grp = df['grp'].to_numpy()
    ug, gi = np.unique(grp, return_inverse=True); nG = len(ug)
    Og = np.bincount(gi, weights=Fw, minlength=nG)
    def nll(th):
        u = X @ th
        lse = np.full(nG, -np.inf)
        np.logaddexp.at(lse, gi, u)
        ll = Fw @ u - Og @ lse
        P = np.exp(u - lse[gi])
        grad = X.T @ Fw - X.T @ (Og[gi] * P)
        return -ll, -grad
    res = minimize(nll, np.zeros(len(feats)), jac=True, method='L-BFGS-B',
                   options={'maxiter': 500, 'ftol': 1e-12, 'gtol': 1e-9})
    assert res.success, res.message
    return res.x

def group_softmax(u, grp):
    ug, gi = np.unique(grp, return_inverse=True)
    lse = np.full(len(ug), -np.inf); np.logaddexp.at(lse, gi, u)
    return np.exp(u - lse[gi])

th = fit_clogit(panel[panel['year'].isin(TRAIN_YEARS)], FEATS)
a_, gs_, ga_, beta_ = th
print(f'\nrefit clogit c on <=2019: a={a_:.4f} gs={gs_:.4f} ga={ga_:.4f} beta={beta_:.4f}')
panel['u']   = panel[FEATS].to_numpy(float) @ th
panel['P_c'] = group_softmax(panel['u'].to_numpy(), panel['grp'].to_numpy())

# ================= L1-person: AUC + calibration on eval_sample =================
def auc_score(y, p):
    r = rankdata(p); n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1)

ev['pred'] = [RATE[(b, h)] for b, h in zip(ev['tenure_band'], ev['is_home'])]
evt = ev[ev['year'].isin(TEST_YEARS)]
l1p = []
for t in TEST_YEARS + ['pooled']:
    sub = evt if t == 'pooled' else evt[evt['year'] == t]
    l1p.append({'year': t, 'n': len(sub),
                'auc': auc_score(sub['switched'].to_numpy(), sub['pred'].to_numpy()),
                'pred_rate': float(sub['pred'].mean()),
                'actual_rate': float(sub['switched'].mean())})
l1p = pd.DataFrame(l1p); l1p.to_csv(OUT / 'l1_person.csv', index=False)
print('\nL1-person (frozen cells on 1% eval_sample):'); print(l1p.round(4).to_string())
cal = evt.groupby(['tenure_band', 'is_home'], as_index=False).agg(
    n=('switched', 'size'), pred=('pred', 'mean'), actual=('switched', 'mean'))
cal.to_csv(OUT / 'l1_calibration_cells.csv', index=False)
auc_pooled = float(l1p.loc[l1p['year'] == 'pooled', 'auc'].iloc[0])
print(f'P2 person-level AUC pooled = {auc_pooled:.4f} (>0.60: {auc_pooled > 0.60})')

# ================= L1-aggregate: O_i from summed person hazards vs last-rate ============
hbi['rate_cell'] = [RATE.get((b, h), np.nan) for b, h in zip(hbi['tenure_band'], hbi['is_home'])]
hbi['O_hat_part'] = hbi['n_at_risk'] * hbi['rate_cell']
agg = hbi.groupby(['year', 'i'], as_index=False).agg(
    at_risk=('n_at_risk', 'sum'), O=('n_left', 'sum'), O_hat_haz=('O_hat_part', 'sum'))
agg = agg.sort_values(['i', 'year'])
agg['r_last'] = (agg.groupby('i')['O'].shift(1) / agg.groupby('i')['at_risk'].shift(1))
agg['O_hat_last'] = agg['r_last'] * agg['at_risk']
At = agg[agg['year'].isin(TEST_YEARS)].copy()
n_all = len(At)
At = At[(At['O'] > 0) & At['O_hat_last'].notna()]
print(f'\nL1-aggregate: {len(At)}/{n_all} test (year,i) rows kept (dropped O=0 or missing lag)')
l1a = []
for t in TEST_YEARS + ['pooled']:
    sub = At if t == 'pooled' else At[At['year'] == t]
    w = sub['at_risk'].to_numpy(float)
    for mod, col in [('hazard_sum', 'O_hat_haz'), ('last_rate', 'O_hat_last')]:
        ape = (sub[col] - sub['O']).abs() / sub['O']
        l1a.append({'model': mod, 'year': t, 'n_weighted_mape': float((w * ape).sum() / w.sum())})
l1a = pd.DataFrame(l1a); l1a.to_csv(OUT / 'l1_aggregate.csv', index=False)
piv = l1a.pivot(index='year', columns='model', values='n_weighted_mape')
print(piv.round(4).to_string())
p3 = piv.loc['pooled', 'hazard_sum'] <= piv.loc['pooled', 'last_rate']
print(f'P3 hazard-sum MAPE <= last-rate (pooled): {p3}')

# ================= L3: chain flow matrix (hazard x destination mix) vs persistence =======
# O_hat_haz is total predicted outflow (incl. non-gravity destinations) while P_c normalizes
# over gravity pairs only; joint log-loss normalizes so only the mix matters, corr(log1p) is
# scale-shift-insensitive up to the +1.
def corr_pos(sub, col, act):
    pos = sub[sub[act] > 0]
    if len(pos) < 3: return np.nan
    return float(np.corrcoef(np.log1p(pos[col]), np.log1p(pos[act]))[0, 1])

def joint_ll(sub, col, act, smooth=0.0):
    v = sub[col].to_numpy(float) + smooth
    P = v / v.sum()
    Fv = sub[act].to_numpy(float)
    ok = P > 0
    assert (Fv[~ok] == 0).all(), 'zero predicted mass on a positive-actual cell'
    return float(-(Fv[ok] @ np.log(P[ok])) / Fv.sum())

s_grid = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
ptr = panel[panel['year'].isin(TRAIN_YEARS[1:])]           # 2007+ so lag exists
s_ll = {s: float(np.average([joint_ll(ptr[ptr.year == y], 'F_ar_lag', 'F_ar', s)
                             for y in TRAIN_YEARS[1:]],
                            weights=[max(ptr[ptr.year == y]['F_ar'].sum(), 1e-9)
                                     for y in TRAIN_YEARS[1:]])) for s in s_grid}
s_best = min(s_ll, key=s_ll.get)
print(f'\npersistence smoothing on train F_ar: s* = {s_best}')

ohat = agg[agg['year'].isin(TEST_YEARS)].set_index(['year', 'i'])['O_hat_haz']
pt = panel[panel['year'].isin(TEST_YEARS)].copy()
pt['O_hat'] = [ohat.get((y, i), 0.0) for y, i in zip(pt['year'], pt['i'])]
pt['F_hat_chain'] = pt['O_hat'] * pt['P_c']
nz_bad = int(((pt['F_hat_chain'] == 0) & (pt['F_ar'] > 0)).sum())
if nz_bad:
    print(f'WARNING: {nz_bad} positive-actual cells with zero chain mass -> +1e-6 smoothing')
    pt['F_hat_chain'] += 1e-6
l3 = []
for t in TEST_YEARS + ['pooled']:
    sub = pt if t == 'pooled' else pt[pt['year'] == t]
    if t == 'pooled':
        wts = [pt[pt.year == y]['F_ar'].sum() for y in TEST_YEARS]
        ll_ch = float(np.average([joint_ll(pt[pt.year == y], 'F_hat_chain', 'F_ar') for y in TEST_YEARS], weights=wts))
        ll_pe = float(np.average([joint_ll(pt[pt.year == y], 'F_ar_lag', 'F_ar', s_best) for y in TEST_YEARS], weights=wts))
        wts_f = [pt[pt.year == y]['F'].sum() for y in TEST_YEARS]
        ll_ch_f = float(np.average([joint_ll(pt[pt.year == y], 'F_hat_chain', 'F') for y in TEST_YEARS], weights=wts_f))
        ll_pe_f = float(np.average([joint_ll(pt[pt.year == y], 'F_ar_lag', 'F', s_best) for y in TEST_YEARS], weights=wts_f))
    else:
        ll_ch = joint_ll(sub, 'F_hat_chain', 'F_ar'); ll_pe = joint_ll(sub, 'F_ar_lag', 'F_ar', s_best)
        ll_ch_f = joint_ll(sub, 'F_hat_chain', 'F');  ll_pe_f = joint_ll(sub, 'F_ar_lag', 'F', s_best)
    l3.append({'year': t,
               'corr_chain': corr_pos(sub, 'F_hat_chain', 'F_ar'),
               'corr_persistence': corr_pos(sub, 'F_ar_lag', 'F_ar'),
               'll_chain': ll_ch, 'll_persistence': ll_pe,
               'corr_chain_vs98F': corr_pos(sub, 'F_hat_chain', 'F'),
               'll_chain_vs98F': ll_ch_f, 'll_persistence_vs98F': ll_pe_f})
l3 = pd.DataFrame(l3); l3.to_csv(OUT / 'l3_results.csv', index=False)
print('\nL3 (primary actual = flows_at_risk; secondary = 98 f-tensor):')
print(l3.round(4).to_string())
p4_loses = l3.loc[l3['year'] == 'pooled', 'll_chain'].iloc[0] > l3.loc[l3['year'] == 'pooled', 'll_persistence'].iloc[0]
print(f'P4 chain loses to persistence (pooled log-loss), as expected: {p4_loses}')

# ================= destination: person-level EPR top-1 / top-3 =================
have_hist = 'prior_inds' in ev.columns
if not have_hist:
    print('\nperson history unavailable in eval_sample -> aggregate M-tensor mix only')

def fit_epr_params(sw):
    # rho, gamma from P_new-by-S (S=2..8, count-weighted WLS in log-log)
    held_new = []
    for cur, pri, dest in zip(sw['cur_industry'], sw['prior_inds'], sw['dest_industry']):
        pri = [] if pri is None or (isinstance(pri, float) and np.isnan(pri)) else list(pri)
        held_new.append(dest != cur and dest not in pri)
    d = pd.DataFrame({'S': sw['S_distinct_held'].to_numpy(), 'new': held_new})
    tab = d[d['S'].between(2, 8)].groupby('S').agg(n=('new', 'size'), p=('new', 'mean'))
    for nmin in (200, 50, 5):
        t2 = tab[(tab['n'] >= nmin) & (tab['p'] > 0)]
        if len(t2) >= 3: break
    W = t2['n'].to_numpy(float); x = np.log(t2.index.to_numpy(float)); yv = np.log(t2['p'].to_numpy())
    X = np.column_stack([np.ones_like(x), x])
    b = np.linalg.lstsq(X * W[:, None] ** .5, yv * W ** .5, rcond=None)[0]
    rho, gamma = float(np.exp(b[0])), float(-b[1])
    # w_r MLE on returns with >=2 candidates
    hits, ks = [], []
    for pri, dest in zip(sw['prior_inds'], sw['dest_industry']):
        pri = [] if pri is None or (isinstance(pri, float) and np.isnan(pri)) else list(pri)
        if dest in pri and len(pri) >= 2:
            hits.append(dest == pri[0]); ks.append(len(pri))
    hits = np.array(hits, float); ks = np.array(ks, float)
    if len(hits) >= 50:
        nll = lambda lw: -(hits * lw - np.log(np.exp(lw) + ks - 1)).sum()
        w_r = float(np.exp(minimize_scalar(nll, bounds=(np.log(.05), np.log(50)), method='bounded').x))
    else:
        w_r = 1.96; print(f'w_r: only {len(hits)} usable returns -> fallback to T2 value 1.96')
    return rho, gamma, w_r, tab

sw_fit = ev[(ev['year'].isin(EPR_FIT_YEARS)) & (ev['switched'] == 1) & ev['dest_industry'].notna()]
if have_hist:
    rho, gamma, w_r, pnew_tab = fit_epr_params(sw_fit)
    print(f'\nEPR params on {EPR_FIT_YEARS} eval_sample switchers (n={len(sw_fit)}): '
          f'rho={rho:.3f} gamma={gamma:.3f} w_r={w_r:.2f}')
    print('P_new by S:', {int(s): round(v, 3) for s, v in pnew_tab['p'].items()})

grav_pairs = panel[['year', 'i', 'j', 'u', 'P_c']]
dest_rows, excl = [], {'cur_not_gravity': 0, 'dest_not_candidate': 0}
for t in TEST_YEARS:
    sw = evt[(evt['year'] == t) & (evt['switched'] == 1) & evt['dest_industry'].notna()].copy()
    cand = grav_pairs[grav_pairs['year'] == t]
    origins = set(cand['i'])
    m1 = sw['cur_industry'].isin(origins)
    excl['cur_not_gravity'] += int((~m1).sum()); sw = sw[m1]
    pairset = set(zip(cand['i'], cand['j']))
    m2 = [(i, j) in pairset for i, j in zip(sw['cur_industry'], sw['dest_industry'])]
    excl['dest_not_candidate'] += int(len(sw) - sum(m2)); sw = sw[m2]
    if not len(sw): continue
    sw = sw.reset_index(drop=True); sw['rid'] = sw.index
    lg = sw[['rid', 'cur_industry', 'S_distinct_held', 'dest_industry', 'prior_inds']] \
        .merge(cand, left_on='cur_industry', right_on='i')
    if have_hist:
        pl = sw[['rid', 'prior_inds']].copy()
        pl['prior_inds'] = pl['prior_inds'].apply(
            lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else list(v))
        pl = pl.dropna().explode('prior_inds').rename(columns={'prior_inds': 'pind'})
        pl['rk'] = pl.groupby('rid').cumcount()
        lg = lg.merge(pl, left_on=['rid', 'j'], right_on=['rid', 'pind'], how='left')
        lg['is_ret'] = lg['pind'].notna(); lg['is_mr'] = lg['rk'] == 0
        lg['expu'] = np.exp(lg['u'] - lg.groupby('rid')['u'].transform('max'))
        lg['wret'] = np.where(lg['is_mr'], w_r, 1.0) * lg['is_ret']
        nret = lg.groupby('rid')['is_ret'].transform('sum')
        eden = lg['expu'].where(~lg['is_ret'], 0).groupby(lg['rid']).transform('sum')
        rden = lg.groupby('rid')['wret'].transform('sum')
        S = lg['S_distinct_held'].to_numpy(float)
        pnew = np.clip(rho * S ** (-gamma), 0, 1)
        pnew = np.where(nret == 0, 1.0, np.where(eden == 0, 0.0, pnew))
        lg['P_epr'] = np.where(lg['is_ret'],
                               (1 - pnew) * lg['wret'] / rden.replace(0, np.nan),
                               pnew * lg['expu'] / eden.replace(0, np.nan))
        lg['P_epr'] = lg['P_epr'].fillna(0.0)
    for pcol, name in ([('P_epr', 'epr')] if have_hist else []) + [('P_c', 'aggmix')]:
        lg['rnk'] = lg.groupby('rid')[pcol].rank(ascending=False, method='first')
        hit = lg[lg['j'] == lg['dest_industry']]
        h1 = hit.set_index('rid')['rnk'].le(1); h3 = hit.set_index('rid')['rnk'].le(3)
        dest_rows.append({'year': t, 'model': name, 'n': len(sw),
                          'top1': float(h1.mean()), 'top3': float(h3.mean())})
dk = pd.DataFrame(dest_rows)
pool = (dk.assign(w1=dk['top1'] * dk['n'], w3=dk['top3'] * dk['n'])
          .groupby('model', as_index=False).agg(n=('n', 'sum'), w1=('w1', 'sum'), w3=('w3', 'sum')))
pool['top1'] = pool['w1'] / pool['n']; pool['top3'] = pool['w3'] / pool['n']
pool['year'] = 'pooled'
dk = pd.concat([dk, pool[['year', 'model', 'n', 'top1', 'top3']]], ignore_index=True)
dk.to_csv(OUT / 'dest_topk.csv', index=False)
print(f'\ndestination top-k (test switchers; excluded {excl}):')
print(dk.round(4).to_string())

# ================= fitted params, P1-P4 =================
pr = [{'param': 'a', 'value': a_}, {'param': 'gs', 'value': gs_},
      {'param': 'ga', 'value': ga_}, {'param': 'beta', 'value': beta_},
      {'param': 's_persistence', 'value': s_best}]
if have_hist:
    pr += [{'param': 'rho', 'value': rho}, {'param': 'gamma', 'value': gamma},
           {'param': 'w_r', 'value': w_r}]
pr += [{'param': f'hazard[{b}|home={h}]', 'value': RATE[(b, h)]} for b in BANDS for h in (False, True)]
pd.DataFrame(pr).to_csv(OUT / 'fitted_params.csv', index=False)

print('\n================= EXPECTATIONS =================')
print(f'P1 hazard declines with tenure ({mono}) and is lower for is_home ({home_lower}): '
      f'{"SUPPORTED" if mono and home_lower else "MIXED" if mono or home_lower else "REJECTED"}')
print(f'P2 person AUC {auc_pooled:.4f} > 0.60: {"SUPPORTED" if auc_pooled > 0.60 else "REJECTED"}')
print(f'P3 hazard-sum MAPE {piv.loc["pooled","hazard_sum"]:.4f} <= last-rate '
      f'{piv.loc["pooled","last_rate"]:.4f}: {"SUPPORTED" if p3 else "REJECTED"}')
print(f'P4 chain LL {l3.loc[l3.year=="pooled","ll_chain"].iloc[0]:.4f} vs persistence '
      f'{l3.loc[l3.year=="pooled","ll_persistence"].iloc[0]:.4f} -> chain loses: {p4_loses} '
      f'(the expectation was that it loses)')
