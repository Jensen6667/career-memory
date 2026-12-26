# -*- coding: utf-8 -*-
"""126: does the return odds ratio survive dropping returns to a former employer?
108's history indicator only requires the earlier spell to be at an employer other
than the origin employer, so re-employment by a former employer in the destination
industry ("boomerang" moves) counts as a return. Here we refit the canonical gated
clogit on the saved 108 menus after dropping switches whose destination employer
appears in the person's earlier spells:
  excl_boom_dest : nxt_co matches an earlier spell in the destination industry
  excl_boom_any  : nxt_co matches any earlier spell
Outputs: outputs/126_boomerang_or/{results.csv, shares.csv}"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import OUTPUTS
from utils.clogit import clogit
from utils.sample import TAG, tagged, moves20_path
from utils.blocked import blocked_sets

import numpy as np
import pandas as pd

OUT = OUTPUTS / tagged('126_boomerang_or')
OUT.mkdir(parents=True, exist_ok=True)

print(f'loading moves20 (row order = 108 menu ids; sample tag {TAG!r})...')
mv = pd.read_parquet(moves20_path(OUTPUTS),
                     columns=['PERSON_ID', 'i', 'j', 'cur_co', 'nxt_co', 'nxt_sd', 'prior'])
boom_dest, boom_any, ret_g = [], [], []
recent_is_origin, ya_recent, w_ch, w_k = [], [], [], []
blk = blocked_sets(mv.PERSON_ID.to_numpy(), mv.nxt_sd.to_numpy(), mv.i.to_numpy())   # empty unless JOB_DROP_BLOCKED=1
for row, i, j, nco, cco, nsd, bset in zip(mv.prior.to_numpy(), mv.i.to_numpy(), mv.j.to_numpy(),
                                          mv.nxt_co.to_numpy(), mv.cur_co.to_numpy(), mv.nxt_sd.to_numpy(), blk):
    bd = ba = rg = False
    lastend, allinds = {}, set()
    for p in (row if row is not None else []):
        allinds.add(p['ind'])
        if p['co'] == nco:
            ba = True
            if p['ind'] == j:
                bd = True
        if p['co'] != cco and p['ed'] is not None and p['ed'] <= nsd:
            if p['ind'] == j:
                rg = True
            if p['ind'] not in lastend or p['ed'] > lastend[p['ind']]:
                lastend[p['ind']] = p['ed']
    for k in bset:                       # cannot be entered at this date, so not an industry to return to
        lastend.pop(k, None)
    boom_dest.append(bd); boom_any.append(ba); ret_g.append(rg)
    # 108 takes the most recently departed industry over all
    # qualifying earlier industries, including the origin, which is never on the menu.
    # Recompute it among feasible destinations (origin excluded).
    rec_all = max(lastend, key=lastend.get) if lastend else None
    recent_is_origin.append(rec_all == i)
    feas = {k: v for k, v in lastend.items() if k != i}
    rec = max(feas, key=feas.get) if feas else None
    ya_recent.append((nsd - feas[rec]).days / 365.25 if rec is not None else np.nan)
    # recency weight w with 111's definition: return moves (j held before), j among the
    # feasible qualifying earlier industries, most-recent = latest exit (origin excluded)
    if j in allinds and j in feas:
        w_ch.append(j == rec); w_k.append(len(feas))
flags = pd.DataFrame({'menu': np.arange(len(mv)), 'boom_dest': boom_dest,
                      'boom_any': boom_any, 'ret_g_sw': ret_g,
                      'recent_is_origin': recent_is_origin, 'ya_recent': ya_recent})
sh = {
    'n_switches': len(flags),
    'share_boom_dest_all': flags.boom_dest.mean(),
    'share_boom_any_all': flags.boom_any.mean(),
    'n_gated_returns': int(flags.ret_g_sw.sum()),
    'share_boom_dest_among_gated_returns': flags.loc[flags.ret_g_sw, 'boom_dest'].mean(),
    'share_boom_any_among_gated_returns': flags.loc[flags.ret_g_sw, 'boom_any'].mean(),
    'share_recent_is_origin_among_switches_with_history': flags.recent_is_origin[flags.ya_recent.notna() | flags.recent_is_origin].mean(),
}
# refit w (108 fitted it with the origin inside the candidate count)
from scipy.optimize import minimize_scalar
ch = np.array(w_ch, float); kk = np.array(w_k, float)
def nll_w(w):
    p = np.clip(w / (w + kk - 1), 1e-9, 1 - 1e-9)
    return -(ch * np.log(p) + (1 - ch) * np.log(1 - p)).sum()
rw = minimize_scalar(nll_w, bounds=(0.5, 10), method='bounded')
sh['w_recency_origin_excluded'] = rw.x
sh['share_return_to_most_recent'] = ch.mean()
sh['n_return_moves_for_w'] = len(ch)
print(pd.Series(sh).to_string())
pd.DataFrame([sh]).to_csv(OUT / 'shares.csv', index=False)

print('loading 108 menus...')
men = pd.read_parquet(OUTPUTS / tagged('108_canonical_fits') / 'menus.parquet')
men = men.merge(flags[['menu', 'boom_dest', 'boom_any', 'ya_recent']], on='menu', how='left')
print('menus:', men.menu.nunique())
# same derived indicators as 108 (decay bands, exposure interaction, recency split)
men['b_0_2'] = ((men.years_away >= 0) & (men.years_away < 2)).astype(int) * men.ret_g
men['b_2_5'] = ((men.years_away >= 2) & (men.years_away < 5)).astype(int) * men.ret_g
men['b_5_10'] = ((men.years_away >= 5) & (men.years_away < 10)).astype(int) * men.ret_g
men['b_10p'] = (men.years_away >= 10).astype(int) * men.ret_g
men['ret_x_lexpo'] = men.ret_g * men.lexpo
men['ret_recent'] = men.ret_g * men.is_recent            # 108's definition (origin may be "recent")
men['ret_older'] = men.ret_g * (1 - men.is_recent)
# corrected split: the candidate whose exit date equals the latest exit among feasible
# earlier industries (menus.parquet stores no industry id; years_away identifies it)
men['is_recent2'] = ((men.ret_g == 1) & ((men.years_away - men.ya_recent).abs() < 1e-9)).astype(int)
men['ret_recent2'] = men.ret_g * men.is_recent2
men['ret_older2'] = men.ret_g * (1 - men.is_recent2)
print('menus where 108 is_recent row exists:', men[men.is_recent == 1].menu.nunique(),
      '| corrected:', men[men.is_recent2 == 1].menu.nunique())

results = []
def report(tag, feats, df):
    th, se = clogit(df, feats)
    for f, b, s in zip(feats, th, se):
        results.append({'model': tag, 'feat': f, 'coef': b, 'se': s, 'OR': np.exp(b),
                        'ci_lo': np.exp(b - 1.96 * s), 'ci_hi': np.exp(b + 1.96 * s),
                        'menus': df.menu.nunique()})
    show = '  '.join(f'{f}={np.exp(b):.2f}' for f, b in zip(feats, th) if f not in ('ld_c', 'lpop'))
    print(f'{tag:32s} {show}  menus={df.menu.nunique()}')

# the whole 108 clogit family, on all menus (reproduces 108) and without boomerang moves
for sample, df in [('all', men), ('excl_boom', men[~men.boom_dest])]:
    print(f'\n=== {sample} ===')
    report(f'{sample}/canonical_gated', ['ret_g', 'ld_c', 'lpop'], df)
    report(f'{sample}/decay_bands', ['b_0_2', 'b_2_5', 'b_5_10', 'b_10p', 'ld_c', 'lpop'], df)
    report(f'{sample}/decay_bands_expo', ['b_0_2', 'b_2_5', 'b_5_10', 'b_10p', 'ret_x_lexpo', 'ld_c', 'lpop'], df)
    report(f'{sample}/recency', ['ret_recent', 'ret_older', 'ld_c', 'lpop'], df)
    report(f'{sample}/recency_origin_excluded', ['ret_recent2', 'ret_older2', 'ld_c', 'lpop'], df)
    if not TAG:   # the 136 shards carry no later-entry table (taste control outside experiment B)
        report(f'{sample}/taste_control_ref', ['ret_u', 'ld_c', 'lpop'], df)
        report(f'{sample}/taste_control', ['ret_u', 'fut', 'ld_c', 'lpop'], df)
    ors = []
    for yr, sub in df.groupby('yr'):
        th, se = clogit(sub, ['ret_g', 'ld_c', 'lpop'])
        ors.append({'sample': sample, 'yr': yr, 'OR': np.exp(th[0]), 'se': se[0]})
    ydf = pd.DataFrame(ors)
    print(f'{sample}/yearly OR range: {ydf.OR.min():.2f} - {ydf.OR.max():.2f}')
    ydf.to_csv(OUT / f'yearly_{sample}.csv', index=False)
pd.DataFrame(results).to_csv(OUT / 'results.csv', index=False)
print('DONE ->', OUT)
