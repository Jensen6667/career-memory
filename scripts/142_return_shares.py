# -*- coding: utf-8 -*-
"""142: raw counts behind the two "which earlier industry does a return go to" panels
(Fig. 3e,f of the paper).
Universe: return moves of the canonical sample = switches whose destination is one of the
worker's qualifying earlier industries other than the origin (same rule as 126 and 111: an
earlier job at an employer other than the origin employer, with a recorded end on or before
the destination start). Each such industry is one candidate; exactly one is chosen.
  return_by_tenure_share.csv : candidates binned by their share of the worker's recorded
      time across the candidate industries (time = 108's exposure: durations of all earlier
      jobs in the industry, capped at the switch date, missing end = switch date). Moves
      with a single candidate are left out (share 1, chosen by construction).
  return_by_recency_rank.csv : candidates by recency rank (1 = left most recently).
Both for all return moves and without moves back to a former employer (126's boom_dest).
Benchmarks per row: uniform (1/z), time-proportional return (the share itself) and the
paper's recency rule w/(w+z-1), others 1/(w+z-1), with w read from 126/shares.csv.
Outputs: outputs/142_return_shares/{return_by_tenure_share.csv, return_by_recency_rank.csv,
README.txt}"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import OUTPUTS
from utils.blocked import blocked_sets

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

OUT = OUTPUTS / '142_return_shares'
OUT.mkdir(parents=True, exist_ok=True)
W = float(pd.read_csv(OUTPUTS / '126_boomerang_or/shares.csv').w_recency_origin_excluded.iloc[0])
print(f'recency weight from 126: w = {W:.4f}')

mv = pd.read_parquet(OUTPUTS / '107_canonical/moves20.parquet',
                     columns=['PERSON_ID', 'i', 'j', 'cur_co', 'nxt_co', 'nxt_sd', 'prior'])
print('switches:', len(mv))
blk = blocked_sets(mv.PERSON_ID.to_numpy(), mv.nxt_sd.to_numpy(), mv.i.to_numpy())   # empty unless JOB_DROP_BLOCKED=1

mid, rank, chosen, zz, boom, f_all, f_doc = [], [], [], [], [], [], []
for m, (row, i, j, nco, cco, nsd) in enumerate(zip(mv.prior.to_numpy(), mv.i.to_numpy(), mv.j.to_numpy(),
                                                   mv.nxt_co.to_numpy(), mv.cur_co.to_numpy(),
                                                   mv.nxt_sd.to_numpy())):
    if row is None:
        continue
    lastend, expo, expo_doc, bd = {}, {}, {}, False
    for p in row:
        ind, co, psd, ped = p['ind'], p['co'], p['sd'], p['ed']
        end_eff = ped if ped is not None else nsd
        try:
            yrs = max((min(end_eff, nsd) - psd).days, 0) / 365.25
        except Exception:
            yrs = 0.0
        expo[ind] = expo.get(ind, 0.0) + yrs
        if ped is not None:
            expo_doc[ind] = expo_doc.get(ind, 0.0) + yrs
        if co == nco and ind == j:
            bd = True
        if co != cco and ped is not None and ped <= nsd:
            if ind not in lastend or ped > lastend[ind]:
                lastend[ind] = ped
    for k in blk[m]:                     # cannot be entered at this date, so not an industry to return to
        lastend.pop(k, None)
    if j not in lastend or j == i:
        continue                                            # not a return move
    order = sorted(((k, v) for k, v in lastend.items() if k != i), key=lambda t: t[1], reverse=True)
    z = len(order)
    tot = sum(expo[k] for k, _ in order); tot_doc = sum(expo_doc.get(k, 0.0) for k, _ in order)
    for r, (k, _) in enumerate(order, 1):
        mid.append(m); rank.append(r); chosen.append(k == j); zz.append(z); boom.append(bd)
        f_all.append(expo[k] / tot if tot > 0 else np.nan)
        f_doc.append(expo_doc.get(k, 0.0) / tot_doc if tot_doc > 0 else np.nan)

c = pd.DataFrame({'move': mid, 'rank': rank, 'chosen': np.array(chosen, bool), 'z': zz,
                  'boom': np.array(boom, bool), 'f': f_all, 'f_doc': f_doc})
c['p_uniform'] = 1.0 / c.z
c['p_rule'] = np.where(c['rank'] == 1, W, 1.0) / (W + c.z - 1)
nret = c.move.nunique()
first = c[c['rank'] == 1]
print(f'return moves: {nret:,} (126: 289,376) | to the most recently left: {first.chosen.mean():.4f} (126: 0.7292)')
print(f'  with one returnable industry: {(first.z == 1).mean():.3f} | two: {(first.z == 2).mean():.3f} | '
      f'three or more: {(first.z >= 3).mean():.3f}')
print(f'  back to a former employer: {first.boom.mean():.4f} (126: 0.2751)')
for nm, d in [('all', first), ('excl former employer', first[~first.boom])]:
    ch = d.chosen.to_numpy(float); kk = d.z.to_numpy(float)
    r = minimize_scalar(lambda w: -(ch * np.log(np.clip(w / (w + kk - 1), 1e-9, 1 - 1e-9)) +
                                    (1 - ch) * np.log(np.clip(1 - w / (w + kk - 1), 1e-9, 1))).sum(),
                        bounds=(0.5, 10), method='bounded')
    print(f'  w refitted on {nm}: {r.x:.3f}  (n = {len(d):,}; most recent {ch.mean():.4f}; '
          f'among z >= 2: {d[d.z >= 2].chosen.mean():.4f}, n = {(d.z >= 2).sum():,})')

SAMPLES = [('all_switches', c), ('excluding_former_employer', c[~c.boom])]


def summarise(d, by):
    g = d.groupby(by, observed=True)
    out = g.agg(n_candidates=('chosen', 'size'), n_chosen=('chosen', 'sum'),
                share_uniform=('p_uniform', 'mean'), share_recency_rule=('p_rule', 'mean'))
    out['share_chosen'] = out.n_chosen / out.n_candidates
    return out


# ---- d1: share of recorded time across the candidate industries (moves with >= 2 candidates)
EDGES = np.linspace(0, 1, 11)
LABELS = [f'{a:.1f}-{b:.1f}' for a, b in zip(EDGES[:-1], EDGES[1:])]


def tenure_table(d, col):
    d = d[(d.z >= 2) & d[col].notna()].copy()
    d['f_bin'] = pd.cut(d[col], EDGES, labels=LABELS, include_lowest=True, right=True)
    out = summarise(d, 'f_bin')
    out['f_mean'] = d.groupby('f_bin', observed=True)[col].mean()
    out['n_return_moves'] = d.move.nunique()
    return out.reset_index()


rows = []
for nm, d in SAMPLES:
    t = tenure_table(d, 'f'); t.insert(0, 'sample', nm); rows.append(t)
t1 = pd.concat(rows, ignore_index=True)
t1['share_time_proportional'] = t1.f_mean
t1 = t1[['sample', 'f_bin', 'f_mean', 'n_candidates', 'n_chosen', 'share_chosen', 'share_uniform',
         'share_time_proportional', 'share_recency_rule', 'n_return_moves']]
t1.to_csv(OUT / 'return_by_tenure_share.csv', index=False, float_format='%.6f')
print('\n=== return_by_tenure_share.csv ===')
print(t1.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
chk = tenure_table(c, 'f_doc')
print('\ncheck: same table with time from jobs that have a recorded end only (all return moves)')
print(chk[['f_bin', 'n_candidates', 'share_chosen', 'share_uniform']].to_string(index=False, float_format=lambda x: f'{x:.4f}'))

# ---- d2: recency rank
rows = []
for nm, d in SAMPLES:
    for uni, dd in [('all_return_moves', d), ('two_or_more_returnable', d[d.z >= 2])]:
        dd = dd.copy()
        dd['recency_rank'] = np.where(dd['rank'] >= 5, '5+', dd['rank'].astype(str))
        t = summarise(dd, 'recency_rank').reset_index()
        t.insert(0, 'universe', uni); t.insert(0, 'sample', nm)
        t['n_return_moves'] = dd.move.nunique()
        rows.append(t)
t2 = pd.concat(rows, ignore_index=True)
t2 = t2[['sample', 'universe', 'recency_rank', 'n_candidates', 'n_chosen', 'share_chosen', 'share_uniform',
         'share_recency_rule', 'n_return_moves']]
t2.to_csv(OUT / 'return_by_recency_rank.csv', index=False, float_format='%.6f')
print('\n=== return_by_recency_rank.csv ===')
print(t2.to_string(index=False, float_format=lambda x: f'{x:.4f}'))

(OUT / 'README.txt').write_text(f"""Raw counts for Fig. 2 panels d1 and d2 (script 142_return_shares.py, canonical sample of 2,080,708 industry switches).

Unit of observation
  A return move is an industry switch whose destination is one of the worker's returnable
  earlier industries. An earlier industry is returnable if the worker held a job there, at an
  employer other than the one being left, with a recorded end date on or before the start of
  the new job; the industry being left is never returnable. There are {nret:,} return moves.
  Each returnable industry of each return move is one candidate. Exactly one candidate per
  move is chosen.

Common columns
  sample              all_switches | excluding_former_employer (moves whose new employer is a
                      former employer of the worker are dropped)
  n_candidates        candidates in the row
  n_chosen            candidates that were the actual destination
  share_chosen        n_chosen / n_candidates  (the data points)
  share_uniform       what picking one returnable industry at random would give (mean of 1/z,
                      z = number of returnable industries of the move)
  share_recency_rule  what the paper's recency rule gives with w = {W:.2f}: w/(w+z-1) for the
                      most recently left industry, 1/(w+z-1) for each of the others
  n_return_moves      return moves behind the block of rows

return_by_tenure_share.csv  (panel d1; return moves with at least two returnable industries,
because with a single one the share is 1 and it is chosen by construction)
  f_bin                    share of the worker's recorded earlier time spent in the candidate
                           industry, out of the time spent in all returnable industries of
                           that move (shares add to one within a move); ten equal bins
  f_mean                   mean share in the bin (x position)
  share_time_proportional  what return in proportion to time spent would give (= f_mean; the
                           diagonal)

return_by_recency_rank.csv  (panel d2)
  universe      all_return_moves (rank 1 gives the 73% quoted in the text) |
                two_or_more_returnable (same moves as d1)
  recency_rank  1 = the returnable industry left most recently, 2 = the one before, ..., 5+
""", encoding='utf-8')
print('\nDONE ->', OUT)
