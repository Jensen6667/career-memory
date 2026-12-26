# -*- coding: utf-8 -*-
"""129: refit the role recency weight w_r with the candidate definition the simulator
uses. 109 fitted w_r with the current role inside the candidate count and as a
possible "most recent" role, but a role change can never land on the current role and
120 draws returns from earlier roles other than the current one. Same role gate as
109 (earlier spell has a recorded end date; no exit-before-switch requirement).
Outputs: outputs/129_role_recency_w/results.csv + console."""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import OUTPUTS

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from utils.sample import TAG, DROP_UNEMP, tagged, moves20_path

OUT = OUTPUTS / tagged('129_role_recency_w')
OUT.mkdir(parents=True, exist_ok=True)

print(f'loading... (sample tag {TAG!r}, drop unemployed {DROP_UNEMP})')
mv = pd.read_parquet(moves20_path(OUTPUTS),
                     columns=['cur_role', 'nxt_role', 'prior'])
mv = mv[mv.cur_role.notna() & mv.nxt_role.notna() & (mv.cur_role != mv.nxt_role)]
if DROP_UNEMP:
    mv = mv[(mv.cur_role != 'unemployed') & (mv.nxt_role != 'unemployed')]
print('role-changing switches:', len(mv))

def fit(ch, kk):
    ch = np.array(ch, float); kk = np.array(kk, float)
    r = minimize_scalar(lambda w: -np.sum(ch * np.log(np.clip(w / (w + kk - 1), 1e-9, 1)) +
                                          (1 - ch) * np.log(np.clip(1 - w / (w + kk - 1), 1e-9, 1))),
                        bounds=(0.5, 12), method='bounded')
    return float(r.x), float(ch.mean()), len(ch)

old_ch, old_k, new_ch, new_k = [], [], [], []
for row, cr, nr in zip(mv.prior.to_numpy(), mv.cur_role.to_numpy(), mv.nxt_role.to_numpy()):
    proles, rlast = set(), {}
    for p in (row if row is not None else []):
        if p['role'] is not None and not (DROP_UNEMP and p['role'] == 'unemployed'):
            proles.add(p['role'])
            if p['ed'] is not None and (p['role'] not in rlast or p['ed'] > rlast[p['role']]):
                rlast[p['role']] = p['ed']
    is_return = nr in proles
    # 109's definition (current role inside the candidate set)
    if is_return and rlast:
        old_ch.append(nr == max(rlast, key=rlast.get)); old_k.append(len(rlast))
    # simulator's definition: candidates = earlier roles other than the current one
    feas = {k: v for k, v in rlast.items() if k != cr}
    if is_return and nr in feas:
        new_ch.append(nr == max(feas, key=feas.get)); new_k.append(len(feas))

rows = []
for tag, ch, kk in [('109_current_role_included', old_ch, old_k),
                    ('current_role_excluded', new_ch, new_k)]:
    w, share, n = fit(ch, kk)
    rows.append({'definition': tag, 'w_r': w, 'share_most_recent': share, 'n_return_moves': n})
    print(f'{tag:28s} w_r={w:.3f}  share most-recent={share:.3f}  n={n}')
pd.DataFrame(rows).to_csv(OUT / 'results.csv', index=False)
print('DONE ->', OUT)
