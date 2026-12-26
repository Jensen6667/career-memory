# -*- coding: utf-8 -*-
"""125b: fit the exploration law P_new = rho * S^-gamma on the 125 CSVs.
Same recipe as 108 (log-log polyfit over S in [2,8], residual weight sqrt(n), i.e.
count-weighted squared residuals). One row per (file, window).
usage: python scripts/125_pnew_fit.py outputs/125_pnew_fullhist/*.csv"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
import numpy as np
import pandas as pd

rows = []
for f in sys.argv[1:]:
    d = pd.read_csv(f)
    d['pnew'] = d.n_new / d.n
    both = d.groupby('S', as_index=False)[['n', 'n_new']].sum()
    both['win'] = 'all_years'
    both['pnew'] = both.n_new / both.n
    for win, g in list(d.groupby('win')) + [('all_years', both)]:
        a = g[g.S.between(2, 8)]
        b = np.polyfit(np.log(a.S), np.log(a.pnew), 1, w=np.sqrt(a.n))
        rows.append({'file': Path(f).name, 'win': win, 'rho': np.exp(b[1]), 'gamma': -b[0],
                     'n_S2_8': int(a.n.sum()),
                     **{f'p{s}': float(g[g.S == s].pnew.iloc[0]) for s in (2, 4, 8) if (g.S == s).any()}})
out = pd.DataFrame(rows)
print(out.round(4).to_string(index=False))
out.to_csv(Path(sys.argv[1]).parent / 'fits.csv', index=False)
