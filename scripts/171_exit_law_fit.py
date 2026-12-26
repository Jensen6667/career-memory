# -*- coding: utf-8 -*-
"""171: the compact law for the yearly probability of leaving the current industry,
    h(tau, H) = h0 * exp(-lambda * sqrt(tau)) * c^H,
tau = years already spent in the current industry (band midpoint), H = 1 if the worker had held
the industry before the current stay. Fitted by least squares, on the level of the rate and
without weights, to the twelve training-period rates of 100_simulate_eval (six tenure bands x
H; each rate is the mean over 2006-2019 of the yearly rate).
Output: <OUTPUTS>/171_exit_law/{params.csv, cells.csv}"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import OUTPUTS

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

OUT = OUTPUTS / '171_exit_law'
OUT.mkdir(parents=True, exist_ok=True)
MID = {'0-1': 0.5, '1-2': 1.5, '2-3': 2.5, '3-5': 4.0, '5-10': 7.5, '10+': 12.0}
f = pd.read_csv(OUTPUTS / '100_simulate_eval/fitted_params.csv')
f = f[f.param.str.startswith('hazard[')].copy()
f['tenure_band'] = f.param.str.extract(r'hazard\[(.*)\|')[0]
f['held_before'] = f.param.str.contains('home=True').astype(int)
f['tau'] = f.tenure_band.map(MID)
f = f.rename(columns={'value': 'rate'})[['tenure_band', 'held_before', 'tau', 'rate']]
law = lambda p, tau, H: p[0] * np.exp(-p[1] * np.sqrt(tau)) * p[2] ** H
r = least_squares(lambda p: law(p, f.tau.to_numpy(), f.held_before.to_numpy()) - f.rate.to_numpy(), [0.15, 0.5, 1.3])
J = r.jac; s2 = (r.fun ** 2).sum() / (len(f) - 3)
se = np.sqrt(np.diag(np.linalg.inv(J.T @ J) * s2))
f['law'] = law(r.x, f.tau.to_numpy(), f.held_before.to_numpy())
f['law_over_rate'] = f.law / f.rate
pd.DataFrame({'param': ['h0', 'lambda', 'c'], 'value': r.x, 'se': se}).to_csv(OUT / 'params.csv', index=False)
f.to_csv(OUT / 'cells.csv', index=False)
print(f'h0 = {r.x[0]:.4f} ({se[0]:.4f}), lambda = {r.x[1]:.4f} ({se[1]:.4f}), c = {r.x[2]:.4f} ({se[2]:.4f}); '
      f'largest relative gap {np.abs(f.law_over_rate - 1).max():.3f}')
print(f.round(4).to_string(index=False))
