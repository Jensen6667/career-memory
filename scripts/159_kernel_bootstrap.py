# -*- coding: utf-8 -*-
"""159: bootstrap over workers for the kernel fits of 147, 149 and 150 (200 draws).
Each draw gives every worker a Poisson(1) weight, and the conditional logits are refitted with
the menus weighted by their worker's weight (Newton steps from the full-sample estimate).
Refitted per draw, on the menus of 147 (dates clock):
  147  the 15 years-away indicators, three runs (all / no former employer / without the first bin)
       -> interval for every odds ratio and for the log-log slope over 1+ years away
  149  ratio form  a + d [ln(1+T) - ln(1+tau)]  fitted through 2019
  150  ratio form and log-linear form  a + b ln(1+T) + c ln(1+tau)  fitted on all years
Outputs: outputs/159_kernel_bootstrap/{draws.csv, intervals.csv}"""
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import OUTPUTS

import numpy as np
import pandas as pd

SRC = OUTPUTS / '147_kernel_empirical'
OUT = OUTPUTS / '159_kernel_bootstrap'
EDGES = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 16, 21, np.inf])
NB = int(os.environ.get('JOB_NBOOT', 200))
NPROC = int(os.environ.get('JOB_NPROC', 4))
EPS = 0.5 / 12
G = {}


class Model:
    """Rows sorted by menu; start = first row of each menu; chosen = row index of the chosen option."""
    def __init__(self, X, menu, chosen, person):
        o = np.argsort(menu, kind='stable')
        self.X = np.ascontiguousarray(X[o], dtype=np.float32)
        m = menu[o]
        self.start = np.flatnonzero(np.r_[True, m[1:] != m[:-1]])
        self.gi = np.cumsum(np.r_[True, m[1:] != m[:-1]]) - 1
        self.ch = np.flatnonzero(chosen[o] == 1)
        assert len(self.ch) == len(self.start)
        self.person = person[o][self.start]

    def _eval(self, th, w, need=2):
        """need: 0 = log-likelihood, 1 = + gradient, 2 = + negative Hessian."""
        X, st, gi = self.X, self.start, self.gi
        u = (X @ th.astype(np.float32)).astype(np.float64)
        u -= np.maximum.reduceat(u, st)[gi]
        eu = np.exp(u)
        den = np.add.reduceat(eu, st)
        ll = float((w * (u[self.ch] - np.log(den))).sum())
        if need == 0:
            return ll, None, None
        P = eu / den[gi]
        p = X.shape[1]
        XP = np.empty((len(st), p))
        for c in range(p):
            XP[:, c] = np.add.reduceat(P * X[:, c], st)
        g = (self.Xc * w[:, None]).sum(0) - (XP * w[:, None]).sum(0)
        if need == 1:
            return ll, g, None
        H = np.zeros((p, p))
        wr = (P * w[gi]).astype(np.float32)
        for a in range(0, len(X), 2_000_000):
            sl = slice(a, a + 2_000_000)
            H += (X[sl] * wr[sl, None]).T.astype(float) @ X[sl].astype(float)
        H -= (XP * w[:, None]).T @ XP
        return ll, g, H

    def fit(self, w, th0, tol=1e-6, refresh=False):
        """Newton steps with step halving. The Hessian is computed at the start and kept
        (refresh=True recomputes it every step: used for the full-sample fit from zero)."""
        if not hasattr(self, 'Xc'):
            self.Xc = self.X[self.ch].astype(float)
        th = np.array(th0, float)
        ll, g, H = self._eval(th, w, 2)
        for _ in range(100):
            step = np.linalg.solve(H, g)
            t = 1.0
            while True:
                ll2 = self._eval(th + t * step, w, 0)[0]
                if np.isfinite(ll2) and ll2 >= ll - 1e-9:
                    break
                t /= 2
                if t < 1e-6:
                    raise RuntimeError('no ascent step')
            th = th + t * step
            if np.abs(t * step).max() < tol:
                break
            ll, g, H2 = self._eval(th, w, 2 if refresh else 1)
            H = H2 if refresh else H
        return th


def build():
    men = pd.read_parquet(SRC / 'menus.parquet',
                          columns=['menu', 'person', 'yr', 'chosen', 'ret', 'fe', 'ld_c', 'lpop', 'years_away', 'years_spent'])
    pid = pd.factorize(men.person)[0]
    has = men.ret.to_numpy() == 1
    tau = men.years_away.to_numpy(); T = men.years_spent.to_numpy()
    b = np.full(len(men), -1)
    b[has] = np.searchsorted(EDGES, tau[has], side='right') - 1
    ctl = men[['ld_c', 'lpop']].to_numpy(float)
    menu = men.menu.to_numpy(); ch = men.chosen.to_numpy(); fe = men.fe.to_numpy().astype(bool)
    ind = np.zeros((len(men), 15), np.float32)
    ind[np.flatnonzero(has), b[has]] = 1
    M = {}
    X = np.c_[ind, ctl]
    M['bins/all'] = Model(X, menu, ch, pid)
    k = ~fe
    M['bins/no_former_employer'] = Model(X[k], menu[k], ch[k], pid[k])
    k = b != 0
    keep = k & np.isin(menu, menu[k & (ch == 1)])
    M['bins/tau_ge_1'] = Model(np.c_[ind[keep][:, 1:], ctl[keep]], menu[keep], ch[keep], pid[keep])
    lt = np.where(has, np.log1p(np.nan_to_num(tau)), 0.0)          # as 150
    lT = np.where(has, np.log1p(np.nan_to_num(T)), 0.0)
    r = has.astype(float)
    Xr = np.c_[r, lT - lt, ctl]
    M['ratio/all_years'] = Model(Xr, menu, ch, pid)
    k = men.yr.to_numpy() <= 2019
    M['ratio/through_2019'] = Model(Xr[k], menu[k], ch[k], pid[k])
    M['loglinear/all_years'] = Model(np.c_[r, lT, lt, ctl], menu, ch, pid)
    tm = {}                                   # mean years away of the chosen returns, per bin (for the slope)
    for name in ('bins/all', 'bins/no_former_employer', 'bins/tau_ge_1'):
        kk = {'bins/all': np.ones(len(men), bool), 'bins/no_former_employer': ~fe, 'bins/tau_ge_1': keep}[name]
        c = kk & (ch == 1) & has
        tm[name] = pd.Series(tau[c]).groupby(b[c]).mean().reindex(range(15)).to_numpy()
    kb = pd.read_csv(SRC / 'kernel_bins.csv')
    kb = kb[(kb.clock == 'dates') & kb.feat.str.match('b[0-9]+$')]
    se = {'bins/' + r: g.set_index(g.feat.str[1:].astype(int)).se.reindex(range(15)).to_numpy() for r, g in kb.groupby('run')}
    return M, int(pid.max()) + 1, tm, se


def init():
    G['M'], G['np'], G['tm'], G['se'] = build()
    G['th0'] = {k: m.fit(np.ones(len(m.start)), np.zeros(m.X.shape[1]), refresh=True) for k, m in G['M'].items()}


def one(seed):
    if not G:
        init()
    w_p = np.ones(G['np']) if seed < 0 else np.random.default_rng(seed).poisson(1.0, G['np']).astype(float)
    row = {'draw': seed}
    for name, m in G['M'].items():
        th = m.fit(w_p[m.person], G['th0'][name])
        kind = name.split('/')[0]
        if kind == 'bins':
            first = 1 if name.endswith('tau_ge_1') else 0
            for n in range(first, 15):
                row[f'{name}/b{n}'] = th[n - first]
            idx = np.arange(1, 15)
            sl = np.polyfit(np.log(G['tm'][name][idx]), th[idx - first], 1, w=1 / G['se'][name][idx])   # weights of 147
            row[f'{name}/slope_tau_ge_1'] = sl[0]
        elif kind == 'ratio':
            row[f'{name}/a'], row[f'{name}/d'] = th[0], th[1]
        else:
            row[f'{name}/a'], row[f'{name}/b_lnT'], row[f'{name}/c_lntau'] = th[0], th[1], th[2]
    return row


def main():
    from concurrent.futures import ProcessPoolExecutor
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(NPROC) as ex:
        rows = list(ex.map(one, [-1] + list(range(1, NB + 1)), chunksize=1))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / 'draws.csv', index=False)
    full, bs = d[d.draw < 0].iloc[0], d[d.draw > 0]
    res = []
    for c in d.columns[1:]:
        coef = not (c.endswith('slope_tau_ge_1') or c.split('/')[-1] in ('d', 'b_lnT', 'c_lntau'))
        f = np.exp if coef else (lambda v: v)
        res.append({'quantity': c, 'scale': 'odds ratio' if coef else 'exponent',
                    'estimate': f(full[c]), 'ci_lo': f(bs[c].quantile(0.025)), 'ci_hi': f(bs[c].quantile(0.975)),
                    'boot_se_raw': bs[c].std(), 'draws': len(bs)})
    res = pd.DataFrame(res)
    res.to_csv(OUT / 'intervals.csv', index=False)
    print(res.to_string(index=False, float_format=lambda v: f'{v:.4f}'))


if __name__ == '__main__':
    main()
