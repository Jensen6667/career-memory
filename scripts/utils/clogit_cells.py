"""Conditional logit in which the history term is a set of cell indicators (one coefficient per cell of
held options; never-held options are the reference) plus the two controls ld_c and lpop. Same estimator
and worker-clustered sandwich as utils/clogit.py, written with sparse sums so that a hundred cells on
17.7 million options need no dense design matrix. First used in 177; here as a module for 179."""
import numpy as np
import pandas as pd


def _pairs(key):
    """index pairs (a, b) of held options that share a key (choice set or worker), both orders and a = b."""
    d = pd.DataFrame({'k': key, 'i': np.arange(len(key))})
    p = d.merge(d, on='k')
    return p.i_x.to_numpy(), p.i_y.to_numpy()


class CellLogit:
    def __init__(self, men):
        """men: one row per option with columns menu, person, chosen, ret, ld_c, lpop."""
        self.gi = pd.factorize(men.menu.to_numpy())[0]; self.nm = int(self.gi.max()) + 1
        self.ci = pd.factorize(men.person.to_numpy())[0]; self.nw = int(self.ci.max()) + 1
        self.y = men.chosen.to_numpy(float)
        self.Xd = men[['ld_c', 'lpop']].to_numpy(float)
        self.hrow = np.flatnonzero(men.ret.to_numpy() == 1)
        self.PM = _pairs(self.gi[self.hrow]); self.PW = _pairs(self.ci[self.hrow])

    def prob(self, ctl, alpha, cell_h):
        """alpha: coefficients of cells 1..nc; cell_h: cell of every held option (0 = treated as never held)."""
        u = self.Xd @ np.asarray(ctl, float)
        u[self.hrow] += np.concatenate([[0.0], alpha])[cell_h]
        m = np.full(self.nm, -np.inf); np.maximum.at(m, self.gi, u)
        eu = np.exp(u - m[self.gi]); den = np.bincount(self.gi, weights=eu, minlength=self.nm)
        ll = float(np.sum((u - m[self.gi] - np.log(den[self.gi]))[self.y == 1]))
        return eu / den[self.gi], ll

    def fit(self, cell_h, nc):
        """Maximum likelihood. Returns b (nc,), their clustered standard errors, the two control coefficients and the log-likelihood."""
        gi, ci, y, Xd, hrow, PM, PW = self.gi, self.ci, self.y, self.Xd, self.hrow, self.PM, self.PW
        th = np.zeros(2 + nc)
        for it in range(80):
            p, _ = self.prob(th[:2], th[2:], cell_h)
            r = y - p; ph = p[hrow]
            g = np.concatenate([Xd.T @ r, np.bincount(cell_h, weights=r[hrow], minlength=nc + 1)[1:]])
            md = np.column_stack([np.bincount(gi, weights=p * Xd[:, k], minlength=self.nm) for k in range(2)])
            H = np.zeros((2 + nc, 2 + nc))
            H[:2, :2] = Xd.T @ (p[:, None] * Xd) - md.T @ md
            for k in range(2):
                v = (np.bincount(cell_h, weights=ph * Xd[hrow, k], minlength=nc + 1) - np.bincount(cell_h, weights=ph * md[gi[hrow], k], minlength=nc + 1))[1:]
                H[k, 2:] = v; H[2:, k] = v
            C = np.diag(np.bincount(cell_h, weights=ph, minlength=nc + 1).astype(float))
            C -= np.bincount(cell_h[PM[0]] * (nc + 1) + cell_h[PM[1]], weights=ph[PM[0]] * ph[PM[1]], minlength=(nc + 1) ** 2).reshape(nc + 1, nc + 1)
            H[2:, 2:] = C[1:, 1:]
            step = np.linalg.solve(H + 1e-6 * np.eye(len(th)), g)
            if np.abs(step).max() > 2: step *= 2 / np.abs(step).max()
            th += step
            if np.abs(step).max() < 1e-10: break
        p, ll = self.prob(th[:2], th[2:], cell_h)
        r = y - p; rh = r[hrow]
        Sd = np.column_stack([np.bincount(ci, weights=r * Xd[:, k], minlength=self.nw) for k in range(2)])
        B = np.zeros_like(H)
        B[:2, :2] = Sd.T @ Sd
        for k in range(2):
            v = np.bincount(cell_h, weights=rh * Sd[ci[hrow], k], minlength=nc + 1)[1:]
            B[k, 2:] = v; B[2:, k] = v
        B[2:, 2:] = np.bincount(cell_h[PW[0]] * (nc + 1) + cell_h[PW[1]], weights=rh[PW[0]] * rh[PW[1]], minlength=(nc + 1) ** 2).reshape(nc + 1, nc + 1)[1:, 1:]
        Hinv = np.linalg.inv(H)
        V = Hinv @ B @ Hinv * self.nw / (self.nw - 1)
        return {'b': th[2:], 'se': np.sqrt(np.diag(V))[2:], 'ctl': th[:2], 'loglik': ll, 'iters': it + 1}


def fit_grid(men, cell, nc):
    """men: options (columns as for CellLogit); cell: 0 for a never-held option, 1..nc for the cell of a held one.
    A cell whose options are never chosen has no finite coefficient (its options drop out of their choice
    sets), and neither has a cell whose options are always chosen (their choice sets drop out); both are
    removed before fitting and come back as NaN. The log-likelihood is that of the remaining data, which
    is also the supremum on all of it."""
    menu = men.menu.to_numpy(); yv = men.chosen.to_numpy()
    keep = np.ones(len(men), bool)
    while True:
        c = cell[keep]
        n_opt = np.bincount(c, minlength=nc + 1); n_ch = np.bincount(c, weights=yv[keep], minlength=nc + 1)
        zero = np.flatnonzero((n_opt > 0) & (n_ch == 0)); zero = zero[zero > 0]
        full = np.flatnonzero((n_opt > 0) & (n_ch == n_opt)); full = full[full > 0]
        if len(zero) == 0 and len(full) == 0: break
        idx = np.flatnonzero(keep)
        drop = np.isin(c, zero) | np.isin(menu[keep], menu[keep][np.isin(c, full)])
        keep[idx[drop]] = False
    sub = men[keep]; c = cell[keep]
    est = np.flatnonzero(np.bincount(c, minlength=nc + 1)[1:] > 0) + 1
    remap = np.zeros(nc + 1, dtype=np.int64); remap[est] = np.arange(1, len(est) + 1)
    M = CellLogit(sub)
    r = M.fit(remap[c[M.hrow]], len(est))
    b = np.full(nc, np.nan); se = np.full(nc, np.nan)
    b[est - 1] = r['b']; se[est - 1] = r['se']
    return {'b': b, 'se': se, 'ctl': r['ctl'], 'loglik': r['loglik'], 'menus': M.nm, 'menus_dropped': int(pd.unique(menu).size - M.nm),
            'options_dropped': int((~keep).sum()), 'cells_estimated': len(est)}
