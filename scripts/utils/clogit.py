"""Conditional logit with person-clustered sandwich SEs (lifted verbatim from
108_canonical_fits.py so later scripts can refit on saved menus without
re-running 108)."""
import numpy as np


def clogit(df, feats, cluster='person', group='menu', y='chosen'):
    X = df[feats].to_numpy(float)
    yv = df[y].to_numpy(float)
    grp = df[group].to_numpy()
    ug, gi = np.unique(grp, return_inverse=True)
    th = np.zeros(X.shape[1])
    for _ in range(60):
        u = X @ th
        m = np.full(len(ug), -np.inf); np.maximum.at(m, gi, u)
        eu = np.exp(u - m[gi])
        den = np.bincount(gi, weights=eu, minlength=len(ug))
        P = eu / den[gi]
        gvec = X.T @ (yv - P)
        XP = np.zeros((len(ug), X.shape[1]))
        for c in range(X.shape[1]):
            XP[:, c] = np.bincount(gi, weights=P * X[:, c], minlength=len(ug))
        H = -(X.T @ (P[:, None] * X) - XP.T @ XP) - 1e-6 * np.eye(X.shape[1])
        step = np.linalg.solve(H, gvec)
        ns = np.abs(step).max()
        if ns > 2.0:
            step *= 2.0 / ns
        th -= step
        if np.abs(step).max() < 1e-10:
            break
    u = X @ th
    m = np.full(len(ug), -np.inf); np.maximum.at(m, gi, u)
    eu = np.exp(u - m[gi]); den = np.bincount(gi, weights=eu, minlength=len(ug))
    P = eu / den[gi]
    sc_rows = X * (yv - P)[:, None]
    cl = df[cluster].to_numpy()
    uc, ci = np.unique(cl, return_inverse=True)
    Sc = np.zeros((len(uc), X.shape[1]))
    for c in range(X.shape[1]):
        Sc[:, c] = np.bincount(ci, weights=sc_rows[:, c], minlength=len(uc))
    XP = np.zeros((len(ug), X.shape[1]))
    for c in range(X.shape[1]):
        XP[:, c] = np.bincount(gi, weights=P * X[:, c], minlength=len(ug))
    H = X.T @ (P[:, None] * X) - XP.T @ XP
    Hinv = np.linalg.inv(H)
    V = Hinv @ (Sc.T @ Sc) @ Hinv
    G = len(uc)
    V *= G / (G - 1)
    return th, np.sqrt(np.diag(V))
