import sys; sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, pandas as pd

OUT = 'C:/job_shared/outputs/102_role/'

# ---------- (b) conditional logit, full menus ----------
vocab = pd.read_csv(OUT + 'role_vocab.csv')
roles = vocab['role'].tolist()          # 24 roles
V = len(roles)
ridx = {r: k for k, r in enumerate(roles)}
log_pop = np.log(vocab['share_dest_switch'].values)   # destination share among role-switch moves (full data)

s = pd.read_parquet(OUT + 'clogit_sample.parquet')
N = len(s)
cur = s['cur_role'].map(ridx).values
nxt = s['nxt_role'].map(ridx).values

# gated return indicator matrix (N, V)
G = np.zeros((N, V), dtype=np.float64)
for irow, lst in enumerate(s['gated_roles'].values):
    if lst is None:
        continue
    for r in lst:
        G[irow, ridx[r]] = 1.0

# menu = all roles except cur_role -> uniform size V-1
mask = np.ones((N, V), dtype=bool)
mask[np.arange(N), cur] = False
alt = np.where(mask)[1].reshape(N, V - 1)             # (N, 23) role indices
X_ret = np.take_along_axis(G, alt, axis=1)            # (N, 23)
X_pop = log_pop[alt]                                  # (N, 23)
X = np.stack([X_ret, X_pop], axis=2)                  # (N, 23, 2)
# chosen position within menu
chosen_pos = (alt == nxt[:, None]).argmax(axis=1)
assert (np.take_along_axis(alt, chosen_pos[:, None], 1).ravel() == nxt).all()

def negll_grad_hess(b):
    U = X @ b                                         # (N, 23)
    U -= U.max(axis=1, keepdims=True)
    E = np.exp(U); P = E / E.sum(axis=1, keepdims=True)
    ll = np.log(P[np.arange(N), chosen_pos]).sum()
    xbar = np.einsum('nj,njk->nk', P, X)              # (N, 2)
    xch = X[np.arange(N), chosen_pos]                 # (N, 2)
    grad = (xch - xbar).sum(axis=0)
    Exx = np.einsum('nj,njk,njl->kl', P, X, X)
    H = -(Exx - xbar.T @ xbar)                        # Hessian of ll
    return -ll, -grad, -H

b = np.zeros(2)
for it in range(50):
    f, g, H = negll_grad_hess(b)
    step = np.linalg.solve(H, g)
    b -= step
    if np.abs(step).max() < 1e-10:
        break
f, g, H = negll_grad_hess(b)
se = np.sqrt(np.diag(np.linalg.inv(H)))
from scipy import stats
z = b / se
res = pd.DataFrame({
    'var': ['is_role_return_gated', 'log_role_popularity'],
    'coef': b, 'se': se, 'z': z,
    'p': 2 * stats.norm.sf(np.abs(z)),
    'OR': np.exp(b),
    'OR_lo95': np.exp(b - 1.96 * se), 'OR_hi95': np.exp(b + 1.96 * se)})
print("=== (b) ROLE-RETURN CONDITIONAL LOGIT (N=%d menus, %d alts each) ===" % (N, V - 1))
print(res.to_string(index=False))
print("iters:", it + 1, " logL:", -f)
res.to_csv(OUT + 'clogit_role_return.csv', index=False)

# ---------- (c) exploration curve ----------
cv = pd.read_csv(OUT + 'role_pnew_by_R.csv')
print("\n=== (c) P(new role) by R ===")
print(cv.to_string(index=False))

fit = cv[(cv['n_moves'] >= 500) & (cv['p_new'] > 0)].copy()
lx, ly = np.log(fit['R']), np.log(fit['p_new'])

def powerfit(x, y):
    bcoef, a = np.polyfit(x, y, 1)
    r2 = 1 - ((y - (a + bcoef * x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return np.exp(a), bcoef, r2

aF, bF, r2F = powerfit(lx, ly)
lo = fit[fit['R'] <= 4]
aL, bL, r2L = powerfit(np.log(lo['R']), np.log(lo['p_new']))
print(f"\nfull-range fit  (R in [{fit['R'].min()},{fit['R'].max()}]): P_new = {aF:.3f} * R^{bF:.3f}, R2={r2F:.4f}")
print(f"low-R fit (R<=4): P_new = {aL:.3f} * R^{bL:.3f}, R2={r2L:.4f}")
cv['pred_lowR_powerlaw'] = aL * cv['R'] ** bL
cv['ratio_obs_over_pred'] = cv['p_new'] / cv['pred_lowR_powerlaw']
print(cv[['R', 'n_moves', 'p_new', 'pred_lowR_powerlaw', 'ratio_obs_over_pred']].to_string(index=False))
cv.to_csv(OUT + 'role_pnew_by_R.csv', index=False)
print("\nindustry benchmark: P_new = 0.933*S^-0.229 (R2 0.999)")
