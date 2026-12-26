# -*- coding: utf-8 -*-
"""120: sequence replay with and without the education term.
Replays the same 120k-person universe twice, sharing per-person RNG:
  base: industry explore utility alpha*lnN - beta*d
  edu : industry explore utility alpha*lnN - beta*d + delta*PMI(m,j), PMI term
        dropped for persons without a recorded major.
Role layer v3 (stage-dependent ladder) on both paths. Scores, per variant:
industry fresh-share curve MAE, S(N) MAE, flows log-corr, role R(N) and
role-wage-path MAE. PMI trained on pre-2020 moves20 (20%) + person_major20.
Outputs: outputs/120_replay_edu/curves.csv + console."""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import OUTPUTS, ROOT

import numpy as np
import pandas as pd

# optional 5th argument = person-sampling seed; a non-default
#   seed writes to 120_replay_edu_seed<N> so the canonical run (seed 7) is untouched
SEED = int(sys.argv[5]) if len(sys.argv) >= 6 else 7
OUT = OUTPUTS / ('120_replay_edu' if SEED == 7 else f'120_replay_edu_seed{SEED}')
OUT.mkdir(parents=True, exist_ok=True)
print(f'person-sampling seed {SEED} -> {OUT.name}')
# exploration law estimated with full-history S (125); override with
#   python scripts/120_replay_edu.py <rho> <gamma>
RHO, GAM = (float(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) >= 3 else (0.959, 0.252)
# recency weight: 126 refit with the origin excluded from the candidate count (108
# counted it); override with a 3rd argument
W_IND = float(sys.argv[3]) if len(sys.argv) >= 4 else 2.18
print(f'exploration law: rho={RHO} gamma={GAM}  recency w={W_IND}')
# JOB_REPLAY_PARAMS (JSON) replaces the remaining fixed parameters, e.g. for the cleaned records:
#   {"base": [alpha, beta, 0], "edu": [alpha, beta, delta], "keep": .., "rho_r": .., "gam_r": .., "eta": [e1, e2, e3]}
import json as _json, os as _os
_P = _json.loads(_os.environ.get('JOB_REPLAY_PARAMS', '{}'))
AB = {'base': tuple(_P.get('base', (1.02, 14.6, 0.0))), 'edu': tuple(_P.get('edu', (1.13, 11.1, 1.02)))}
KEEP, RHO_R, GAM_R = _P.get('keep', 0.350), _P.get('rho_r', 1.035), _P.get('gam_r', 0.528)
ETA = tuple(_P.get('eta', (-0.229, 0.673, 1.021)))
# role recency weight: 129 refit with the current role excluded (109 included it);
# override with a 4th argument
W_ROLE = float(sys.argv[4]) if len(sys.argv) >= 5 else 1.714
print(f'role recency w_r={W_ROLE}')
def eta_of(stage):   # 127 (all pre-2020 moves, pre-2020 hierarchy score)
    return ETA[0] if stage <= 2 else (ETA[1] if stage <= 5 else ETA[2])
MAXK = 12
NPERS = 120000
MIN_MAJOR_N = 200

print('loading moves...')
mv = pd.read_parquet(OUTPUTS / '95_e4_dated/moves_dated.parquet')
mv = mv[(mv.j != mv.i) & mv.nxt_sd.notna()].copy()
mv['yr'] = pd.to_datetime(mv.nxt_sd).dt.year
mv = mv[(mv.yr >= 2008) & (mv.yr <= 2024)]
cnt = mv.groupby('PERSON_ID').size()
rng = np.random.RandomState(SEED)
keep_pers = rng.choice(cnt[cnt >= 1].index, size=NPERS, replace=False)
mv = mv[mv.PERSON_ID.isin(set(keep_pers))].sort_values(['PERSON_ID', 'nxt_sd'])
print('persons:', len(keep_pers), 'switches:', len(mv))

dist = pd.read_csv(OUTPUTS / '106_dist_fix/dist_fixed.csv')[['i', 'j', 'd_asym_new']]
inds = sorted(set(dist.i) | set(dist.j))
ix = {k: c for c, k in enumerate(inds)}
NI = len(inds)
D = np.full((NI, NI), dist.d_asym_new.median())
for r in dist.itertuples():
    D[ix[r.i], ix[r.j]] = r.d_asym_new
sizes = mv.groupby('j').size().reindex(inds).fillna(1).to_numpy(float)
lnN = np.log(sizes)

print('PMI table (pre-2020 moves20 x person_major20)...')
m20 = pd.read_parquet(OUTPUTS / '107_canonical/moves20.parquet', columns=['PERSON_ID', 'j', 'yr'])
m20 = m20[m20.yr < 2020]
pm20 = pd.read_parquet(OUTPUTS / '114_gates/person_major20.parquet')
m20 = m20.merge(pm20, on='PERSON_ID', how='inner')
m20 = m20[m20.j.isin(ix)]
cm = m20.groupby('major').size()
majors_ok = set(cm[cm >= MIN_MAJOR_N].index)
print('modeled majors:', len(majors_ok))
base_cnt = m20.groupby('j').size().reindex(inds).fillna(0).to_numpy(float)
logP = np.log((base_cnt + 1) / (base_cnt.sum() + NI))
PMI = {}
for m_, sub in m20[m20.major.isin(majors_ok)].groupby('major'):
    c = sub.groupby('j').size().reindex(inds).fillna(0).to_numpy(float)
    PMI[m_] = np.log((c + 1) / (c.sum() + NI)) - logP
del m20

pmaj = pd.read_parquet(ROOT / 'slides/data/person_major.parquet')
pmaj = dict(zip(pmaj.PERSON_ID, pmaj.major))

v4 = pd.read_csv(OUTPUTS / '102_role/v4_hierarchy.csv')
# hierarchy score from pre-2020 flows (127), the one the stage coefficients were fitted with
p127 = pd.read_csv(OUTPUTS / '127_role_ladder_v2/potential.csv')
s_pot = dict(zip(p127.role, p127.potential_pre2020)); s_pot['unemployed'] = 0.0
rwage = dict(zip(v4.role, np.log(v4.wage_proxy)))
roles = sorted(set(mv.nxt_role.dropna()) | set(mv.cur_role.dropna()))
rx = {k: c for c, k in enumerate(roles)}
NR = len(roles)
S_vec = np.nan_to_num(np.array([s_pot.get(r, 0.0) for r in roles]))
LWR = np.array([rwage.get(r, np.nan) for r in roles])
LWR = np.where(np.isnan(LWR), np.nanmean(LWR), LWR)
RO = np.ones((NI, NR))
for (jj, rr), c in mv[mv.nxt_role.notna()].groupby(['j', 'nxt_role']).size().items():
    if jj in ix:
        RO[ix[jj], rx[rr]] += c
lnRO = np.log(RO)

V = ('base', 'edu')
acc = {k: dict(n=0, real_fresh=0.0, real_S=0.0, real_R=0.0, real_rw=0.0,
               nm_fresh=0.0, nm_S=0.0, role_obs=0,
               **{f'{v}_{m}': 0.0 for v in V for m in ('fresh', 'S', 'R', 'Rm', 'rw')})
       for k in range(1, MAXK + 1)}
# *_Rm: simulated role set grown only at steps where the observed next role is recorded,
# so that missing role labels affect the observed and simulated breadth alike
flow_real = {}
flow_sim = {v: {} for v in V}

def sim_ind(cur, held, order, pmi_vec, alpha, beta, delta, prng):
    S = len(held)
    if prng.rand() < min(1.0, RHO * S ** (-GAM)) or not [x for x in order if x != cur]:
        u = alpha * lnN - beta * D[cur]
        if pmi_vec is not None and delta > 0:
            u = u + delta * pmi_vec
        mask = np.ones(NI, bool)
        mask[list(held)] = False
        if not mask.any():
            mask[:] = True; mask[cur] = False
        w = np.exp(u - u[mask].max()); w[~mask] = 0
        return int(prng.choice(NI, p=w / w.sum())), True
    # return: most recently departed with prob w/(w+k-1), else uniform over the older ones
    cands = [x for x in order if x != cur]
    k = len(cands)
    if k == 1 or prng.rand() < W_IND / (W_IND + k - 1):
        return cands[-1], False
    return cands[prng.randint(k - 1)], False

def role_v3(cur_r, held_r, order_r, jnew, stage, prng):
    if cur_r is not None and prng.rand() < KEEP:
        return cur_r
    R = max(len(held_r) + (1 if cur_r is not None and cur_r not in held_r else 0), 1)
    if prng.rand() < min(1.0, RHO_R * R ** (-GAM_R)):
        mask = np.ones(NR, bool)
        for x in held_r:
            mask[x] = False
        if cur_r is not None:
            mask[cur_r] = False
        if not mask.any():
            mask[:] = True
        u = lnRO[jnew] + eta_of(stage) * S_vec
        u = np.where(mask, u, -np.inf)
        w = np.exp(u - u[mask].max()); w[~mask] = 0
        return int(prng.choice(NR, p=w / w.sum()))
    cands = [x for x in order_r if x != cur_r]
    if not cands:
        u = lnRO[jnew] + eta_of(stage) * S_vec
        if cur_r is not None:
            u[cur_r] = -np.inf
        w = np.exp(u - u[u > -np.inf].max()); w[u == -np.inf] = 0
        return int(prng.choice(NR, p=w / w.sum()))
    k = len(cands)
    if k == 1 or prng.rand() < W_ROLE / (W_ROLE + k - 1):
        return cands[-1]
    return cands[prng.randint(k - 1)]

print('replaying...')
for pid, sub in mv.groupby('PERSON_ID', sort=False):
    rows = list(sub.itertuples())
    r0 = rows[0]
    if r0.i not in ix:
        continue
    prng = np.random.RandomState(hash(pid) % (2**31))
    mj = pmaj.get(pid)
    pmi_vec = PMI.get(mj) if mj is not None else None
    prior = r0.prior if r0.prior is not None else []
    init_held, init_last, init_roles, init_rl = set(), {}, set(), {}
    for p in prior:
        if p['ind'] in ix:
            init_held.add(ix[p['ind']])
            if p['ed'] is not None and (ix[p['ind']] not in init_last or p['ed'] > init_last[ix[p['ind']]]):
                init_last[ix[p['ind']]] = p['ed']   # latest exit per industry
        if p['role'] is not None and p['role'] in rx:
            init_roles.add(rx[p['role']])
            if p['ed'] is not None:
                init_rl[rx[p['role']]] = p['ed']
    cur0 = ix[r0.i]
    init_held.add(cur0)
    order0 = [k for k, _ in sorted(init_last.items(), key=lambda t: t[1])]
    order_r0 = [k for k, _ in sorted(init_rl.items(), key=lambda t: t[1])]
    cur_r0 = rx.get(r0.cur_role) if pd.notna(r0.cur_role) else None
    stage0 = len(prior)

    held_real = set(init_held)
    real_roles = set(init_roles)
    real_prev = cur_r0
    rw_real = 0.0
    st = {}
    for v in V:
        st[v] = dict(cur=cur0, held=set(init_held), order=list(order0),
                     roles=set(init_roles), roles_m=set(init_roles), r=cur_r0,
                     order_r=list(order_r0), rw=0.0, S=len(init_held))
    nm_cur, nm_held = cur0, set(init_held)
    for k, row in enumerate(rows[:MAXK], start=1):
        if row.j not in ix:
            break
        a = acc[k]
        a['n'] += 1
        jr = ix[row.j]
        a['real_fresh'] += (jr not in held_real)
        held_real.add(jr)
        a['real_S'] += len(held_real)
        flow_real[(st['base']['cur'], jr)] = flow_real.get((st['base']['cur'], jr), 0) + 1
        role_obs = bool(pd.notna(row.nxt_role) and row.nxt_role in rx)
        a['role_obs'] += role_obs
        if role_obs:
            nr = rx[row.nxt_role]
            real_roles.add(nr)
            if real_prev is not None:
                rw_real += LWR[nr] - LWR[real_prev]
            real_prev = nr
        a['real_R'] += len(real_roles)
        a['real_rw'] += rw_real
        # stage of the move being generated = earlier jobs before its origin: stage0 at k=1
        stage_k = stage0 + k - 1
        for v in V:
            z = st[v]
            alpha, beta, delta = AB[v]
            s_new, fresh = sim_ind(z['cur'], z['held'], z['order'], pmi_vec, alpha, beta, delta, prng)
            a[f'{v}_fresh'] += fresh
            z['held'].add(s_new)
            if z['cur'] in z['order']:
                z['order'].remove(z['cur'])
            z['order'].append(z['cur'])
            flow_sim[v][(z['cur'], s_new)] = flow_sim[v].get((z['cur'], s_new), 0) + 1
            nr_ = role_v3(z['r'], z['roles'], z['order_r'], s_new, stage_k, prng)
            if z['r'] is not None:
                z['rw'] += LWR[nr_] - LWR[z['r']]
                if z['r'] in z['order_r']:
                    z['order_r'].remove(z['r'])
                z['order_r'].append(z['r'])
            z['roles'].add(nr_); z['r'] = nr_
            if role_obs:
                z['roles_m'].add(nr_)
            z['cur'] = s_new
            a[f'{v}_S'] += len(z['held'])
            a[f'{v}_R'] += len(z['roles'])
            a[f'{v}_Rm'] += len(z['roles_m'])
            a[f'{v}_rw'] += z['rw']
        # memoryless baseline: gravity kernel only, behavior blind to history
        u = AB['base'][0] * lnN - AB['base'][1] * D[nm_cur]
        u[nm_cur] = -np.inf
        w = np.exp(u - u[u > -np.inf].max()); w[u == -np.inf] = 0
        nm_new = int(prng.choice(NI, p=w / w.sum()))
        a['nm_fresh'] += (nm_new not in nm_held)
        nm_held.add(nm_new)
        a['nm_S'] += len(nm_held)
        nm_cur = nm_new

rows_out = []
for k in range(1, MAXK + 1):
    a = acc[k]
    if a['n'] < 500:
        break
    n = a['n']
    rec = {'k': k, 'n': n}
    for base in ('real', 'base', 'edu'):
        for m in ('fresh', 'S', 'R', 'rw'):
            rec[f'{base}_{m}'] = a[f'{base}_{m}'] / n
    for v in V:
        rec[f'{v}_Rm'] = a[f'{v}_Rm'] / n
    rec['role_obs_share'] = a['role_obs'] / n
    rec['nm_fresh'] = a['nm_fresh'] / n
    rec['nm_S'] = a['nm_S'] / n
    rows_out.append(rec)
cv = pd.DataFrame(rows_out)
cv.to_csv(OUT / 'curves.csv', index=False)

def logcorr(fr, fs):
    keys = [k for k in fr if k in fs]
    x = np.log([fr[k] for k in keys]); y = np.log([fs[k] for k in keys])
    return float(np.corrcoef(x, y)[0, 1])

print('\n=== industry kernel: base vs edu (role layer v3 on both) ===')
print(f"{'':8s}{'fresh MAE':>10s}{'S(N) MAE':>10s}{'flow corr':>10s}{'R(N) MAE':>10s}{'rw MAE':>10s}")
for v in V:
    mf = float((cv[f'{v}_fresh'] - cv.real_fresh).abs().mean())
    mS = float((cv[f'{v}_S'] - cv.real_S).abs().mean())
    mR = float((cv[f'{v}_R'] - cv.real_R).abs().mean())
    mRm = float((cv[f'{v}_Rm'] - cv.real_R).abs().mean())
    mw = float((cv[f'{v}_rw'] - cv.real_rw).abs().mean())
    fc = logcorr(flow_real, flow_sim[v])
    print(f'{v:8s}{mf:10.3f}{mS:10.2f}{fc:10.3f}{mR:10.2f}{mw:10.3f}   R(N) MAE with label mask: {mRm:.2f}')
print(f'share of replayed steps with a recorded next role: {cv.role_obs_share.mean():.3f}')
mf = float((cv.nm_fresh - cv.real_fresh).abs().mean())
mS = float((cv.nm_S - cv.real_S).abs().mean())
print(f'{"nomem":8s}{mf:10.3f}{mS:10.2f}{"-":>10s}{"-":>10s}{"-":>10s}')
print()
print(cv.round(3).to_string(index=False))
