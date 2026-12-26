# -*- coding: utf-8 -*-
"""128: the preference controls (run-aware later-entry taste flag, education
affinity) fitted with and without boomerang moves (destination employer appears in
the person's earlier spells), so that they are on the same footing as the 126
no-boomerang return estimate. Menus are built on a 500k move sample; the boomerang
flag is added per menu.
Outputs: outputs/128_controls_noboom/results.csv + console."""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import OUTPUTS
from utils.clogit import clogit
from utils.blocked import blocked_sets, redraw

import numpy as np
import pandas as pd

OUT = OUTPUTS / '128_controls_noboom'
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.RandomState(16)

print('loading...')
mv = pd.read_parquet(OUTPUTS / '107_canonical/moves20.parquet')
dist = pd.read_csv(OUTPUTS / '106_dist_fix/dist_fixed.csv')[['i', 'j', 'd_asym_new']]
inds = sorted(set(dist.i) | set(dist.j))
ix = {k: c for c, k in enumerate(inds)}
NI = len(inds)
D = np.full((NI, NI), dist.d_asym_new.median())
for r in dist.itertuples():
    D[ix[r.i], ix[r.j]] = r.d_asym_new
pm = pd.read_parquet(OUTPUTS / '114_gates/person_major20.parquet')
n_mv = len(mv)
mv = mv.merge(pm, on='PERSON_ID', how='left')
assert len(mv) == n_mv
blk = blocked_sets(mv.PERSON_ID.to_numpy(), mv.nxt_sd.to_numpy(), mv.i.to_numpy())   # empty unless JOB_DROP_BLOCKED=1

print('edu PMI table (pre-2020)...')
tr20 = mv[(mv.yr < 2020) & mv.major.notna() & mv.j.isin(ix)]
cnt = tr20.groupby(['major', 'j']).size().rename('n').reset_index()
tot = cnt.groupby('major').n.sum()
majors = sorted(tot[tot >= 200].index)
mxx = {m: c for c, m in enumerate(majors)}
Ecnt = np.zeros((len(majors), NI))
for r in cnt.itertuples():
    if r.major in mxx:
        Ecnt[mxx[r.major], ix[r.j]] = r.n
pk = Ecnt.sum(axis=0) + 1
pk = pk / pk.sum()
pkm = (Ecnt + 1) / (Ecnt.sum(axis=1, keepdims=True) + NI)
PMI = np.log(pkm) - np.log(pk)[None, :]
PMI_z = (PMI - PMI.mean()) / PMI.std()

sample = mv.sample(500000, random_state=1)
spers = set(sample.PERSON_ID)
print('run-aware max-run-start map (121)...')
ru = pd.read_parquet(OUTPUTS / '121_b2v3/person_ind_runs.parquet',
                     columns=['PERSON_ID', 'ind', 'run_start'])
ru = ru[ru.PERSON_ID.isin(spers)]
ru['run_start'] = pd.to_datetime(ru.run_start)
mx3 = {}
for (pid, ind), sd in ru.groupby(['PERSON_ID', 'ind'], sort=False).run_start.max().items():
    mx3.setdefault(pid, {})[ind] = sd
del ru

print('prior features on sample (+ boomerang flag)...')
allinds_l, gated_l, boom_l, lastend_l, recent_l = {}, {}, {}, {}, {}
for r in sample.itertuples():
    ai, g, bm, lastend = set(), set(), False, {}
    for p in (r.prior if r.prior is not None else []):
        ai.add(p['ind'])
        if p['co'] != r.cur_co and p['ed'] is not None and p['ed'] <= r.nxt_sd:
            g.add(p['ind'])
            if p['ind'] not in lastend or p['ed'] > lastend[p['ind']]:
                lastend[p['ind']] = p['ed']
        if p['co'] == r.nxt_co:
            bm = True
    for k in blk[r.Index]:               # cannot be entered at this date, so not an industry to return to
        g.discard(k); lastend.pop(k, None)
    allinds_l[r.Index] = ai; gated_l[r.Index] = g; boom_l[r.Index] = bm
    lastend_l[r.Index] = lastend
    # most recently departed among feasible destinations (origin excluded)
    feas = {k: v for k, v in lastend.items() if k != r.i}
    recent_l[r.Index] = max(feas, key=feas.get) if feas else None

print('menus...')
flows = mv.groupby(['i', 'j']).size().rename('F').reset_index()
dest_by_i = {i: s.j.to_numpy() for i, s in flows.groupby('i')}
dest_pop = flows.groupby('j').F.sum().to_dict()
dmap = {(r.i, r.j): D[ix[r.i], ix[r.j]] for r in flows.itertuples() if r.i in ix and r.j in ix}
rows = []
for r in sample.itertuples():
    i, j = r.i, r.j
    if i not in dest_by_i or (i, j) not in dmap:
        continue
    pool = dest_by_i[i]
    pool = pool[(pool != i) & (pool != j)]
    if len(pool) < 3:
        continue
    alts = redraw(rng.choice(pool, size=min(9, len(pool)), replace=False), pool, blk[r.Index])
    ai, g = allinds_l[r.Index], gated_l[r.Index]
    lastend, recent = lastend_l[r.Index], recent_l[r.Index]
    p3 = mx3.get(r.PERSON_ID, {})
    t = pd.Timestamp(r.nxt_sd)
    me = mxx.get(r.major) if pd.notna(r.major) else None
    for k, ch in [(j, 1)] + [(a, 0) for a in alts]:
        d = dmap.get((i, k))
        if d is None:
            continue
        novel = k not in ai
        fut3 = 1 if (novel and k in p3 and p3[k] > t) else 0
        ya = (r.nxt_sd - lastend[k]).days / 365.25 if k in lastend else np.nan
        rows.append((r.Index, r.PERSON_ID, ch, 1 if k in g else 0, 1 if k in ai else 0,
                     np.log(max(d, 1e-6)), np.log(dest_pop.get(k, 1) + 1), fut3,
                     PMI_z[me, ix[k]] if me is not None else 0.0,
                     1 if me is not None else 0, boom_l[r.Index],
                     ya, 1 if k == recent else 0))
men = pd.DataFrame(rows, columns=['menu', 'person', 'chosen', 'ret_g', 'ret_u', 'ld', 'lpop',
                                  'fut3', 'edu', 'has_major', 'boom', 'years_away', 'is_recent'])
men['ld_c'] = men.ld - men.ld.mean()
# 108/126's decay and recency splits on this second menu sample
men['b_0_2'] = ((men.years_away >= 0) & (men.years_away < 2)).astype(int) * men.ret_g
men['b_2_5'] = ((men.years_away >= 2) & (men.years_away < 5)).astype(int) * men.ret_g
men['b_5_10'] = ((men.years_away >= 5) & (men.years_away < 10)).astype(int) * men.ret_g
men['b_10p'] = (men.years_away >= 10).astype(int) * men.ret_g
men['ret_recent'] = men.ret_g * men.is_recent
men['ret_older'] = men.ret_g * (1 - men.is_recent)
print('menus:', men.menu.nunique(), '| boomerang menus:', men[men.boom].menu.nunique())

res = []
def report(tag, feats, df):
    th, se = clogit(df, feats)
    for f, b, s in zip(feats, th, se):
        res.append({'model': tag, 'feat': f, 'coef': b, 'se': s, 'OR': np.exp(b),
                    'ci_lo': np.exp(b - 1.96 * s), 'ci_hi': np.exp(b + 1.96 * s),
                    'menus': df.menu.nunique()})
    show = '  '.join(f'{f}={np.exp(b):.2f}' for f, b in zip(feats, th) if f not in ('ld_c', 'lpop'))
    print(f'{tag:30s} {show}  menus={df.menu.nunique()}')

for sample_tag, df in [('all', men), ('excl_boom', men[~men.boom])]:
    print(f'\n=== {sample_tag} ===')
    report(f'{sample_tag}/canonical_ref', ['ret_u', 'ld_c', 'lpop'], df)
    report(f'{sample_tag}/taste_runaware', ['ret_u', 'fut3', 'ld_c', 'lpop'], df)
    report(f'{sample_tag}/gated_ref', ['ret_g', 'ld_c', 'lpop'], df)
    report(f'{sample_tag}/decay_bands', ['b_0_2', 'b_2_5', 'b_5_10', 'b_10p', 'ld_c', 'lpop'], df)
    report(f'{sample_tag}/recency', ['ret_recent', 'ret_older', 'ld_c', 'lpop'], df)
    report(f'{sample_tag}/taste_runaware_gated', ['ret_g', 'fut3', 'ld_c', 'lpop'], df)
    hm = df[df.has_major == 1]
    report(f'{sample_tag}/gated_ref_hm', ['ret_g', 'ld_c', 'lpop'], hm)
    report(f'{sample_tag}/edu_gate', ['ret_g', 'edu', 'ld_c', 'lpop'], hm)
pd.DataFrame(res).to_csv(OUT / 'results.csv', index=False)
print('DONE -> outputs/128_controls_noboom/')
