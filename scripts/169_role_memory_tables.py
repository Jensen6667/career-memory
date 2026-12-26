# -*- coding: utf-8 -*-
"""169: the two role-memory tables of the pack that had no archived fitting script
(2_memory/same_role_premium.csv = 102_role/v2_samerole.csv, and
 2_memory/role_return_audit.csv = 102_role/v3_mirror.csv), rebuilt from the 5% dated extract
following the archived helpers s1-s3 (role_return/).

same-role table. Industry switches with a recorded current role; 500,000 (archived run: 100,000) drawn by a hash of
(person, start, origin, destination); menu = chosen + up to 9 alternatives among the gravity
destinations of the origin (slides/data/gravity_full.csv, seed 0). A candidate is a return when
an earlier job in it, at another employer, ended on or before the current job started; it is a
same-role return when one of those earlier jobs had the worker's current role. Conditional
logits with log distance and log destination size, for all switches, for workers who never
changed role before, and for workers who did (the test). Standard errors from the information
matrix, as in the archived table.

Default OUTPUTS: prints the rebuilt numbers next to the archived ones, writes nothing (the draw
of 100,000 and the alternatives differ from the archived run, so agreement is within sampling
error, not exact). JOB_OUTPUTS_DIR=outputs_clean: writes both tables for the cleaned records;
the role-return rows come from the archived s1-s3 scripts rerun on the cleaned extract."""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import ROOT, OUTPUTS
from utils.blocked import blocked_sets, redraw

import duckdb
import numpy as np
import pandas as pd

import os
CLEAN = OUTPUTS.name != 'outputs'
NSMP = int(os.environ.get('JOB_NSAMPLE', 500000))     # the archived run drew 100,000; more draws steady the same-role estimate
SRC = (OUTPUTS / '95_e4_dated/moves_dated.parquet').as_posix()
con = duckdb.connect()
con.execute("SET threads TO 8")

# ------------------------------------------------------------------ population shares
pop = con.execute(f"""
  WITH m AS (
    SELECT cur_role, sd, nxt_sd, prior,
           len(list_distinct(list_filter(list_append(coalesce(list_transform(prior, lambda x: x.role), []::VARCHAR[]), cur_role),
                                         lambda r: r IS NOT NULL))) AS n_roles
    FROM read_parquet('{SRC}') WHERE j != i
  )
  SELECT count(*) AS n_all, avg((n_roles <= 1)::INT) AS stayer_all,
         sum((cur_role IS NOT NULL AND sd IS NOT NULL AND nxt_sd IS NOT NULL)::INT) AS n_elig,
         avg((n_roles <= 1)::INT) FILTER (cur_role IS NOT NULL AND sd IS NOT NULL AND nxt_sd IS NOT NULL) AS stayer_elig,
         avg((n_roles <= 1 AND coalesce(len(prior), 0) = 0)::INT) FILTER (cur_role IS NOT NULL AND sd IS NOT NULL AND nxt_sd IS NOT NULL) AS stayer_noprior,
         avg((n_roles <= 1 AND coalesce(len(prior), 0) > 0)::INT) FILTER (cur_role IS NOT NULL AND sd IS NOT NULL AND nxt_sd IS NOT NULL) AS stayer_withprior
  FROM m""").df().iloc[0]

# ------------------------------------------------------------------ sample of eligible switches
smp = con.execute(f"""
  SELECT PERSON_ID, i, j, cur_co, cur_role, sd, nxt_sd, prior
  FROM read_parquet('{SRC}')
  WHERE j != i AND cur_role IS NOT NULL AND sd IS NOT NULL AND nxt_sd IS NOT NULL
  ORDER BY hash(PERSON_ID || '|' || CAST(sd AS VARCHAR) || '|' || i || '|' || j) LIMIT {NSMP}""").df()
smp['sd'] = pd.to_datetime(smp.sd).dt.date               # the prior list holds plain dates
gv = pd.read_csv(ROOT / 'slides/data/gravity_full.csv', usecols=['i', 'j', 'flow', 'd_asym'])
gv = gv[(gv.i != gv.j) & (gv.d_asym > 0)]
dest_by_i = {i: s.j.to_numpy() for i, s in gv.groupby('i')}
dmap = {(a, b): d for a, b, d in gv[['i', 'j', 'd_asym']].itertuples(index=False)}
dpop = gv.groupby('j').flow.sum().to_dict()
rng = np.random.RandomState(0)
blk = blocked_sets(smp.PERSON_ID.to_numpy(), smp.nxt_sd.to_numpy(), smp.i.to_numpy())   # empty unless JOB_DROP_BLOCKED=1
rows, meta = [], []
for n, r in enumerate(smp.itertuples()):
    i, j = r.i, r.j
    if i not in dest_by_i or (i, j) not in dmap:
        continue
    pool = dest_by_i[i]; pool = pool[(pool != i) & (pool != j)]
    if len(pool) < 3:
        continue
    alts = redraw(rng.choice(pool, size=min(9, len(pool)), replace=False), pool, blk[n])
    same, diff, last_same_end, roles = set(), set(), {}, set()
    pr = list(r.prior) if isinstance(r.prior, (list, np.ndarray)) else []
    for p in pr:
        if p['role'] is not None:
            roles.add(p['role'])
        if p['co'] != r.cur_co and p['ed'] is not None and p['ed'] <= r.sd:
            if p['role'] == r.cur_role:
                same.add(p['ind'])
                last_same_end[p['ind']] = max(last_same_end.get(p['ind'], p['ed']), p['ed'])
            else:
                diff.add(p['ind'])
    diff -= same
    same -= blk[n]; diff -= blk[n]       # cannot be entered at this date, so not an industry to return to
    changer = len(roles | {r.cur_role}) > 1
    rt = 0
    if j in same:                                         # role round trip: another role started after that spell ended
        rt = int(any(p['role'] is not None and p['role'] != r.cur_role and p['sd'] is not None
                     and p['sd'] >= last_same_end[j] for p in pr))
    meta.append((n, changer, j in same, j in diff, rt))
    for k, ch in [(j, 1)] + [(a, 0) for a in alts]:
        rows.append((n, ch, int(k in same), int(k in diff), np.log(dmap[(i, k)]), np.log(dpop.get(k, 0) + 1), changer))
d = pd.DataFrame(rows, columns=['menu', 'chosen', 'same', 'diff', 'log_dasym', 'log_pop', 'changer'])
meta = pd.DataFrame(meta, columns=['menu', 'changer', 'ch_same', 'ch_diff', 'roundtrip'])
d['ret'] = d.same + d['diff']
print(f'eligible switches {int(pop.n_elig):,}; sampled {len(smp):,}; usable menus {len(meta):,} (changers {int(meta.changer.sum()):,})')


def clogit(df, feats):
    """Conditional logit by Newton steps with step halving; covariance from the information matrix."""
    X = df[feats].to_numpy(float); g = pd.factorize(df.menu)[0]; y = df.chosen.to_numpy() == 1
    st = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])

    def ev(th):
        u = X @ th; u = u - np.maximum.reduceat(u, st)[g]
        e = np.exp(u); den = np.add.reduceat(e, st)
        P = e / den[g]
        XP = np.add.reduceat(P[:, None] * X, st, axis=0)
        return float((u[y] - np.log(den)).sum()), X[y].sum(0) - XP.sum(0), (X * P[:, None]).T @ X - XP.T @ XP

    th = np.zeros(len(feats))
    ll, gr, H = ev(th)
    for _ in range(100):
        step = np.linalg.solve(H, gr); t = 1.0
        while True:
            ll2, gr2, H2 = ev(th + t * step)
            if np.isfinite(ll2) and ll2 >= ll - 1e-10:
                break
            t /= 2
        th = th + t * step; ll, gr, H = ll2, gr2, H2
        if np.abs(t * step).max() < 1e-9:
            break
    return th, np.linalg.inv(H)


out = []
for name, sub, mm in (('all', d, meta), ('stayer', d[~d.changer], meta[~meta.changer]), ('changer', d[d.changer], meta[meta.changer])):
    nm, nr = len(mm), len(sub)
    a = sub[sub.chosen == 0]
    for f, v in (('chosen_return_pct', 100 * (mm.ch_same | mm.ch_diff).mean()), ('chosen_same_pct', 100 * mm.ch_same.mean()),
                 ('chosen_diff_pct', 100 * mm.ch_diff.mean()), ('alt_return_pct', 100 * a.ret.mean()),
                 ('alt_same_pct', 100 * a.same.mean()), ('alt_diff_pct', 100 * a['diff'].mean())):
        out.append({'model': f'desc_{name}', 'feature': f, 'OR': v, 'n_menus': nm, 'n_rows': nr})
    for kind, feats, lab in (('pooled', ['ret', 'log_dasym', 'log_pop'], ['is_return', 'log_dasym', 'log_pop']),
                             ('split', ['same', 'diff', 'log_dasym', 'log_pop'], ['ret_same_role', 'ret_diff_role', 'log_dasym', 'log_pop'])):
        th, V = clogit(sub, feats)
        se = np.sqrt(np.diag(V))
        for l, b, s in zip(lab, th, se):
            out.append({'model': f'{name}_{kind}', 'feature': l, 'beta': b, 'se': s, 'OR': np.exp(b),
                        'OR_lo': np.exp(b - 1.96 * s), 'OR_hi': np.exp(b + 1.96 * s), 'n_menus': nm, 'n_rows': nr})
        if kind == 'split':
            b = th[0] - th[1]; s = np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1])
            out.append({'model': f'{name}_split', 'feature': 'same_minus_diff', 'beta': b, 'se': s, 'OR': np.exp(b),
                        'OR_lo': np.exp(b - 1.96 * s), 'OR_hi': np.exp(b + 1.96 * s), 'n_menus': nm, 'n_rows': nr})
cs = meta[meta.changer & meta.ch_same]
out += [{'model': 'desc_roundtrip', 'feature': 'changer_samerole_return_n', 'OR': len(cs), 'n_rows': len(smp)},
        {'model': 'desc_roundtrip', 'feature': 'roundtrip_share_pct', 'OR': 100 * cs.roundtrip.mean(), 'n_rows': len(cs)},
        {'model': 'desc_population', 'feature': 'share_stayer_all_switches_pct', 'OR': round(100 * pop.stayer_all, 2)},
        {'model': 'desc_population', 'feature': 'share_stayer_eligible_pct', 'OR': round(100 * pop.stayer_elig, 2)},
        {'model': 'desc_population', 'feature': 'share_stayer_noprior_eligible_pct', 'OR': round(100 * pop.stayer_noprior, 2)},
        {'model': 'desc_population', 'feature': 'share_stayer_withprior_eligible_pct', 'OR': round(100 * pop.stayer_withprior, 2)},
        {'model': 'desc_population', 'feature': 'n_switches_all', 'OR': pop.n_all},
        {'model': 'desc_population', 'feature': 'n_eligible', 'OR': pop.n_elig}]
new = pd.DataFrame(out, columns=['model', 'feature', 'beta', 'se', 'OR', 'OR_lo', 'OR_hi', 'n_menus', 'n_rows'])
old = pd.read_csv(ROOT / 'outputs/102_role/v2_samerole.csv')
m = old.merge(new, on=['model', 'feature'], suffixes=('_archived', '_rebuilt'), how='outer')
keep = m[m.feature.isin(['is_return', 'ret_same_role', 'ret_diff_role', 'same_minus_diff', 'chosen_return_pct', 'roundtrip_share_pct', 'log_dasym', 'log_pop', 'alt_return_pct', 'alt_same_pct', 'chosen_same_pct',
                         'share_stayer_all_switches_pct', 'share_stayer_eligible_pct', 'n_switches_all', 'n_eligible'])]
print(keep[['model', 'feature', 'OR_archived', 'OR_lo_archived', 'OR_hi_archived', 'OR_rebuilt', 'OR_lo_rebuilt', 'OR_hi_rebuilt']]
      .to_string(index=False, float_format=lambda v: f'{v:,.2f}'))

if CLEAN:
    new.to_csv(OUTPUTS / '102_role/v2_samerole.csv', index=False)
    # role-return audit: rows that the archived helpers s1-s3 produce, on the cleaned extract
    R = OUTPUTS / '102_role'
    stick = pd.read_csv(R / 'stickiness.csv').iloc[0]
    cr = pd.read_csv(R / 'clogit_role_return.csv').set_index('var')
    nrow, nnull = con.execute(f"SELECT count(*), sum((cur_role IS NULL OR nxt_role IS NULL)::INT) FROM read_parquet('{SRC}')").fetchone()
    sh = con.execute(f"""
      WITH rs AS (
        SELECT nxt_role, list_distinct([x.role FOR x IN prior IF x.role IS NOT NULL AND x.co IS DISTINCT FROM cur_co
                                        AND x.ed IS NOT NULL AND x.ed < sd]) AS gated
        FROM read_parquet('{SRC}') WHERE cur_role IS NOT NULL AND nxt_role IS NOT NULL AND nxt_role != cur_role)
      SELECT count(*), avg((len(gated) > 0)::INT), avg(coalesce(list_contains(gated, nxt_role), FALSE)::INT) FROM rs""").fetchone()
    z = cr.coef['is_role_return_gated'] / cr.se['is_role_return_gated']
    v3 = pd.DataFrame([
        ('vocab', 'n_roles', len(pd.read_csv(R / 'role_vocab.csv')), nrow, 'TITLE_ROLE values in the 5% extract (cleaned records)'),
        ('vocab', 'share_rows_any_null_role', round(nnull / nrow, 4), nrow, 'rows with a missing origin or destination role; dropped from role analyses'),
        ('stickiness', 'p_keep_role_given_ind_switch', round(stick.p_keep_role_given_ind_switch, 4), int(stick.n_ind_switch), 'both roles recorded; industry switch'),
        ('stickiness', 'p_keep_ind_given_role_switch', round(stick.p_keep_ind_given_role_switch, 4), int(stick.n_role_switch), 'both roles recorded; role change'),
        ('clogit', 'OR_is_role_return_gated', round(cr.OR['is_role_return_gated'], 3), 100000,
         f"full menus 23 alts; 95% CI {cr.OR_lo95['is_role_return_gated']:.3f}-{cr.OR_hi95['is_role_return_gated']:.3f}; z={z:.1f}"),
        ('clogit', 'beta_log_role_popularity', round(cr.coef['log_role_popularity'], 4), 100000, f"se {cr.se['log_role_popularity']:.4f}"),
        ('clogit', 'share_chosen_is_gated_return', round(sh[2], 4), sh[0], 'over all role changes'),
        ('clogit', 'share_any_gated_prior_role', round(sh[1], 4), sh[0], 'worker has at least one earlier role with a verified exit'),
    ], columns=['block', 'metric', 'value', 'n', 'notes'])
    v3.to_csv(R / 'v3_mirror.csv', index=False)
    print(v3.to_string(index=False))
    print('\nwritten ->', R)
