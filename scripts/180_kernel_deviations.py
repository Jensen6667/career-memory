# -*- coding: utf-8 -*-
"""180: where the two-parameter kernel misses the free estimates of 179.

179 compares the kernel  kappa * ((1 + T) / (1 + tau)) ** zeta  with odds ratios estimated freely on an 11 x 11 grid
of months away (tau) x months spent (T). This script looks at three departures, on the choice sets of 147 (same
switches, controls and errors as 150/177/179):
  1. the first five months after leaving, for industries held for 2-10 years;
  2. industries held for under five months;
  3. the exponent with and without returns to a former employer.

What is added to the choice sets
  - how the stay the worker is leaving (the origin stay) ended: at a recorded date, cut by the start of the new job
    (the two overlap on record), or without an end date                    [145: ek = rec / trunc / open]
  - the same for the last stay in each earlier industry
  - the job title of each stay, from the job-record table (data/interim/01_experience_us), matched on worker,
    industry and start date. Not every stay finds its title; the share that does is printed.
  Kinds of stay by title: internship; student job or seasonal / temporary job; other.

Options that cannot be a return. 145 merges a job into an earlier stay in the same industry when it starts no later
than one month after the latest end among the earlier records there (a year-only end counts as December). An
industry offered at a switch that starts within that window is part of the earlier stay and never a return. Seen
from the choice sets these are industries left 0-1 months ago and year-only ends followed by a new job by the next
January; but a stay that a later job cut short goes on in the records, and the end that counts is then the recorded
one, which the choice sets do not carry. That end is rebuilt for every held option from the job records
(outputs/181_blocked_options/option_ue.parquet); the script checks that none of these options is chosen.

Samples
  all  as in the paper
  A    the options that cannot be a return as seen from the choice sets taken out of their choice sets
  E    every option that cannot be a return taken out of its choice set
  EB   E, and only switches whose origin stay has a recorded end before the new job starts
  EC   E, and industries held once as an intern, student or seasonal worker given one coefficient of their own
  EBC  EB and EC
For each sample the kernel is refitted (prefactor, exponent; separate exponents for T and tau and their difference),
with and without returns to a former employer, and the 11 x 11 grid is estimated again and compared with the
refitted kernel.

Outputs (outputs/180_kernel_deviations/):
  kernel_refits.csv             kernel parameters by sample, with and without returns to a former employer
  grids.csv                     the 11 x 11 grid in each sample, next to the kernel refitted on that sample
  grid_summary.csv              per sample: gaps over cells with 200+ returns, the first column, the short-stay row
  gap_by_margin.csv             per sample: mean gap by months spent and by months away (weighted by returns)
  first_months.csv              odds ratio month by month after leaving, by class of months spent and origin end
  by_origin_end.csv             odds ratio by how the origin stay ended, months away and class of months spent
  short_stays_by_kind.csv       single stays under 12 months: odds ratio by kind of stay and months away
  former_employer_share.csv     share of chosen returns that go to a former employer, by cell and by margin
  composition.csv               what the options are made of, by months away and by months spent
  blocked_options.csv           options that cannot be a return, by how the last stay there ended and months away
  kernel_deviations.png         a quick look (not a figure for the paper)"""
import os
import sys
import time
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import OUTPUTS, INTERIM
from utils.clogit import clogit
from utils.clogit_cells import fit_grid

import duckdb
import numpy as np
import pandas as pd

SRC = Path(os.environ.get('JOB_KERNEL_OUT', OUTPUTS / '147_kernel_empirical'))
SP = Path(os.environ.get('JOB_SPELL_DIR', OUTPUTS / '145_spells'))
REC = Path(os.environ.get('JOB_RECORDS', INTERIM / '01_experience_us/experience_us.parquet'))
P150 = OUTPUTS / '150_kernel_one_exponent'
P179 = OUTPUTS / '179_kernel_grid_sqrt2'
P181 = OUTPUTS / '181_blocked_options'
OUT = OUTPUTS / '180_kernel_deviations'
OUT.mkdir(parents=True, exist_ok=True)
EM = np.array([0, 5, 12, 22, 36, 56, 84, 124, 180, 259, 372, np.inf])          # months, as in 179
LAB = ['0-5', '5-12', '12-22', '22-36', '36-56', '56-84', '84-124', '124-180', '180-259', '259-372', '372+']
CE = np.array([0, 5, 22, 56, 124, np.inf]); CL = ['<5', '5-21', '22-55', '56-123', '124+']     # classes of months spent
TE = np.array([0, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16, 19, 22, 29, 36, np.inf])                   # months away, fine
TL = ['0-1', '2', '3', '4', '5', '6', '7-8', '9-10', '11-12', '13-15', '16-18', '19-21', '22-28', '29-35', '36+']
MIN_RET = 200
FIT_COLS = ['menu', 'person', 'chosen', 'ret', 'ld_c', 'lpop']
# The paper's choice sets leave out the industries a switch could not be recorded as entering
# (182; utils/blocked.py). Run under JOB_OUTPUTS_DIR=outputs_feasible JOB_DROP_BLOCKED=1 (183_feasible_pipeline.sh one
# 180_kernel_deviations), the script reads those choice sets, and the samples are
#   all (as in the paper) | B (origin stay with a recorded end) | C (interns, students, seasonal set aside) | BC
FEAS = os.environ.get('JOB_DROP_BLOCKED') == '1'
T00 = time.time()
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 300)


def say(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ choice sets
men = pd.read_parquet(SRC / 'menus.parquet', columns=['menu', 'person', 'k', 'chosen', 'ret', 'ld_c', 'lpop', 'years_away', 'years_spent', 'fe', 'n_sp', 'ek'])
men['person'] = pd.factorize(men.person.to_numpy())[0]
has = men.ret.to_numpy() == 1
hidx = np.flatnonzero(has)
tau = np.where(has, men.years_away.to_numpy(), 0.0); T = np.where(has, men.years_spent.to_numpy(), 0.0)
men['x'] = np.where(has, np.log1p(T) - np.log1p(tau), 0.0)
men['lnT'] = np.where(has, np.log1p(T), 0.0); men['lntau'] = np.where(has, np.log1p(tau), 0.0)
men['ret'] = men.ret.astype(float)
NM = int(men.menu.max()) + 1
assert men.menu.nunique() == NM
par = pd.read_csv(P150 / 'params.csv'); par = par[par.model == 'ratio'].set_index('param').coef
A0, D0 = float(par['ret']), float(par['x'])
h = pd.DataFrame({'row': hidx, 'chosen': men.chosen.to_numpy()[hidx].astype(int), 'fe': men.fe.to_numpy()[hidx].astype(bool), 'n_sp': men.n_sp.to_numpy()[hidx],
                  'x': men.x.to_numpy()[hidx], 'tau_m': np.round(tau[hidx] * 12).astype(int), 'T_m': np.round(T[hidx] * 12).astype(int)})
h['fe_ch'] = h.fe & (h.chosen == 1)
h['tb'] = np.searchsorted(EM, h.tau_m, side='right') - 1; h['Tb'] = np.searchsorted(EM, h.T_m, side='right') - 1
h['Tc'] = np.searchsorted(CE, h.T_m, side='right') - 1; h['tf'] = np.searchsorted(TE, h.tau_m, side='right') - 1
say(f'switches {NM:,}  held options {len(h):,}  chosen returns {int(h.chosen.sum()):,}  kernel of the paper: kappa {np.exp(A0):.3f}, zeta {D0:.4f}')

# ------------------------------------------------------------------ features of the stays (DuckDB)
HELD = OUT / '_held.parquet'
pd.DataFrame({'row': hidx, 'menu': men.menu.to_numpy()[hidx], 'k': men.k.to_numpy()[hidx]}).to_parquet(HELD)
ek_menus = men.ek.to_numpy(dtype=object)[hidx]
men.drop(columns=['k', 'ek', 'years_away', 'years_spent', 'n_sp'], inplace=True)
con = duckdb.connect()
con.sql(f"SET threads = {min(8, os.cpu_count() or 4)}")
con.sql("SET memory_limit = '20GB'")
con.sql(f"CREATE TABLE sw AS SELECT file_row_number AS menu, * EXCLUDE (file_row_number) FROM read_parquet('{(SP / 'switch20.parquet').as_posix()}', file_row_number = true)")
n, same = con.sql(f"""SELECT count(*), sum(CASE WHEN m.person = s.PERSON_ID AND m.yr = s.yr THEN 1 ELSE 0 END)
FROM (SELECT DISTINCT menu, person, yr FROM read_parquet('{(SRC / 'menus.parquet').as_posix()}')) m JOIN sw s USING (menu)""").fetchone()
assert n == same == NM, 'the choice sets do not line up with the rows of switch20.parquet'
con.sql("CREATE TABLE ml AS SELECT menu, PERSON_ID, sd AS o_sd, ed AS o_ed, ek AS o_ek, nxt_sd FROM sw")
con.sql("""CREATE TABLE pl AS
SELECT menu, PERSON_ID, idx AS p_idx, p.ind AS ind, p.sd AS sd, p.ed AS ed, p.ek AS ek, p.ed_m AS ed_m
FROM (SELECT menu, PERSON_ID, unnest(prior) AS p, generate_subscripts(prior, 1) AS idx FROM sw WHERE prior IS NOT NULL)""")
# job records of the sampled workers (same filters as 145), for the titles
con.sql(f"""CREATE TABLE rl AS
SELECT e.PERSON_ID, e.COMPANY_INDUSTRY AS ind, lower(e.TITLE_NAME) AS title,
       make_date(left(e.START_DATE, 4)::INT, CASE WHEN length(e.START_DATE) >= 7 THEN substr(e.START_DATE, 6, 2)::INT ELSE 1 END, 1) AS sd
FROM read_parquet('{REC.as_posix()}') e SEMI JOIN (SELECT DISTINCT PERSON_ID FROM sw) p ON e.PERSON_ID = p.PERSON_ID
WHERE e.START_DATE IS NOT NULL AND length(e.START_DATE) >= 4 AND e.COMPANY_INDUSTRY IS NOT NULL AND e.COMPANY_ID IS NOT NULL""")
con.sql("""CREATE TABLE rt AS
SELECT PERSON_ID, ind, sd, min(title) AS title,
  bool_or(regexp_matches(title, '(^|[^a-z])(intern|interns|internship|co-?op|extern|externship|trainee|apprentice|apprenticeship|summer associate|summer analyst|summer clerk|practicum|student teacher)([^a-z]|$)')) AS f_intern,
  bool_or(regexp_matches(title, '(^|[^a-z])(student|undergraduate|graduate assistant|teaching assistant|research assistant|graduate research|graduate teaching|resident assistant|resident advisor|work[- ]study|tutor|fellow)([^a-z]|$)')) AS f_student,
  bool_or(regexp_matches(title, '(^|[^a-z])(seasonal|summer|temp|temporary|holiday|camp counselor|lifeguard|contract|contractor|freelance|freelancer|volunteer|part[- ]time|campaign|election)([^a-z]|$)')) AS f_temp
FROM rl WHERE title IS NOT NULL GROUP BY 1, 2, 3""")
con.sql("""CREATE TABLE ho AS
WITH a AS (
  SELECT p.menu, p.ind AS k, count(*) AS n_st,
         arg_max(struct_pack(sd := p.sd, ed := p.ed, ek := p.ek, ed_m := p.ed_m, titled := t.title IS NOT NULL, intern := coalesce(t.f_intern, FALSE),
                             student := coalesce(t.f_student, FALSE), temp := coalesce(t.f_temp, FALSE)), p.p_idx) AS l
  FROM pl p LEFT JOIN rt t ON p.PERSON_ID = t.PERSON_ID AND p.ind = t.ind AND p.sd = t.sd GROUP BY 1, 2)
SELECT menu, k, n_st, l.sd AS l_sd, l.ed AS l_ed, l.ek AS l_ek, l.ed_m AS l_ed_m, l.titled AS titled, l.intern AS intern, l.student AS student, l.temp AS temp FROM a""")
f = con.sql(f"""SELECT h.row, o.n_st, o.l_ek, o.titled, o.intern, o.student, o.temp, m.o_ek,
       month(o.l_sd) IN (5, 6) AND month(o.l_ed) IN (7, 8, 9) AS summer,
       (o.l_ek = 'rec' AND NOT o.l_ed_m AND m.nxt_sd <= make_date(year(o.l_ed) + 1, 1, 1)) AS yo_block
FROM read_parquet('{HELD.as_posix()}') h JOIN ho o ON h.menu = o.menu AND h.k = o.k JOIN ml m ON h.menu = m.menu ORDER BY h.row""").df()
# options that cannot be a return: the new job starts no later than one month after the end rule 1 compares with
blk = None if FEAS else con.sql(f"""SELECT h.row, b.n_rec_before, b.nxt_sd = m.nxt_sd AS same_start, coalesce(m.nxt_sd <= b.ue_before + INTERVAL 1 MONTH, FALSE) AS blk
FROM read_parquet('{HELD.as_posix()}') h JOIN ml m ON h.menu = m.menu
LEFT JOIN read_parquet('{(P181 / 'option_ue.parquet').as_posix()}') b ON b.menu = h.menu AND b.k = h.k ORDER BY h.row""").df()
o_ek_menu = con.sql('SELECT menu, o_ek FROM ml ORDER BY menu').df()
n_keys = con.sql('SELECT count(*) FROM rt').fetchone()[0]
con.close()
HELD.unlink()
assert len(f) == len(h) and (f.row.to_numpy() == hidx).all() and (f.n_st.to_numpy() == h.n_sp.to_numpy()).all()
assert (f.l_ek.to_numpy(dtype=object) == ek_menus).all(), 'the last stay there is not the one the choice sets use'
assert (o_ek_menu.menu.to_numpy() == np.arange(NM)).all()
o_ek_menu = o_ek_menu.o_ek.to_numpy(dtype=object)
for c in ('titled', 'intern', 'student', 'temp', 'summer', 'yo_block'):
    h[c] = f[c].to_numpy(dtype=bool)
h['l_ek'] = f.l_ek.to_numpy(dtype=object); h['o_ek'] = f.o_ek.to_numpy(dtype=object)
del f, ek_menus
h['blocked_rule'] = (h.tau_m <= 1) | h.yo_block                            # as seen from the choice sets
if FEAS:
    say(f'choice sets without the industries that cannot be entered (182): held options still flagged from the choice sets '
        f'{int(h.blocked_rule.sum())} (chosen {int(h.chosen[h.blocked_rule].sum())})')
    assert not h.blocked_rule.any(), 'the choice sets still offer an industry that cannot be entered'
    h['blocked'] = False
else:
    assert len(blk) == len(h) and (blk.row.to_numpy() == hidx).all() and blk.n_rec_before.notna().all(), 'option_ue.parquet (181) does not cover the held options'
    assert blk.same_start.astype(bool).all(), 'option_ue.parquet (181) belongs to other choice sets'
    h['blocked'] = blk.blk.to_numpy(dtype=bool) | h.blocked_rule           # from the job records
h['kind'] = np.where(h.titled & h.intern, 'internship', np.where(h.titled & (h.student | h.temp), 'student or seasonal job', np.where(h.titled, 'other title', 'no title')))
h['short_kind'] = (h.n_sp == 1) & h.kind.isin(['internship', 'student or seasonal job'])
say(f'titles: {n_keys:,} (worker, industry, start) keys in the job-record table; the last stay there has a title for {100 * h.titled.mean():.1f}% of held options  ({time.time() - T00:.0f}s)')
say(f"switches by how the origin stay ended: {pd.Series(o_ek_menu).value_counts(normalize=True).round(4).to_dict()}")
say(f"held options by how the last stay there ended: {h.l_ek.value_counts(normalize=True).round(4).to_dict()}")
if not FEAS:
    say(f"options that cannot be a return, as seen from the choice sets: left 0-1 months ago {int((h.tau_m <= 1).sum())} (chosen {int(h.chosen[h.tau_m <= 1].sum())}); "
        f"year-only end and the new job starts by the next January {int((h.yo_block & (h.tau_m > 1)).sum())} (chosen {int(h.chosen[h.yo_block & (h.tau_m > 1)].sum())})")
    say(f"options that cannot be a return, from the job records (181): {int(h.blocked.sum()):,} (chosen {int(h.chosen[h.blocked].sum())}); "
        f"by how the last stay there ended {h[h.blocked].l_ek.value_counts().to_dict()}; left under 5 months ago {int((h.blocked & (h.tau_m < 5)).sum())}")
    assert h.chosen[h.blocked].sum() == 0 and not (h.blocked_rule & ~h.blocked).any()
say(f"held once as an intern, student or seasonal worker: {int(h.short_kind.sum()):,} options = {100 * h.short_kind.mean():.1f}% of held options, {int(h.chosen[h.short_kind].sum()):,} chosen")

M_SEQ = (o_ek_menu == 'rec')[men.menu.to_numpy()]            # per option: the switch leaves a stay with a recorded end
NOFE = ~men.fe.to_numpy(dtype=bool)
BASE = np.array([f'{a:02d}|{b:02d}' for a, b in zip(h.Tb, h.tb)], dtype=object)
Z, ZX, K = h.blocked_rule.to_numpy(), h.blocked.to_numpy(), h.short_kind.to_numpy()


# ------------------------------------------------------------------ estimators
def groups(asd):
    """label of every held option: '' for the options the kernel is fitted on, else the group it is set aside in."""
    g = np.full(len(h), '', dtype=object)
    for key in ('K', 'Z'):                           # Z (cannot be a return) over K (kind)
        if key in asd:
            g[asd[key]] = key
    return g


def kernel_refit(name, menus, asd, former):
    """prefactor and exponent of the kernel, and the two separate exponents. Options that cannot be a return leave
    their choice sets (they are never chosen); the other groups set aside keep one coefficient each."""
    t0 = time.time()
    g = groups(asd)
    keep = np.ones(len(men), bool) if menus is None else menus.copy()
    if former == 'removed':
        keep &= NOFE
    z = np.zeros(len(men), bool); z[hidx[g == 'Z']] = True
    keep &= ~z
    d = men.loc[keep, ['menu', 'person', 'chosen', 'ret', 'x', 'lnT', 'lntau', 'ld_c', 'lpop']].copy()
    extra = []
    for key in ('K',):
        if key in asd:
            a = np.zeros(len(men), bool); a[hidx[g == key]] = True; a = a[keep]
            d['a_' + key] = a.astype(float)
            for c in ('ret', 'x', 'lnT', 'lntau'):
                d[c] = np.where(a, 0.0, d[c].to_numpy())
            extra.append('a_' + key)
    th, se = clogit(d, ['ret', 'x'] + extra + ['ld_c', 'lpop'])
    th2, se2 = clogit(d, ['ret', 'lnT', 'lntau'] + extra + ['ld_c', 'lpop'])
    th3, se3 = clogit(d, ['ret', 'x', 'lntau'] + extra + ['ld_c', 'lpop'])      # same model; the coefficient of lntau is now spent - away
    assert abs(th3[1] - th2[1]) < 1e-5 and abs(th3[2] - (th2[1] + th2[2])) < 1e-5
    r = {'sample': name, 'returns_to_former_employer': former, 'switches': int(d.menu.nunique()), 'returns_fitted': int(d.chosen[d.ret == 1].sum()),
         'kappa': np.exp(th[0]), 'zeta': th[1], 'zeta_se': se[1], 'exponent_spent': th2[1], 'exponent_spent_se': se2[1],
         'exponent_away': -th2[2], 'exponent_away_se': se2[2], 'spent_minus_away': th3[2], 'spent_minus_away_se': se3[2]}
    r['OR_intern_student_seasonal'] = np.exp(th[2]) if extra else np.nan
    say(f"  {name} | former employer {former}: switches {r['switches']:,}, returns {r['returns_fitted']:,}; kappa {r['kappa']:.2f}, zeta {r['zeta']:.3f} ({r['zeta_se']:.3f}); "
        f"spent {r['exponent_spent']:.3f} ({r['exponent_spent_se']:.3f}), away {r['exponent_away']:.3f} ({r['exponent_away_se']:.3f}), "
        f"difference {r['spent_minus_away']:+.3f} ({r['spent_minus_away_se']:.3f})  ({time.time() - t0:.0f}s)")
    return r


def cell_fit(keys, menus=None, kernel=(A0, D0)):
    """one odds ratio per label of held options (never-held options are the reference)."""
    keys = np.asarray(keys, dtype=object)
    codes, uniq = pd.factorize(keys, sort=True)
    cell = np.zeros(len(men), dtype=np.int64); cell[hidx] = codes + 1
    if menus is None:
        d, c, hs = men[FIT_COLS], cell, np.ones(len(h), bool)
    else:
        d, c, hs = men.loc[menus, FIT_COLS].reset_index(drop=True), cell[menus], menus[hidx]
    r = fit_grid(d, c, len(uniq))
    st = h[hs].groupby(keys[hs]).agg(n_options=('chosen', 'size'), n_chosen=('chosen', 'sum'), x=('x', 'mean'), n_fe=('fe_ch', 'sum'))
    out = pd.DataFrame({'key': uniq, 'OR': np.exp(r['b']), 'ci_lo': np.exp(r['b'] - 1.96 * r['se']), 'ci_hi': np.exp(r['b'] + 1.96 * r['se'])}).set_index('key').join(st)
    out['share_former_employer'] = out.n_fe / out.n_chosen.where(out.n_chosen > 0)
    out['kernel'] = np.exp(kernel[0] + kernel[1] * out.x)
    out['kernel_vs_free_pct'] = 100 * (out.kernel / out.OR - 1)
    return out.drop(columns=['x', 'n_fe']).reset_index()


def aside(keys, *flags):
    """keys with the flagged groups set aside under their own label (the first flag wins)."""
    keys = np.asarray(keys, dtype=object).copy()
    for lab, m in reversed(flags):
        keys[m] = lab
    return keys


# ------------------------------------------------------------------ 1. the kernel in each sample
SAMPLES = {'all': (None, {}),
           'A': (None, {'Z': Z}),
           'E': (None, {'Z': ZX}),
           'EB': (M_SEQ, {'Z': ZX}),
           'EC': (None, {'Z': ZX, 'K': K}),
           'EBC': (M_SEQ, {'Z': ZX, 'K': K})}
if FEAS:
    SAMPLES = {'all': (None, {}), 'B': (M_SEQ, {}), 'C': (None, {'K': K}), 'BC': (M_SEQ, {'K': K})}
say('\n1. kernel refitted by sample')
KR = pd.DataFrame([kernel_refit(s, menus, asd, former) for s, (menus, asd) in SAMPLES.items() for former in ('kept', 'removed')])
KR.to_csv(OUT / 'kernel_refits.csv', index=False)
assert abs(KR.kappa[0] - np.exp(A0)) < 1e-3 and abs(KR.zeta[0] - D0) < 1e-4, 'the paper kernel is not reproduced on all switches'
KP = {r.sample: (np.log(r.kappa), r.zeta) for r in KR[KR.returns_to_former_employer == 'kept'].itertuples()}

# ------------------------------------------------------------------ 2. the grid in each sample
say('\n2. the 11 x 11 grid by sample, against the kernel refitted on that sample (gap = kernel relative to the free estimate)')
G, GS, GM = [], [], []
for s, (menus, asd) in SAMPLES.items():
    g = groups(asd)
    t = cell_fit(np.where(g == '', BASE, g), menus, KP[s])
    t = t[t.key.str.match(r'^\d\d\|\d\d$')].copy()
    t['T_bin'] = t.key.str[:2].astype(int) + 1; t['tau_bin'] = t.key.str[3:].astype(int) + 1
    t['months_spent'] = [LAB[i - 1] for i in t.T_bin]; t['months_away'] = [LAB[i - 1] for i in t.tau_bin]
    t.insert(0, 'sample', s)
    G.append(t.drop(columns='key'))
    ok = t[t.n_chosen >= MIN_RET]; gap = ok.kernel_vs_free_pct
    row = {'sample': s, 'kappa': np.exp(KP[s][0]), 'zeta': KP[s][1], 'cells_200plus': len(ok), 'returns_in_them': int(ok.n_chosen.sum()), 'median_abs_gap_pct': gap.abs().median(),
           'largest_abs_gap_pct': gap.abs().max(), 'share_within_20pct': (gap.abs() <= 20).mean(), 'kernel_inside_95ci': int(((ok.ci_lo <= ok.kernel) & (ok.kernel <= ok.ci_hi)).sum())}
    for Tb in (4, 5, 6, 7):
        q = ok[(ok.tau_bin == 1) & (ok.T_bin == Tb)]
        row[f'gap_away_0-5_spent_{LAB[Tb - 1]}'] = q.kernel_vs_free_pct.iloc[0] if len(q) else np.nan
    for tb in (2, 3, 4):
        q = ok[(ok.T_bin == 1) & (ok.tau_bin == tb)]
        row[f'gap_spent_0-5_away_{LAB[tb - 1]}'] = q.kernel_vs_free_pct.iloc[0] if len(q) else np.nan
    GS.append(row)
    for by, col in (('months spent', 'months_spent'), ('months away', 'months_away')):
        for v in LAB:
            q = ok[ok[col] == v]
            if len(q):
                GM.append({'sample': s, 'by': by, 'bin': v, 'cells': len(q), 'returns': int(q.n_chosen.sum()),
                           'kernel_vs_free_pct': 100 * (np.exp(np.average(np.log(q.kernel / q.OR), weights=q.n_chosen)) - 1)})
    rnd = lambda pre: [None if np.isnan(row[k]) else round(row[k]) for k in row if k.startswith(pre)]
    say(f"  {s}: cells {len(ok)}, median |gap| {row['median_abs_gap_pct']:.1f}%, largest {row['largest_abs_gap_pct']:.0f}%, within 20%: {100 * row['share_within_20pct']:.0f}%, "
        f"kernel inside the 95% interval in {row['kernel_inside_95ci']}; away 0-5 and spent 22-36 ... 84-124: {rnd('gap_away')}; spent 0-5 and away 5-12, 12-22, 22-36: {rnd('gap_spent')}")
G = pd.concat(G, ignore_index=True)
G.to_csv(OUT / 'grids.csv', index=False)
GS = pd.DataFrame(GS); GS.to_csv(OUT / 'grid_summary.csv', index=False)
GM = pd.DataFrame(GM); GM.to_csv(OUT / 'gap_by_margin.csv', index=False)
ref = pd.read_csv(P179 / 'kernel_grid_sqrt2.csv')
chk = G[G['sample'] == 'all'].merge(ref, on=['T_bin', 'tau_bin'], suffixes=('', '_179'))
chk = chk[chk.n_chosen >= MIN_RET]
assert len(chk) == GS.cells_200plus[0] and (chk.n_chosen == chk.n_chosen_179).all() and (chk.OR / chk.OR_179 - 1).abs().max() < 1e-6 \
    and (chk.kernel / chk.OR_kernel - 1).abs().max() < 1e-6, 'the grid of 179 is not reproduced'
say('  check: the grid on all switches equals that of 179')
for s in [s for s in ('all', 'E', 'EBC', 'C', 'BC') if s in SAMPLES]:
    for by in ('months spent', 'months away'):
        q = GM[(GM['sample'] == s) & (GM.by == by)]
        say(f"  {s}, mean gap by {by}: " + ', '.join(f'{r.bin} {r.kernel_vs_free_pct:+.0f}%' for r in q.itertuples()))

# ------------------------------------------------------------------ 3. the first months, month by month
say('\n3. month by month after leaving (options that cannot be a return set aside)')
seq = np.where(h.o_ek.to_numpy(dtype=object) == 'rec', 'recorded end', 'cut by the new job or no end date')
t = cell_fit(aside(np.array([f'{s}|{c}|{m:02d}' for s, c, m in zip(seq, h.Tc, h.tf)], dtype=object), ('Z', ZX)))
t = t[t.key.str.contains('|', regex=False)].copy()
t[['origin_stay', 'c', 'm']] = t.key.str.split('|', expand=True)
t['months_spent'] = [CL[int(v)] for v in t.c]; t['months_away'] = [TL[int(v)] for v in t.m]
FM = t[['origin_stay', 'months_spent', 'months_away', 'n_options', 'n_chosen', 'OR', 'ci_lo', 'ci_hi', 'kernel', 'kernel_vs_free_pct', 'share_former_employer']]
FM.to_csv(OUT / 'first_months.csv', index=False)
for o in ('recorded end', 'cut by the new job or no end date'):
    d = FM[(FM.origin_stay == o) & (FM.n_chosen >= 80)]
    say(f'  origin stay: {o} (odds ratio; rows months spent, columns months away; cells with 80+ returns)')
    say(d.pivot(index='months_spent', columns='months_away', values='OR').reindex(index=CL, columns=TL[1:]).round(1).to_string())
say('  kernel of the paper in the same cells (origin stay with a recorded end)')
say(FM[FM.origin_stay == 'recorded end'].pivot(index='months_spent', columns='months_away', values='kernel').reindex(index=CL, columns=TL[1:]).round(1).to_string())

# ------------------------------------------------------------------ 4. by how the origin stay ended
oe = h.o_ek.map({'rec': 'recorded end', 'trunc': 'cut by the new job', 'open': 'no end date'}).to_numpy(dtype=object)
keys = BASE.copy(); m = (h.tb <= 3).to_numpy()
keys[m] = np.array([f'O|{o}|{c}|{b:02d}' for o, c, b in zip(oe[m], h.Tc[m], h.tb[m])], dtype=object)
t = cell_fit(aside(keys, ('Z', ZX))); t = t[t.key.str.startswith('O|')].copy()
t[['_', 'origin_stay', 'c', 'b']] = t.key.str.split('|', expand=True)
t['months_spent'] = [CL[int(v)] for v in t.c]; t['months_away'] = [LAB[int(v)] for v in t.b]
OE = t[['origin_stay', 'months_spent', 'months_away', 'n_options', 'n_chosen', 'OR', 'ci_lo', 'ci_hi', 'kernel', 'kernel_vs_free_pct']]
OE.to_csv(OUT / 'by_origin_end.csv', index=False)
say('\n4. by how the origin stay ended (odds ratio; cells with 80+ returns; options that cannot be a return set aside)')
d = OE[OE.n_chosen >= 80]
say(d.pivot(index=['months_spent', 'origin_stay'], columns='months_away', values='OR').reindex(columns=LAB[:4]).round(1).to_string())
say('  kernel of the paper:')
say(OE[OE.origin_stay == 'recorded end'].pivot(index='months_spent', columns='months_away', values='kernel').reindex(index=CL, columns=LAB[:4]).round(1).to_string())

# ------------------------------------------------------------------ 5. short stays by kind
k4 = np.where(h.kind == 'internship', 'internship (title)', np.where(h.kind == 'student or seasonal job', 'student or seasonal job (title)',
              np.where(h.summer, 'other, May-June to July-Sept', 'other')))
keys = BASE.copy(); m = ((h.Tb <= 1) & (h.n_sp == 1)).to_numpy()
keys[m] = np.array([f'S|{a}|{b:02d}|{k}' for a, b, k in zip(h.Tb[m], h.tb[m], k4[m])], dtype=object)
t = cell_fit(aside(keys, ('Z', ZX))); t = t[t.key.str.startswith('S|')].copy()
t[['_', 'a', 'b', 'kind']] = t.key.str.split('|', expand=True)
t['months_spent'] = [LAB[int(v)] for v in t.a]; t['months_away'] = [LAB[int(v)] for v in t.b]
SK = t[['months_spent', 'kind', 'months_away', 'n_options', 'n_chosen', 'OR', 'ci_lo', 'ci_hi', 'kernel', 'kernel_vs_free_pct', 'share_former_employer']]
SK.to_csv(OUT / 'short_stays_by_kind.csv', index=False)
for sp_ in ('0-5', '5-12'):
    say(f'\n5. single stays of {sp_} months, by kind (odds ratio; cells with 100+ returns), then the kernel of the paper and the share of those returns that go to a former employer')
    d = SK[(SK.months_spent == sp_) & (SK.n_chosen >= 100)]
    say(d.pivot(index='kind', columns='months_away', values='OR').reindex(columns=LAB[:9]).round(1).to_string())
    say(d.pivot(index='kind', columns='months_away', values='kernel').reindex(columns=LAB[:9]).round(1).to_string())
    say(d.pivot(index='kind', columns='months_away', values='share_former_employer').reindex(columns=LAB[:9]).round(2).to_string())

# ------------------------------------------------------------------ 6. former employer, and what the cells are made of
ch = h[h.chosen == 1]
fe_c = ch.groupby(['Tb', 'tb']).agg(n_chosen=('fe', 'size'), share_former_employer=('fe', 'mean')).reset_index()
fe_c['months_spent'] = [LAB[i] for i in fe_c.Tb]; fe_c['months_away'] = [LAB[i] for i in fe_c.tb]
fa = ch.groupby('tb').agg(n_chosen=('fe', 'size'), share_former_employer=('fe', 'mean')).reset_index(); fa['months_away'] = [LAB[i] for i in fa.tb]; fa['months_spent'] = 'all'
fs = ch.groupby('Tb').agg(n_chosen=('fe', 'size'), share_former_employer=('fe', 'mean')).reset_index(); fs['months_spent'] = [LAB[i] for i in fs.Tb]; fs['months_away'] = 'all'
FE = pd.concat([fa, fs, fe_c], ignore_index=True)[['months_spent', 'months_away', 'n_chosen', 'share_former_employer']]
FE.to_csv(OUT / 'former_employer_share.csv', index=False)
say('\n6. share of chosen returns that go to a former employer')
say('  by months away: ' + str({r.months_away: round(r.share_former_employer, 3) for r in fa.itertuples()}))
say('  by months spent: ' + str({r.months_spent: round(r.share_former_employer, 3) for r in fs.itertuples()}))
say(f'  all returns: {ch.fe.mean():.3f}')

comp = []
for b in range(len(LAB)):
    d = h[h.tb == b]
    if len(d):
        comp.append({'by': 'months away', 'bin': LAB[b], 'options': len(d), 'chosen': int(d.chosen.sum()), 'cannot_be_a_return': int(d.blocked.sum()),
                     'cannot_be_a_return_as_seen_from_choice_sets': int(d.blocked_rule.sum()),
                     'origin_recorded_end': (d.o_ek == 'rec').mean(), 'origin_cut_by_new_job': (d.o_ek == 'trunc').mean(), 'origin_no_end_date': (d.o_ek == 'open').mean(),
                     'last_stay_there_cut': (d.l_ek == 'trunc').mean(), 'last_stay_there_no_end_date': (d.l_ek == 'open').mean(), 'held_once_as_intern_student_seasonal': d.short_kind.mean(),
                     'chosen_share_last_stay_recorded_end': d.chosen[(d.l_ek == 'rec') & ~d.blocked].mean(), 'chosen_share_last_stay_cut': d.chosen[(d.l_ek == 'trunc') & ~d.blocked].mean(),
                     'chosen_share_last_stay_no_end_date': d.chosen[(d.l_ek == 'open') & ~d.blocked].mean()})
for b in range(len(LAB)):
    d = h[(h.Tb == b) & (h.n_sp == 1)]
    if len(d):
        comp.append({'by': 'months spent (single stays)', 'bin': LAB[b], 'options': len(d), 'chosen': int(d.chosen.sum()), 'cannot_be_a_return': int(d.blocked.sum()),
                     'internship': (d.kind == 'internship').mean(), 'student_or_seasonal_job': (d.kind == 'student or seasonal job').mean(),
                     'other_title': (d.kind == 'other title').mean(), 'no_title': (d.kind == 'no title').mean(), 'summer_dates': d.summer.mean()})
comp = pd.DataFrame(comp); comp.to_csv(OUT / 'composition.csv', index=False)
say('\nwhat the options are made of')
say(comp[comp.by == 'months away'].dropna(axis=1, how='all').round(3).to_string(index=False))
say(comp[comp.by != 'months away'].dropna(axis=1, how='all').round(3).to_string(index=False))

# options that cannot be a return, by how the last stay there ended
if not FEAS:
    BO = h.groupby(['tb', 'l_ek']).agg(options=('chosen', 'size'), cannot_be_a_return=('blocked', 'sum'), as_seen_from_choice_sets=('blocked_rule', 'sum')).reset_index()
    BO['share'] = BO.cannot_be_a_return / BO.options; BO['months_away'] = [LAB[i] for i in BO.tb]
    BO['last_stay_there'] = BO.l_ek.map({'rec': 'recorded end', 'trunc': 'cut by a later job', 'open': 'no end date'})
    BO = BO[['months_away', 'last_stay_there', 'options', 'cannot_be_a_return', 'as_seen_from_choice_sets', 'share']]
    BO.to_csv(OUT / 'blocked_options.csv', index=False)
    say('\noptions that cannot be a return (181), by how the last stay there ended: count, then share of the options')
    say(BO.pivot(index='last_stay_there', columns='months_away', values='cannot_be_a_return').reindex(columns=LAB).fillna(0).astype(int).to_string())
    say(BO.pivot(index='last_stay_there', columns='months_away', values='share').reindex(columns=LAB).round(3).to_string())

# ------------------------------------------------------------------ a quick look (not a figure for the paper)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
INK, MUTED, BLUE, ORANGE = '#1a1a1a', '#6b6b6b', '#1f5596', '#b5521a'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(2, 2, figsize=(11.8, 8.4), constrained_layout=True)
TX = {v: np.sqrt((1 + EM[i] / 12) * (1 + EM[i + 1] / 12)) for i, v in enumerate(LAB[:8])}      # 1 + years, middle of the bin
ax = axs[0, 0]
for s, col, mk, lab, dx in (('all', ORANGE, 's', 'all options, as in the paper', 0.97), ('E', BLUE, 'o', 'without the options that cannot be a return', 1.03)):
    if s not in SAMPLES:
        continue
    d = G[(G['sample'] == s) & (G.tau_bin == 1) & (G.n_chosen >= 100) & G.months_spent.isin(list(TX))].sort_values('T_bin')
    ax.errorbar([TX[v] * dx for v in d.months_spent], d.OR, yerr=[d.OR - d.ci_lo, d.ci_hi - d.OR], color=col, marker=mk, ms=4.5, lw=0, elinewidth=1, label=lab)
d = G[(G['sample'] == 'all') & (G.tau_bin == 1) & G.months_spent.isin(list(TX))].sort_values('T_bin')
ax.plot([TX[v] for v in d.months_spent], d.kernel, color=INK, lw=1.2, ls='--', label='kernel')
ax.set_xscale('log'); ax.set_yscale('log'); ax.minorticks_off()
ax.set_xticks([1.25, 2, 3, 5, 9, 13]); ax.set_xticklabels(['0.25', '1', '2', '4', '8', '12']); ax.set_yticks([10, 15, 20, 30, 50, 80]); ax.set_yticklabels(['10', '15', '20', '30', '50', '80'])
ax.set_xlabel('years spent in the industry'); ax.set_ylabel('return odds ratio')
ax.set_title('Industries left under 5 months ago, by time spent there', fontsize=9.5, color=INK, loc='left'); ax.legend(frameon=False, fontsize=8, loc='upper left')
MID = {'2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7-8': 7.5, '9-10': 9.5, '11-12': 11.5, '13-15': 14, '16-18': 17, '19-21': 20, '22-28': 25, '29-35': 32}
ax = axs[0, 1]
for o, col, mk, lab, dx in (('recorded end', BLUE, 'o', 'job in between ended before the new one began', -0.15), ('cut by the new job or no end date', ORANGE, 's', 'job in between overlaps the new one', 0.15)):
    d = FM[(FM.origin_stay == o) & (FM.months_spent == '22-55') & FM.months_away.isin(list(MID)) & (FM.n_chosen >= 80)]
    ax.errorbar([MID[v] + dx for v in d.months_away], d.OR, yerr=[d.OR - d.ci_lo, d.ci_hi - d.OR], color=col, marker=mk, ms=4.5, lw=0, elinewidth=1, label=lab)
d = FM[(FM.origin_stay == 'recorded end') & (FM.months_spent == '22-55') & FM.months_away.isin(list(MID))]
ax.plot([MID[v] for v in d.months_away], d.kernel, color=INK, lw=1.2, ls='--', label='kernel')
ax.set_xlabel('months since leaving the industry'); ax.set_ylabel('return odds ratio'); ax.set_ylim(0, None)
ax.set_title('Industries held 22-55 months:\nthe first three years after leaving', fontsize=9.5, color=INK, loc='left'); ax.legend(frameon=False, fontsize=8)
ax = axs[1, 0]
XS ={v: np.sqrt((1 + EM[i] / 12) * (1 + EM[i + 1] / 12)) for i, v in enumerate(LAB[:9])}
for kd, col, mk, lab in (('internship (title)', ORANGE, 's', 'internships'), ('other', BLUE, 'o', 'other stays under 5 months')):
    d = SK[(SK.months_spent == '0-5') & (SK.kind == kd) & (SK.n_chosen >= 100) & SK.months_away.isin(list(XS))]
    ax.errorbar([XS[v] for v in d.months_away], d.OR, yerr=[d.OR - d.ci_lo, d.ci_hi - d.OR], color=col, marker=mk, ms=4.5, lw=0, elinewidth=1, label=lab)
d = SK[(SK.months_spent == '0-5') & (SK.kind == 'other') & SK.months_away.isin(list(XS))]
ax.plot([XS[v] for v in d.months_away], d.kernel, color=INK, lw=1.2, ls='--', label='kernel')
ax.set_xscale('log'); ax.set_yscale('log'); ax.minorticks_off()
ax.set_xticks([1.25, 2, 3, 5, 9, 17]); ax.set_xticklabels(['0.25', '1', '2', '4', '8', '16']); ax.set_yticks([3, 5, 10, 20, 40]); ax.set_yticklabels(['3', '5', '10', '20', '40'])
ax.set_xlabel('years since leaving the industry'); ax.set_ylabel('return odds ratio')
ax.set_title('Industries held once, for under 5 months:\ninternships against other stays', fontsize=9.5, color=INK, loc='left'); ax.legend(frameon=False, fontsize=8)
ax = axs[1, 1]
d = fa[fa.n_chosen >= MIN_RET]
ax.plot([np.sqrt((1 + EM[i] / 12) * (1 + min(EM[i + 1], 480) / 12)) for i in d.tb], 100 * d.share_former_employer, color=BLUE, marker='o', ms=4.5, lw=1.6)
ax.set_xscale('log'); ax.minorticks_off(); ax.set_xticks([1.25, 2, 3, 5, 9, 17, 33]); ax.set_xticklabels(['0.25', '1', '2', '4', '8', '16', '32'])
ax.set_ylim(0, 45); ax.set_xlabel('years since leaving the industry'); ax.set_ylabel('per cent of returns')
ax.set_title('Returns that go to a former employer', fontsize=9.5, color=INK, loc='left')
fig.savefig(OUT / 'kernel_deviations.png', dpi=170, facecolor='white')
say(f'\nDONE -> {OUT}  ({time.time() - T00:.0f}s)')
