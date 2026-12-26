# -*- coding: utf-8 -*-
"""173: does the return odds ratio depend on end dates that the cleaning sets itself?
On the cleaned records every earlier spell has ended before the next one starts, but not every
end is the recorded one (145_spells.sql, column ek):
  rec    the spell ends at its recorded end date
  trunc  by its recorded end date the spell was still running when the next spell started;
         it is cut there (rule 3)
  open   no recorded end date; the spell is taken to last until the worker's next record
Here the single indicator for an industry held before is split by how the worker's last
spell in that industry ended, for the same menus as 108 / 126:
  recorded  ek = rec, or ek = trunc with the recorded end on or before the new start
  later     ek = trunc and the recorded end is after the new start
  none      ek = open
Inputs : <OUTPUTS>/107_canonical/moves20.parquet, <OUTPUTS>/108_canonical_fits/menus.parquet,
         <OUTPUTS>/173_recorded_exit/spells_sample.parquet (173_recorded_exit.sql, on the cluster)
Outputs: <OUTPUTS>/173_recorded_exit/{results.csv, shares.csv}"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import OUTPUTS
from utils.clogit import clogit

import duckdb
import numpy as np
import pandas as pd

OUT = OUTPUTS / '173_recorded_exit'
con = duckdb.connect()
con.execute("SET threads = 8")

print('loading moves20 (row number in the file = menu id of 108)...')
mvp = str(OUTPUTS / '107_canonical/moves20.parquet').replace(chr(92), '/')
con.execute(f"""CREATE TEMP TABLE mv AS
SELECT file_row_number AS menu, PERSON_ID, i, j, cur_co, nxt_co, nxt_sd, prior
FROM read_parquet('{mvp}', file_row_number = true)""")
print('switches:', con.sql('SELECT count(*) FROM mv').fetchone()[0])
sp = str(OUT / 'spells_sample.parquet').replace(chr(92), '/')

# last qualifying exit per (menu, earlier industry), exactly as in 108: an earlier job at an
# employer other than the origin employer that ended on or before the new start
con.execute(f"""
CREATE TEMP TABLE le AS
WITH u AS (
  SELECT menu, PERSON_ID, i, j, nxt_co, cur_co, nxt_sd, unnest(prior) AS p FROM mv
)
SELECT menu, any_value(PERSON_ID) AS PERSON_ID, any_value(j) AS j, any_value(nxt_sd) AS nxt_sd,
       p.ind AS ind, max(p.ed) AS lastend,
       bool_or(p.co = nxt_co) AS same_employer
FROM u WHERE p.co != cur_co AND p.ed IS NOT NULL AND p.ed <= nxt_sd
GROUP BY menu, p.ind;

CREATE TEMP TABLE fl AS
SELECT le.menu, le.ind, le.j, le.lastend, le.same_employer,
       date_diff('day', le.lastend, le.nxt_sd) / 365.25 AS ya,
       arg_max(s.ek, s.ed) AS ek, arg_max(s.ed_rec, s.ed) AS ed_rec, max(s.ed) AS spell_end,
       any_value(le.nxt_sd) AS nxt_sd
FROM le LEFT JOIN read_parquet('{sp}') s
  ON s.PERSON_ID = le.PERSON_ID AND s.ind = le.ind AND s.ed <= le.nxt_sd AND s.ek != 'cur'
GROUP BY le.menu, le.ind, le.j, le.lastend, le.same_employer, le.nxt_sd;
""")
fl = con.sql("""
SELECT menu, ind, j, ya, same_employer, ek, spell_end, lastend,
       CASE WHEN ek = 'rec' THEN 'recorded'
            WHEN ek = 'trunc' AND ed_rec <= nxt_sd THEN 'recorded'
            WHEN ek = 'trunc' THEN 'later'
            WHEN ek = 'open' THEN 'none'
            ELSE 'unmatched' END AS kind
FROM fl""").df()
print('earlier industries with a qualifying exit:', len(fl))
print('  how the last spell ended:'); print(fl.ek.fillna('unmatched').value_counts().to_string())
print('  spell end equals the last job end:', f'{(fl.spell_end == fl.lastend).mean():.4f}')
print('  kind:'); print(fl.kind.value_counts().to_string())

# attach to the menu rows of 108: a candidate is identified by its years away
men = pd.read_parquet(OUTPUTS / '108_canonical_fits/menus.parquet')
key = fl.assign(ya_key=(fl.ya * 365.25).round().astype('int64'))
amb = key.groupby(['menu', 'ya_key']).kind.nunique()
print('pairs of earlier industries with the same exit date and a different kind:', int((amb > 1).sum()))
key = key.sort_values('kind').drop_duplicates(['menu', 'ya_key'], keep='last')   # 'recorded' wins ties
men['ya_key'] = (men.years_away * 365.25).round().where(men.ret_g == 1, -1).astype('int64')
men = men.merge(key[['menu', 'ya_key', 'kind']], on=['menu', 'ya_key'], how='left')
men = men.merge(key[['menu', 'ya_key', 'ek']], on=['menu', 'ya_key'], how='left')
men.loc[men.ret_g == 0, ['kind', 'ek']] = ''
print('held-before candidates without a kind:', int((men.ret_g.eq(1) & men.kind.isna()).sum()), 'of', int(men.ret_g.sum()))
men['kind'] = men.kind.fillna('unmatched')
men['ek'] = men.ek.fillna('unmatched')
for k in ('recorded', 'later', 'none', 'unmatched'):
    men[f'ret_{k}'] = ((men.ret_g == 1) & (men.kind == k)).astype(int)
for k in ('rec', 'trunc', 'open'):
    men[f'ek_{k}'] = ((men.ret_g == 1) & (men.ek == k)).astype(int)

# moves to a former employer in the destination industry (126's definition)
boom = con.sql("""
SELECT menu, bool_or(p.co = nxt_co AND p.ind = j) AS boom_dest
FROM (SELECT menu, j, nxt_co, unnest(prior) AS p FROM mv) GROUP BY menu""").df()
men = men.merge(boom, on='menu', how='left')
men['boom_dest'] = men.boom_dest.fillna(False).astype(bool)

g = men[men.ret_g == 1]
sh = pd.DataFrame([{
    'kind': k,
    'candidates': int((g.kind == k).sum()),
    'share_of_candidates': (g.kind == k).mean(),
    'chosen_returns': int(((g.kind == k) & (g.chosen == 1)).sum()),
    'share_of_chosen_returns': ((g.kind == k) & (g.chosen == 1)).sum() / (g.chosen == 1).sum(),
} for k in ('recorded', 'later', 'none', 'unmatched')])
sh2 = pd.DataFrame([{
    'kind': 'ek=' + k,
    'candidates': int((g.ek == k).sum()),
    'share_of_candidates': (g.ek == k).mean(),
    'chosen_returns': int(((g.ek == k) & (g.chosen == 1)).sum()),
    'share_of_chosen_returns': ((g.ek == k) & (g.chosen == 1)).sum() / (g.chosen == 1).sum(),
} for k in ('rec', 'trunc', 'open', 'unmatched')])
sh = pd.concat([sh, sh2], ignore_index=True)
print(sh.to_string(index=False))
sh.to_csv(OUT / 'shares.csv', index=False)

res = []
def report(tag, feats, df):
    th, se = clogit(df, feats)
    for f, b, s in zip(feats, th, se):
        res.append({'model': tag, 'feat': f, 'coef': b, 'se': s, 'OR': np.exp(b),
                    'ci_lo': np.exp(b - 1.96 * s), 'ci_hi': np.exp(b + 1.96 * s), 'menus': df.menu.nunique()})
    print(f'{tag:28s}', '  '.join(f'{f}={np.exp(b):.2f}' for f, b in zip(feats, th) if f not in ('ld_c', 'lpop')),
          f' menus={df.menu.nunique()}')

feats = [f'ret_{k}' for k in ('recorded', 'later', 'none', 'unmatched') if men[f'ret_{k}'].sum() >= 200]
for sample, df in [('all', men), ('excl_boom', men[~men.boom_dest])]:
    report(f'{sample}/one_indicator', ['ret_g', 'ld_c', 'lpop'], df)
    report(f'{sample}/by_exit_kind', feats + ['ld_c', 'lpop'], df)
    report(f'{sample}/by_spell_end', ['ek_rec', 'ek_trunc', 'ek_open', 'ld_c', 'lpop'], df)
pd.DataFrame(res).to_csv(OUT / 'results.csv', index=False)
print('DONE ->', OUT)
