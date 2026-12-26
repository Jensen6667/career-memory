"""Industries a switch could not be recorded as entering (182_blocked_pairs.sql).

The cleaning merges a job into an earlier stay in the same industry when it starts within a month of the
latest end among the worker's earlier records there. At that date the industry is therefore not a possible
destination: a job there would be read as part of the earlier stay, never as a move.
With JOB_DROP_BLOCKED=1 (set by 183_feasible_pipeline.sh) the scripts leave such industries out of choice sets
and of the lists of industries a worker can return to. Without it blocked_sets returns empty sets and every
script gives its earlier output.
"""
import os

import numpy as np
import pandas as pd

from .paths import ROOT

ACTIVE = os.environ.get('JOB_DROP_BLOCKED') == '1'
PAIRS = ROOT / 'outputs' / '182_blocked_pairs' / 'blocked_pairs.parquet'
_NONE = frozenset()
_RNG = np.random.RandomState(182)          # only for the replacement draws, so every other draw stays as it was


def _days(x):
    return pd.to_datetime(pd.Series(np.asarray(x))).to_numpy().astype('datetime64[D]').astype('int64')


def blocked_sets(person, nxt_sd, origin):
    """One frozenset of industries per switch, in the order of the three arrays
    (worker, start of the new job, origin industry)."""
    n = len(person)
    out = [_NONE] * n
    if not ACTIVE:
        return out
    b = pd.read_parquet(PAIRS, columns=['PERSON_ID', 'nxt_sd', 'i', 'k'])
    b['day'] = _days(b.nxt_sd)
    key = pd.DataFrame({'PERSON_ID': np.asarray(person), 'day': _days(nxt_sd), 'i': np.asarray(origin),
                        'row': np.arange(n)})
    m = key.merge(b[['PERSON_ID', 'day', 'i', 'k']], on=['PERSON_ID', 'day', 'i'])
    for row, ks in m.groupby('row').k.agg(frozenset).items():
        out[row] = ks
    print(f'industries that cannot be entered: {len(m):,} over {m.row.nunique():,} of {n:,} switches', flush=True)
    return out


def redraw(alts, pool, bset):
    """Sampled alternatives without the industries that cannot be entered: each of those is replaced, in place,
    by a further draw from the rest of the pool. The result is a uniform sample of the industries that can be
    entered, and a choice set keeps its size."""
    if not bset or not any(a in bset for a in alts):
        return alts
    taken = {a for a in alts if a not in bset}
    rest = [p for p in pool if p not in bset and p not in taken]
    need = sum(a in bset for a in alts)
    extra = iter([str(x) for x in _RNG.choice(rest, size=min(need, len(rest)), replace=False)] if rest else [])
    out = []
    for a in alts:
        if a in bset:
            a = next(extra, None)
            if a is None:
                continue
        out.append(a)
    return np.array(out, dtype=object)
