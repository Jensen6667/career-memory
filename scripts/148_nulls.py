# -*- coding: utf-8 -*-
"""148: the two null tests, from the tables of 148_nulls.sql.
(a) Shuffle. For every worker with four or more stays, keep the first and the last stay and
    shuffle the order of the ones in between (redrawn until no two neighbours are the same
    industry). Under fixed personal tastes and no memory every such order is equally likely.
    Statistic: among returns with at least two earlier industries to choose from, the share
    that go to the industry left most recently (the stay before the origin). Calendar slots
    stay in place, so the same switches (2008-2024) are scored in both.
(b) A, B, next. Share going back to A by years spent in B: as observed, with the mix of
    (A, B) pairs held fixed, and within workers; the same for two never-held placebos.
Outputs: outputs/148_nulls/{shuffle.csv, abnext.csv, abnext.png}"""
import os
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from glob import glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from utils.paths import OUTPUTS

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

D = Path(os.environ.get('JOB_NULLS_DIR', OUTPUTS / '148_nulls'))
Y0, Y1 = 2008, 2024
BINS = ['<1', '1-2', '2-3', '3-4', '4-5', '5-7', '7-10', '10-15', '15+']
NB = len(BINS)
OUTC = {'back to A': 'n_ret', 'placebo, flow-matched': 'n_pop', 'placebo, skill neighbour': 'n_nb'}


def score(inds, yrs, xb):
    n = h = 0
    for t in range(3, len(inds)):
        if Y0 <= yrs[t] <= Y1 and not xb[t]:
            d = inds[t]
            o = inds[t - 1]
            H = set(inds[:t - 1])
            H.discard(o)
            if len(H) >= 2 and d in H:
                n += 1
                h += d == inds[t - 2]
    return n, h


NGRP = 2000         # workers per file are put in this many groups for the bootstrap


def shuffle_file(arg):
    """One file of worker sequences -> (workers, no valid order found, order changed,
    per-worker [returns, hits] observed and shuffled,
    per group: A-B-next triples and returns to A by bin of years in B, observed and shuffled).
    A stay moves together with its length."""
    seed, f = arg
    rnd = random.Random(seed)
    res = []
    abn = np.zeros((NGRP, 4, NB), dtype=np.int64)      # [group, (n obs, back obs, n shf, back shf), bin]
    n_workers = n_no_draw = n_changed = 0
    t = pq.read_table(f)
    # xb[k] = 1: at the switch into stay k a return to an earlier industry could not have been recorded;
    # the switch is left out of the observed and of the shuffled order (files without xb: none)
    flags = t.column('xb').to_pylist() if 'xb' in t.column_names else None
    for w_, (inds, yrs, dbin) in enumerate(zip(t.column('inds').to_pylist(), t.column('yrs').to_pylist(),
                                              t.column('dbin').to_pylist())):
        xb = flags[w_] if flags is not None else [0] * len(inds)
        n_workers += 1
        m = len(inds)
        a, b = inds[0], inds[-1]
        pos = list(range(1, m - 1))
        for _ in range(50):
            rnd.shuffle(pos)
            mid = [inds[q] for q in pos]
            if mid[0] != a and mid[-1] != b and all(x != y for x, y in zip(mid, mid[1:])):
                break
        else:
            n_no_draw += 1
            continue
        sh = [a] + mid + [b]
        shb = [dbin[0]] + [dbin[q] for q in pos] + [dbin[-1]]
        n_changed += sh != inds
        r = score(inds, yrs, xb) + score(sh, yrs, xb)
        if r[0] or r[2]:
            res.append(r)
        g = abn[n_workers % NGRP]
        for k in range(2, m):
            if Y0 <= yrs[k] <= Y1 and not xb[k]:
                g[0, dbin[k - 1]] += 1
                g[1, dbin[k - 1]] += inds[k] == inds[k - 2]
                g[2, shb[k - 1]] += 1
                g[3, shb[k - 1]] += sh[k] == sh[k - 2]
    return n_workers, n_no_draw, n_changed, np.array(res, dtype=np.int32).reshape(-1, 4), abn


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    # ------------------------------------------------------------ (a) shuffle
    files = sorted(glob(str(D / 'seq_part_*.parquet')))
    with ProcessPoolExecutor(max_workers=min(int(os.environ.get('JOB_NULLS_WORKERS', 5)), len(files))) as ex:
        parts = list(ex.map(shuffle_file, list(enumerate(files))))
    n_workers = sum(p[0] for p in parts)
    n_no_draw = sum(p[1] for p in parts)
    n_changed = sum(p[2] for p in parts)
    res = np.concatenate([p[3] for p in parts])
    abn = np.concatenate([p[4] for p in parts])        # [group, 4, bin]
    del parts
    print(f'shuffled {n_workers:,} workers in {len(files)} files', flush=True)
    tot = res.sum(0)
    obs, shf = tot[1] / tot[0], tot[3] / tot[2]
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(200):
        w = rng.poisson(1.0, len(res))
        s = (res * w[:, None]).sum(0)
        boot.append((s[1] / s[0], s[3] / s[2], s[1] / s[0] - s[3] / s[2]))
    boot = np.array(boot)
    rec = pd.concat([pd.read_csv(f) for f in glob(str(D / 'rec_part_*.csv'))])
    rec = rec[rec.n_held >= 3]
    shuffle = pd.DataFrame([{
        'workers_4plus_stays': n_workers, 'no_valid_order_in_50_draws': n_no_draw,
        'order_changed': n_changed,
        'returns_observed': tot[0], 'to_most_recent_observed': tot[1], 'share_observed': obs,
        'returns_shuffled': tot[2], 'to_most_recent_shuffled': tot[3], 'share_shuffled': shf,
        'gap': obs - shf, 'gap_lo': np.percentile(boot[:, 2], 2.5), 'gap_hi': np.percentile(boot[:, 2], 97.5),
        'share_observed_lo': np.percentile(boot[:, 0], 2.5), 'share_observed_hi': np.percentile(boot[:, 0], 97.5),
        'share_shuffled_lo': np.percentile(boot[:, 1], 2.5), 'share_shuffled_hi': np.percentile(boot[:, 1], 97.5),
        'sql_returns_all_workers': rec.n_return.sum(), 'sql_to_most_recent': rec.n_to_A.sum(),
        'sql_share_observed': rec.n_to_A.sum() / rec.n_return.sum(),
        'share_if_chosen_at_random': rec.n_to_A_random.sum() / rec.n_return.sum()}])
    shuffle.to_csv(D / 'shuffle.csv', index=False)
    print(shuffle.T.to_string(header=False, float_format=lambda v: f'{v:,.4f}'), flush=True)
    del res

    # ------------------------------------------------------------ (b) A, B, next
    ab = pd.concat([pd.read_parquet(f) for f in glob(str(D / 'ab_part_*.parquet'))])
    ab = ab.groupby(['A', 'B', 'bin'], as_index=False)[['n', 'n_ret', 'n_pop', 'n_nb', 'n_new', 'sum_yrs_b']].sum()
    rows = []
    raw = ab.groupby('bin')[['n', 'n_ret', 'n_pop', 'n_nb', 'sum_yrs_b']].sum()
    yrs = (raw.sum_yrs_b / raw.n).to_dict()
    # the same (A, B) pairs in every bin, weighted by their overall size
    cnt = ab.pivot_table(index=['A', 'B'], columns='bin', values='n', fill_value=0)
    keep = cnt[(cnt >= 30).all(axis=1)]
    abk = ab.merge(keep.sum(axis=1).rename('w').reset_index(), on=['A', 'B'])
    cover = abk.n.sum() / ab.n.sum()
    for name, col in OUTC.items():
        abk['wsh'] = abk.w * abk[col] / abk.n
        std = abk.groupby('bin').wsh.sum() / abk.groupby('bin').w.sum()
        for b in range(NB):
            p = raw[col][b] / raw.n[b]
            rows.append({'outcome': name, 'version': 'observed', 'bin': BINS[b], 'mean_years_in_B': yrs[b],
                         'n': raw.n[b], 'share': p, 'se': np.sqrt(p * (1 - p) / raw.n[b])})
            rows.append({'outcome': name, 'version': 'same mix of A-B pairs', 'bin': BINS[b],
                         'mean_years_in_B': yrs[b], 'n': abk[abk.bin == b].n.sum(), 'share': std[b]})

    # within workers: linear probability model with worker fixed effects, bin <1 as reference
    pat = Counter()
    for f in glob(str(D / 'pat_part_*.parquet')):
        t = pq.read_table(f)
        for p, n in zip(t.column('pat').to_pylist(), t.column('n_workers').to_pylist()):
            pat[tuple(p)] += n
    n_fe_workers = sum(pat.values())
    n_fe_triples = sum(len(p) * n for p, n in pat.items())
    for name, bit in (('back to A', 4), ('placebo, flow-matched', 2), ('placebo, skill neighbour', 1)):
        XtX = np.zeros((NB - 1, NB - 1))
        Xty = np.zeros(NB - 1)
        cache = []
        for p, n in pat.items():
            c = np.array(p)
            X = np.zeros((len(c), NB))
            X[np.arange(len(c)), c // 8] = 1
            X = X[:, 1:] - X[:, 1:].mean(0)
            y = ((c & bit) > 0).astype(float)
            y -= y.mean()
            XtX += n * X.T @ X
            Xty += n * X.T @ y
            cache.append((X, y, n))
        beta = np.linalg.solve(XtX, Xty)
        meat = np.zeros_like(XtX)
        for X, y, n in cache:
            s = X.T @ (y - X @ beta)
            meat += n * np.outer(s, s)
        V = np.linalg.inv(XtX) @ meat @ np.linalg.inv(XtX)
        se = np.sqrt(np.diag(V))
        col = OUTC[name]
        base = raw[col][0] / raw.n[0]
        rows.append({'outcome': name, 'version': 'within workers', 'bin': BINS[0],
                     'mean_years_in_B': yrs[0], 'n': n_fe_triples, 'share': base, 'se': 0.0,
                     'change_vs_first_bin': 0.0})
        for b in range(1, NB):
            rows.append({'outcome': name, 'version': 'within workers', 'bin': BINS[b],
                         'mean_years_in_B': yrs[b], 'n': n_fe_triples,
                         'share': base + beta[b - 1], 'se': se[b - 1], 'change_vs_first_bin': beta[b - 1]})
    # observed against shuffled order, workers with four or more stays (bootstrap over groups of workers)
    def curve(x):
        return x[1] / x[0], x[3] / x[2]
    co, cs = curve(abn.sum(0))
    bt = []
    for _ in range(200):
        o, s = curve(abn[rng.integers(0, len(abn), len(abn))].sum(0))
        bt.append(np.concatenate([o, s, (o - o[0]) - (s - s[0])]))
    bt = np.array(bt)
    lo, hi = np.percentile(bt, 2.5, axis=0), np.percentile(bt, 97.5, axis=0)
    tot4 = abn.sum(0)
    for b in range(NB):
        rows.append({'outcome': 'back to A', 'version': '4+ stays, observed', 'bin': BINS[b],
                     'mean_years_in_B': yrs[b], 'n': tot4[0, b], 'share': co[b],
                     'se': (hi[b] - lo[b]) / 3.92})
        rows.append({'outcome': 'back to A', 'version': '4+ stays, shuffled order', 'bin': BINS[b],
                     'mean_years_in_B': yrs[b], 'n': tot4[2, b], 'share': cs[b],
                     'se': (hi[NB + b] - lo[NB + b]) / 3.92})
        rows.append({'outcome': 'back to A', 'version': '4+ stays, observed minus shuffled change', 'bin': BINS[b],
                     'mean_years_in_B': yrs[b], 'n': tot4[0, b],
                     'share': (co[b] - co[0]) - (cs[b] - cs[0]),
                     'se': (hi[2 * NB + b] - lo[2 * NB + b]) / 3.92})
    out = pd.DataFrame(rows)
    first = out.groupby(['outcome', 'version']).share.transform('first')
    out['change_vs_first_bin'] = out.share - first
    out['rel_to_first_bin'] = out.share / first
    out.to_csv(D / 'abnext.csv', index=False)
    print(f'\ntriples {int(ab.n.sum()):,}; A-B pairs with 30+ triples in every bin: {len(keep):,} '
          f'({cover:.1%} of triples); workers with 2+ triples {n_fe_workers:,} ({n_fe_triples:,} triples, '
          f'{len(pat):,} patterns)')
    print(out.pivot_table(index='bin', columns=['outcome', 'version'], values='share', sort=False)
          .to_string(float_format=lambda v: f'{100 * v:.2f}'))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.3), dpi=160)
    ax = axs[0]
    for v, (c, mk, lab) in {'4+ stays, observed': ('#0072B2', 'o', 'observed order'),
                            '4+ stays, shuffled order': ('#7f7f7f', 's', 'shuffled order')}.items():
        d = out[(out.outcome == 'back to A') & (out.version == v)]
        ax.errorbar(d.mean_years_in_B, 100 * d.share, yerr=196 * d.se, color=c, marker=mk, ms=5, lw=1.5,
                    capsize=2, label=lab)
    ax.set_ylabel('share going back to A (%)')
    ax.set_title('Workers with 4+ stays: observed against shuffled order', fontsize=10, loc='left')
    ax.legend(frameon=False, fontsize=9)
    sty = {'observed': ('#0072B2', 'o'), 'same mix of A-B pairs': ('#D55E00', 's'),
           'within workers': ('#009E73', '^')}
    ax = axs[1]
    for v, (c, mk) in sty.items():
        d = out[(out.outcome == 'back to A') & (out.version == v)]
        ax.errorbar(d.mean_years_in_B, 100 * d.change_vs_first_bin, yerr=196 * d.se.fillna(0), color=c,
                    marker=mk, ms=5, lw=1.5, capsize=2, label=v)
    ax.axhline(0, color='#cccccc', lw=0.8, zorder=0)
    ax.set_ylabel('share going back to A,\nchange from less than a year in B (points)')
    ax.set_title('All workers: back to A', fontsize=10, loc='left')
    ax.legend(frameon=False, fontsize=9)
    ax = axs[2]
    sty2 = {'back to A': ('#0072B2', 'o'), 'placebo, flow-matched': ('#7f7f7f', 's'),
            'placebo, skill neighbour': ('#b0b0b0', '^')}
    for o, (c, mk) in sty2.items():
        d = out[(out.outcome == o) & (out.version == 'observed')]
        ax.plot(d.mean_years_in_B, d.rel_to_first_bin, color=c, marker=mk, ms=5, lw=1.5, label=o)
    ax.axhline(1, color='#cccccc', lw=0.8, zorder=0)
    ax.set_ylabel('share relative to less than a year in B')
    ax.set_title('Observed shares, relative to the first bin', fontsize=10, loc='left')
    ax.legend(frameon=False, fontsize=9)
    for ax in axs:
        ax.set_xscale('log')
        ax.set_xticks([0.5, 1, 2, 5, 10, 20])
        ax.set_xticklabels(['0.5', '1', '2', '5', '10', '20'])
        ax.minorticks_off()
        ax.set_xlabel('years spent in B')
        ax.grid(True, color='#e5e5e5', lw=0.6)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(D / 'abnext.png')
    print('\nDONE ->', D)


if __name__ == '__main__':
    main()
