# -*- coding: utf-8 -*-
"""97: full-population aggregates over the 95F dated parts (+ 95F aux parts + 96F outputs).

Runs on the HPC compute node (or locally against the 5% file for validation).

Inputs
  --base  dir with part_*.parquet (moves_dated schema), or a single .parquet file
          (treated as one part). Persons are hash-sharded, so each part contains
          complete persons; row order inside a part does not matter.
  --aux   dir with pnew_part_*.parquet and immob_part_*.parquet (written by 95F's
          cheap lead-window pass over the raw experience table). Default: base dir.
  --mij   dir with mij.parquet / fpost.parquet (96F outputs). Skipped if absent.
  --out   output dir for the small CSVs.

Outputs (all small CSVs)
  funnel.csv            n switches, first-switch share, eligible share, eligible-return
                        rate raw and gated (gated: prior spell in dest industry at a
                        different company than cur_co, with non-null end date <= sd).
  pnew_by_S.csv         P_new by S, defs A/B, S=1..15, from the moves_dated stream
                        reconstruction (see Approximation below).
  pnew_by_S_exact.csv   same table aggregated from the SQL pnew parts, which follow the
                        50_annual_transitions + 82_traj_features universe (from_role
                        non-null, to_year 2008-2024).
  immobility.csv        per modal industry, share of >=3-step persons who never switch;
                        aggregated from the SQL immob parts (not computable from moves_dated:
                        persons with zero industry switches and zero role changes never enter
                        that table).
  sameco.csv            share of gated returns whose destination company matches a
                        qualifying prior spell in the destination industry.
  decay_bands.csv       gated returns by years-away band (nxt_sd minus latest qualifying
                        prior end date in the destination industry), as share of switches.
  mij_full.csv / fpost_full.csv   96F matrices re-exported as CSV (if --mij dir exists).

Approximation (pnew_by_S.csv, stream reconstruction from moves_dated):
  For each person we take the move row with the longest `prior` array; its prior spells +
  current i + next j reproduce the person's full spell-industry sequence *up to the last
  qualifying move* (moves_dated keeps a transition only if industry changed or role
  changed). Consequences, verified on the 5% file:
    - def A matches a direct per-row computation exactly (switch rows carry their own prior).
    - def B misses (i) same-industry-same-role transitions after a person's last qualifying
      move and (ii) persons with zero qualifying moves. Those missing moves are never
      industry-novel, so stream def B is biased up. Use pnew_by_S_exact.csv for def B.
  The stream also covers full careers, while pnew_by_S_exact.csv uses the
  traj_features universe (from_role non-null, to_year 2008-2024).
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import argparse
import glob
import os

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HPC_ROOT = '/scratch/USER/shared/job_shared'
S_MAX = 15
S_TRACK = 60  # accumulate a bit beyond the emitted range
BANDS = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 5.0), (5.0, 10.0), (10.0, float('inf'))]
ED_SENTINEL = np.int64(-2**40)


def codes_of(chunk_lists):
    """Union dictionary-encode a list of pyarrow string arrays -> (list of np int arrays, n_uniques)."""
    lens = [len(c) for c in chunk_lists]
    combo = pa.chunked_array([c.cast(pa.large_string()) for c in chunk_lists]).combine_chunks()
    enc = combo.dictionary_encode()
    idx = enc.indices.to_numpy(zero_copy_only=False).astype(np.int64)
    out, off = [], 0
    for ln in lens:
        out.append(idx[off:off + ln])
        off += ln
    return out, len(enc.dictionary)


def ranges(seg_len):
    """[0..l0), [0..l1), ... concatenated."""
    seg_len = np.asarray(seg_len, dtype=np.int64)
    if len(seg_len) == 0 or seg_len.sum() == 0:
        return np.zeros(int(seg_len.sum()), dtype=np.int64)
    cs = np.cumsum(seg_len)
    return np.arange(cs[-1], dtype=np.int64) - np.repeat(cs - seg_len, seg_len)


class Acc:
    def __init__(self):
        self.n_moves = 0
        self.n_persons = 0
        self.n_switch = 0
        self.n_first = 0
        self.n_elig_raw = 0
        self.n_ret_raw = 0
        self.n_elig_g = 0
        self.n_ret_g = 0
        self.n_sameco = 0
        self.band_n = np.zeros(len(BANDS), dtype=np.int64)
        self.pnew = {d: {'n': np.zeros(S_TRACK + 1, np.int64),
                         'new': np.zeros(S_TRACK + 1, np.int64)} for d in 'AB'}


def process_part(path, acc):
    t = pq.read_table(path, columns=['PERSON_ID', 'i', 'j', 'cur_co', 'sd', 'nxt_co', 'nxt_sd', 'prior'])
    n = t.num_rows
    if n == 0:
        return
    acc.n_moves += n

    sd_d = t['sd'].cast(pa.int32()).to_numpy(zero_copy_only=False).astype(np.int64)
    nxt_sd_d = t['nxt_sd'].cast(pa.int32()).to_numpy(zero_copy_only=False).astype(np.int64)

    # flatten prior (per chunk, accumulating global row offsets)
    parents, f_ind, f_co, f_ed, f_edv = [], [], [], [], []
    row_off = 0
    for ch in t['prior'].chunks:
        fl = pc.list_flatten(ch)
        par = pc.list_parent_indices(ch).to_numpy(zero_copy_only=False).astype(np.int64)
        parents.append(par + row_off)
        f_ind.append(fl.field('ind'))
        f_co.append(fl.field('co'))
        ed = fl.field('ed')
        f_edv.append(pc.is_valid(ed).to_numpy(zero_copy_only=False))
        f_ed.append(pc.fill_null(ed.cast(pa.int32()).cast(pa.int64()), ED_SENTINEL).to_numpy(zero_copy_only=False))
        row_off += len(ch)
    parent = np.concatenate(parents) if parents else np.zeros(0, np.int64)
    ed_days = np.concatenate(f_ed) if f_ed else np.zeros(0, np.int64)
    ed_valid = np.concatenate(f_edv) if f_edv else np.zeros(0, bool)

    # union industry codes over i, j, prior.ind ; union company codes over cur_co, nxt_co, prior.co
    ind_chunks = list(t['i'].chunks) + list(t['j'].chunks) + f_ind
    (ind_codes, _) = codes_of(ind_chunks)
    ni, nj = len(t['i'].chunks), len(t['j'].chunks)
    i_c = np.concatenate(ind_codes[:ni])
    j_c = np.concatenate(ind_codes[ni:ni + nj])
    find_c = np.concatenate(ind_codes[ni + nj:]) if len(ind_codes) > ni + nj else np.zeros(0, np.int64)

    co_chunks = list(t['cur_co'].chunks) + list(t['nxt_co'].chunks) + f_co
    (co_codes, _) = codes_of(co_chunks)
    nc, nn = len(t['cur_co'].chunks), len(t['nxt_co'].chunks)
    cur_c = np.concatenate(co_codes[:nc])
    nxt_c = np.concatenate(co_codes[nc:nc + nn])
    fco_c = np.concatenate(co_codes[nc + nn:]) if len(co_codes) > nc + nn else np.zeros(0, np.int64)

    # ---- per-element conditions on the flattened prior ----
    ne_i = find_c != i_c[parent]
    eq_j = find_c == j_c[parent]
    gate = (fco_c != cur_c[parent]) & ed_valid & (ed_days <= sd_d[parent])

    def row_any(mask):
        a = np.zeros(n, dtype=bool)
        a[parent[mask]] = True
        return a

    elig_raw = row_any(ne_i)
    ret_raw = row_any(eq_j)
    elig_g = row_any(ne_i & gate)
    retg_elem = eq_j & gate
    ret_g = row_any(retg_elem)
    sameco = row_any(retg_elem & (fco_c == nxt_c[parent]))

    last_ed = np.full(n, ED_SENTINEL, dtype=np.int64)
    np.maximum.at(last_ed, parent[retg_elem], ed_days[retg_elem])

    # ---- funnel over switches ----
    sw = j_c != i_c
    acc.n_switch += int(sw.sum())
    acc.n_first += int((sw & ~elig_raw).sum())
    acc.n_elig_raw += int((sw & elig_raw).sum())
    acc.n_ret_raw += int((sw & ret_raw).sum())
    acc.n_elig_g += int((sw & elig_g).sum())
    acc.n_ret_g += int((sw & ret_g).sum())
    acc.n_sameco += int((sw & ret_g & sameco).sum())

    retmask = sw & ret_g
    gap = (nxt_sd_d[retmask] - last_ed[retmask]) / 365.25
    for b, (lo, hi) in enumerate(BANDS):
        acc.band_n[b] += int(((gap >= lo) & (gap < hi)).sum())

    # ---- stream reconstruction: longest-prior row per person ----
    plen_chunks = [pc.fill_null(pc.list_value_length(ch), 0).to_numpy(zero_copy_only=False)
                   for ch in t['prior'].chunks]
    plen = np.concatenate(plen_chunks).astype(np.int64)
    pid_enc = pa.chunked_array([c.cast(pa.large_string()) for c in t['PERSON_ID'].chunks]) \
                .combine_chunks().dictionary_encode()
    pcode = pid_enc.indices.to_numpy(zero_copy_only=False).astype(np.int64)
    rows = pd.Series(plen).groupby(pcode).idxmax().to_numpy()
    K = len(rows)
    acc.n_persons += K

    starts = np.searchsorted(parent, rows, 'left')
    ends = np.searchsorted(parent, rows, 'right')
    seg = ends - starts
    tot = seg + 2
    off = np.concatenate([[0], np.cumsum(tot)])
    stream = np.empty(off[-1], dtype=np.int64)
    prior_pos = np.repeat(off[:-1], seg) + ranges(seg)
    stream[prior_pos] = find_c[np.repeat(starts, seg) + ranges(seg)]
    stream[off[1:] - 2] = i_c[rows]
    stream[off[1:] - 1] = j_c[rows]
    person_rep = np.repeat(np.arange(K, dtype=np.int64), tot)
    pos_in = np.arange(off[-1], dtype=np.int64) - np.repeat(off[:-1], tot)

    df = pd.DataFrame({'p': person_rep, 'ind': stream})
    first_occ = (~df.duplicated(['p', 'ind'])).to_numpy()
    s_after = pd.Series(first_occ.astype(np.int64)).groupby(person_rep).cumsum().to_numpy()
    prev = np.empty_like(stream)
    prev[1:] = stream[:-1]
    prev[0] = -1
    is_move = pos_in > 0
    s_before = s_after - first_occ.astype(np.int64)
    ok = is_move & (s_before >= 1) & (s_before <= S_TRACK)
    for dname, dmask in (('B', ok), ('A', ok & (stream != prev))):
        acc.pnew[dname]['n'] += np.bincount(s_before[dmask], minlength=S_TRACK + 1)
        acc.pnew[dname]['new'] += np.bincount(s_before[dmask], weights=first_occ[dmask],
                                              minlength=S_TRACK + 1).astype(np.int64)


def write_outputs(acc, aux_dir, mij_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    r = []
    r.append(('n_moves_total', acc.n_moves))
    r.append(('n_persons_total', acc.n_persons))
    r.append(('n_switches', acc.n_switch))
    r.append(('n_first_switch', acc.n_first))
    r.append(('share_first_switch', acc.n_first / max(acc.n_switch, 1)))
    r.append(('n_eligible_raw', acc.n_elig_raw))
    r.append(('share_eligible_raw', acc.n_elig_raw / max(acc.n_switch, 1)))
    r.append(('n_return_raw', acc.n_ret_raw))
    r.append(('return_rate_raw_among_eligible', acc.n_ret_raw / max(acc.n_elig_raw, 1)))
    r.append(('return_share_raw_among_switches', acc.n_ret_raw / max(acc.n_switch, 1)))
    r.append(('n_eligible_gated', acc.n_elig_g))
    r.append(('share_eligible_gated', acc.n_elig_g / max(acc.n_switch, 1)))
    r.append(('n_return_gated', acc.n_ret_g))
    r.append(('return_rate_gated_among_eligible', acc.n_ret_g / max(acc.n_elig_g, 1)))
    r.append(('return_share_gated_among_switches', acc.n_ret_g / max(acc.n_switch, 1)))
    pd.DataFrame({'metric': [m for m, _ in r],
                  'value': pd.Series([v for _, v in r], dtype=object)}) \
      .to_csv(os.path.join(out_dir, 'funnel.csv'), index=False)

    S = np.arange(1, S_MAX + 1)
    tab = pd.DataFrame({'S': S})
    for d in 'AB':
        nn = acc.pnew[d]['n'][1:S_MAX + 1]
        nw = acc.pnew[d]['new'][1:S_MAX + 1]
        tab[f'def{d}_n'] = nn
        tab[f'def{d}_new'] = nw
        tab[f'def{d}_pnew'] = np.where(nn > 0, nw / np.maximum(nn, 1), np.nan).round(6)
    tab.to_csv(os.path.join(out_dir, 'pnew_by_S.csv'), index=False)

    pd.DataFrame([{
        'n_return_gated': acc.n_ret_g,
        'n_same_company': acc.n_sameco,
        'n_new_company': acc.n_ret_g - acc.n_sameco,
        'share_same_company': acc.n_sameco / max(acc.n_ret_g, 1),
    }]).to_csv(os.path.join(out_dir, 'sameco.csv'), index=False)

    labels = ['[0,1)', '[1,2)', '[2,3)', '[3,5)', '[5,10)', '[10,inf)']
    pd.DataFrame({
        'band_years_away': labels,
        'n_return_gated': acc.band_n,
        'share_of_gated_returns': (acc.band_n / max(acc.band_n.sum(), 1)).round(6),
        'share_of_switches': (acc.band_n / max(acc.n_switch, 1)).round(6),
    }).to_csv(os.path.join(out_dir, 'decay_bands.csv'), index=False)

    # ---- exact (traj-universe) pnew + immobility from the SQL aux parts ----
    pnew_parts = sorted(glob.glob(os.path.join(aux_dir, 'pnew_part_*.parquet')))
    if pnew_parts:
        px = pd.concat([pd.read_parquet(p) for p in pnew_parts])
        px = px.groupby(['def', 'S'], as_index=False)[['n', 'n_new']].sum()
        ex = pd.DataFrame({'S': S})
        for d in 'AB':
            sub = px[px['def'] == d].set_index('S').reindex(S).fillna(0)
            ex[f'def{d}_n'] = sub['n'].astype(np.int64).to_numpy()
            ex[f'def{d}_new'] = sub['n_new'].astype(np.int64).to_numpy()
            ex[f'def{d}_pnew'] = np.where(ex[f'def{d}_n'] > 0,
                                          ex[f'def{d}_new'] / np.maximum(ex[f'def{d}_n'], 1),
                                          np.nan).round(6)
        ex.to_csv(os.path.join(out_dir, 'pnew_by_S_exact.csv'), index=False)
    else:
        print('WARN: no pnew_part_*.parquet in', aux_dir, '- pnew_by_S_exact.csv skipped')

    immob_parts = sorted(glob.glob(os.path.join(aux_dir, 'immob_part_*.parquet')))
    if immob_parts:
        im = pd.concat([pd.read_parquet(p) for p in immob_parts])
        im = im.groupby('modal_ind', as_index=False)[['n_3plus', 'n_never']].sum()
        im[['n_3plus', 'n_never']] = im[['n_3plus', 'n_never']].astype('int64')
        total = pd.DataFrame([{'modal_ind': 'ALL',
                               'n_3plus': im['n_3plus'].sum(), 'n_never': im['n_never'].sum()}])
        im = pd.concat([total, im.sort_values('n_3plus', ascending=False)], ignore_index=True)
        im['immobile_share'] = (im['n_never'] / im['n_3plus'].clip(lower=1)).round(6)
        im.rename(columns={'modal_ind': 'modal_industry',
                           'n_3plus': 'n_persons_3plus_steps',
                           'n_never': 'n_never_switch'}) \
          .to_csv(os.path.join(out_dir, 'immobility.csv'), index=False)
    else:
        print('WARN: no immob_part_*.parquet in', aux_dir, '- immobility.csv skipped')

    # ---- 96F matrices -> CSV ----
    if mij_dir and os.path.isdir(mij_dir):
        for src, dst, val in (('mij.parquet', 'mij_full.csv', 'M'), ('fpost.parquet', 'fpost_full.csv', 'F')):
            p = os.path.join(mij_dir, src)
            if os.path.exists(p):
                m = pd.read_parquet(p).sort_values(['i', 'j'])
                m.to_csv(os.path.join(out_dir, dst), index=False)
                print(f'{dst}: {len(m)} cells, total {val} = {int(m[val].sum())}')
            else:
                print('WARN: missing', p)
    else:
        print('NOTE: --mij dir absent, skipping matrix export')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default=f'{HPC_ROOT}/outputs/95F_dated_full')
    ap.add_argument('--aux', default=None, help='dir with pnew_part_* / immob_part_* (default: base dir)')
    ap.add_argument('--mij', default=f'{HPC_ROOT}/outputs/96F_mij_full')
    ap.add_argument('--out', default=f'{HPC_ROOT}/outputs/97_full_aggregates')
    a = ap.parse_args()

    if os.path.isdir(a.base):
        parts = sorted(glob.glob(os.path.join(a.base, 'part_*.parquet')))
        aux = a.aux or a.base
    else:
        parts = [a.base]
        aux = a.aux or os.path.dirname(a.base)
    if not parts:
        sys.exit(f'no part_*.parquet under {a.base}')

    acc = Acc()
    for k, p in enumerate(parts):
        print(f'[{k + 1}/{len(parts)}] {p}', flush=True)
        process_part(p, acc)
    write_outputs(acc, aux, a.mij, a.out)

    print('\n=== summary ===')
    print(f'moves={acc.n_moves:,} persons={acc.n_persons:,} switches={acc.n_switch:,}')
    print(f'first_switch_share={acc.n_first / max(acc.n_switch, 1):.4f}')
    print(f'eligible_raw={acc.n_elig_raw / max(acc.n_switch, 1):.4f} '
          f'return_rate_raw={acc.n_ret_raw / max(acc.n_elig_raw, 1):.4f}')
    print(f'eligible_gated={acc.n_elig_g / max(acc.n_switch, 1):.4f} '
          f'return_rate_gated={acc.n_ret_g / max(acc.n_elig_g, 1):.4f}')
    print(f'sameco_share_of_gated_returns={acc.n_sameco / max(acc.n_ret_g, 1):.4f}')
    for d in 'AB':
        pn = acc.pnew[d]
        v = lambda s: (pn['new'][s] / pn['n'][s]) if pn['n'][s] else float('nan')
        print(f'def{d} (stream): S=2 {v(2):.4f}  S=8 {v(8):.4f}')


if __name__ == '__main__':
    main()
