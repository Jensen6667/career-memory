#!/bin/bash
# 158_clean_pipeline.sh : rerun the paper's fitting scripts on the cleaned records.
# Every script runs unchanged with JOB_OUTPUTS_DIR=outputs_clean, i.e. it reads and writes under
# outputs_clean/, which is seeded with the samples drawn from the cleaned transition table
# (156 / 157 on the cluster) under the folder names the scripts expect.
#   usage: bash scripts/158_clean_pipeline.sh <stage> [sample tag]
#   stages: seed | main | role | tier2      sample tag: '' (canonical), _b1, _b2, _b3
set -e
cd "$(dirname "$0")/.."
export JOB_OUTPUTS_DIR=outputs_clean PYTHONUTF8=1
O=outputs_clean
L=logs/clean; mkdir -p "$L"
stage="${1:-main}"; tag="${2:-}"
log() { echo "=== $(date '+%F %T') $*"; }
run() { local s="$1"; shift; log "$s $* (JOB_SAMPLE='$tag')"
        JOB_SAMPLE="$tag" python "scripts/$s.py" "$@" > "$L/${s}${tag}.log" 2>&1 || { echo "FAILED: $s$tag (see $L/${s}${tag}.log)"; return 1; }; }

if [[ "$stage" == seed ]]; then
  # inputs that do not depend on how job records are cleaned
  for d in 106_dist_fix 97_full_aggregates 98_yearly_tensors; do [[ -d $O/$d ]] || cp -r outputs/$d $O/$d; done
  mkdir -p $O/102_role $O/114_gates
  cp outputs/102_role/v4_hierarchy.csv $O/102_role/                    # role list only; scores are refitted
  [[ -f $O/114_gates/person_major20.parquet ]] || cp outputs/114_gates/person_major20.parquet $O/114_gates/
  # yearly role-to-role flows of the 5% extract (reproduces the archived table exactly on the old extract)
  duckdb -c "COPY (SELECT year(nxt_sd) AS yr, cur_role, nxt_role, count(*) AS n
                   FROM read_parquet('$O/95_e4_dated/moves_dated.parquet')
                   WHERE cur_role IS NOT NULL AND nxt_role IS NOT NULL AND cur_role != nxt_role AND nxt_sd IS NOT NULL
                   GROUP BY 1, 2, 3) TO '$O/102_role/role_flows_yearly.csv' (FORMAT CSV, HEADER);
             COPY (SELECT cur_role, nxt_role, sum(n)::BIGINT AS n FROM read_csv_auto('$O/102_role/role_flows_yearly.csv')
                   GROUP BY 1, 2 ORDER BY 1, 2) TO '$O/102_role/role_flows.csv' (FORMAT CSV, HEADER);"
  python scripts/125_pnew_fit.py $O/125_pnew_fullhist/pnew_fullpop.csv > "$L/125_pnew_fit.log" 2>&1
  log "seeded"; ls $O
fi

if [[ "$stage" == main ]]; then      # Results 2 and 4: return odds ratios, recency, walk-forward
  run 108_canonical_fits
  run 126_boomerang_or
  run 129_role_recency_w
  run 111_walkforward_person
  log "main done ($tag)"
fi

if [[ "$stage" == role ]]; then      # Results 3: role ladder and next-role prediction
  run 127_role_ladder_v2
  run 143_next_role_topk
  log "role done ($tag)"
fi

pars() {   # law and recency weights refitted on the cleaned records
  RHO=$(python -c "import pandas as pd; f=pd.read_csv('$O/125_pnew_fullhist/fits.csv'); print(round(f[f.win=='win2008_2024'].rho.iloc[0],4))")
  GAM=$(python -c "import pandas as pd; f=pd.read_csv('$O/125_pnew_fullhist/fits.csv'); print(round(f[f.win=='win2008_2024'].gamma.iloc[0],4))")
  WI=$(python -c "import pandas as pd; print(round(pd.read_csv('$O/126_boomerang_or/shares.csv').w_recency_origin_excluded.iloc[0],4))")
  WR=$(python -c "import pandas as pd; d=pd.read_csv('$O/129_role_recency_w/results.csv'); print(round(d[d.definition=='current_role_excluded'].w_r.iloc[0],4))")
  log "parameters: rho $RHO gamma $GAM w $WI w_r $WR"
}

if [[ "$stage" == tier2 ]]; then     # the remaining tables of Results 1-2 (canonical sample)
  run 142_return_shares || true
  run 109_model_joint || true
  run 133_functional_form || true
  run 128_controls_noboom || true
  log "tier2 done"
fi

if [[ "$stage" == model ]]; then     # Results 4: sequence replay (seed 7 and three more), education ablation
  pars
  run 120_replay_edu "$RHO" "$GAM" "$WI" "$WR" 7 || true
  run 124_top3 "$RHO" "$GAM" "$WI" || true
  for seed in 8 9 10; do
    log "120_replay_edu seed $seed"
    python scripts/120_replay_edu.py "$RHO" "$GAM" "$WI" "$WR" "$seed" > "$L/120_replay_edu_seed$seed.log" 2>&1 || echo "FAILED: replay seed $seed"
  done
  log "model done"
fi

if [[ "$stage" == unemp ]]; then     # role analyses with 'unemployed' records dropped (for 138)
  for s in 127_role_ladder_v2 129_role_recency_w; do
    log "$s JOB_DROP_UNEMP=1"
    JOB_DROP_UNEMP=1 python "scripts/$s.py" > "$L/${s}_noUnemp.log" 2>&1 || echo "FAILED: $s noUnemp"
  done
  log "unemp done"
fi
