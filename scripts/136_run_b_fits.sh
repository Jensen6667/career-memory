#!/bin/bash
# 136_run_b_fits.sh  (robustness experiment B)
#   Re-estimates the main-text numbers on the three 136 shards (after rsync of
#   outputs/107_canonical_b{1,2,3} from the cluster), plus the drop-unemployed variant on the
#   canonical sample and three re-seeded sequence reconstructions.
#   Usage: bash scripts/136_run_b_fits.sh [shards|unemp|replay|all]   (default all)
set -e
cd "$(dirname "$0")/.."
what="${1:-all}"
log() { echo "=== $(date '+%F %T') $*"; }

if [[ "$what" == shards || "$what" == all ]]; then
  for t in _b1 _b2 _b3; do
    [[ -f "outputs/107_canonical$t/moves20.parquet" ]] || { echo "missing outputs/107_canonical$t/moves20.parquet"; exit 1; }
    for s in 108_canonical_fits 126_boomerang_or 127_role_ladder_v2 129_role_recency_w 111_walkforward_person; do
      log "$s  JOB_SAMPLE=$t"
      JOB_SAMPLE=$t python "scripts/$s.py" > "logs/${s%%_*}_B$t.log" 2>&1
    done
  done
fi

if [[ "$what" == unemp || "$what" == all ]]; then
  for s in 127_role_ladder_v2 129_role_recency_w; do
    log "$s  JOB_DROP_UNEMP=1 (canonical sample)"
    JOB_DROP_UNEMP=1 python "scripts/$s.py" > "logs/${s%%_*}_B_noUnemp.log" 2>&1
  done
fi

if [[ "$what" == replay || "$what" == all ]]; then
  for seed in 8 9 10; do
    log "120_replay_edu seed $seed"
    python scripts/120_replay_edu.py 0.959 0.252 2.18 1.714 "$seed" > "logs/120_B_seed$seed.log" 2>&1
  done
fi
log "all done"
