#!/bin/bash
# 183_feasible_pipeline.sh : rerun every estimate that rests on choice sets, leaving out the industries a switch
# could not be recorded as entering (182_blocked_pairs.sql; utils/blocked.py).
# The scripts run with JOB_OUTPUTS_DIR=outputs_feasible and JOB_DROP_BLOCKED=1: they read and write under
# outputs_feasible/, a copy of outputs_clean/ plus the inputs of the memory-kernel scripts from outputs/.
# Tables that do not rest on choice sets are the copies and stay as they were.
#   usage: bash scripts/183_feasible_pipeline.sh <stage> [sample tag]
#   stages: seed | memory [tag] | memory2 | bsummary | kernel1 | kernel2 | kernel3 | kernel4 | nulls | one <script> [tag]
#   sample tag for memory: '' (canonical), _b1, _b2, _b3
set -e
cd "$(dirname "$0")/.."
export JOB_OUTPUTS_DIR=outputs_feasible JOB_DROP_BLOCKED=1 PYTHONUTF8=1
O=outputs_feasible
L=logs/feasible; mkdir -p "$L"
stage="${1:-}"; tag="${2:-}"
log() { echo "=== $(date '+%F %T') $*"; }
run() { local s="$1"; shift; log "$s $* (JOB_SAMPLE='$tag')"
        JOB_SAMPLE="$tag" python "scripts/$s.py" "$@" > "$L/${s}${tag}.log" 2>&1 || { echo "FAILED: $s$tag (see $L/${s}${tag}.log)"; return 1; }; }

if [[ "$stage" == seed ]]; then
  [[ -d $O ]] || cp -r outputs_clean $O
  for d in 145_spells 148_nulls 135_heterogeneity_clean; do [[ -d $O/$d ]] || cp -r outputs/$d $O/$d; done
  log "seeded"; ls $O | wc -l
fi

if [[ "$stage" == one ]]; then        # a single script, e.g. one 174_kernel_law_figure
  tag="${3:-}"; run "$2"
  log "$2 done ($tag)"
fi

if [[ "$stage" == memory ]]; then     # return odds ratios on the canonical sample or one of the three further samples
  run 108_canonical_fits
  run 126_boomerang_or
  log "memory done ($tag)"
fi

if [[ "$stage" == memory2 ]]; then    # the other tables of the returns section (canonical sample)
  run 142_return_shares
  run 109_model_joint
  run 173_recorded_exit_fit
  run 128_controls_noboom
  run 169_role_memory_tables
  log "memory2 done"
fi

if [[ "$stage" == bsummary ]]; then   # the three further samples side by side (needs memory for all four tags)
  run 138_b_summary
  log "bsummary done"
fi

if [[ "$stage" == kernel1 ]]; then    # choice sets of the kernel and the 15 bands of years away
  run 147_kernel_empirical
  log "kernel1 done"
fi

if [[ "$stage" == kernel2 ]]; then    # functional forms, constants, one exponent, what follows from the fitted forms
  run 149_kernel_fit
  log "149_kernel_fit JOB_OFFSETS=1"
  JOB_OFFSETS=1 python scripts/149_kernel_fit.py > "$L/149_kernel_fit_offsets.log" 2>&1
  run 150_kernel_one_exponent
  run 151_kernel_exploration
  run 166_kernel_prediction
  log "kernel2 done"
fi

if [[ "$stage" == kernel3 ]]; then    # by group, by industry, the two grids
  run 162_kernel_by_group
  run 167_kernel_by_industry
  run 177_kernel_grid
  run 179_kernel_grid_sqrt2
  log "kernel3 done"
fi

if [[ "$stage" == kernel4 ]]; then    # bootstrap over workers, then the 24 cells against the law
  run 159_kernel_bootstrap
  run 174_kernel_law_figure
  log "kernel4 done"
fi

if [[ "$stage" == nulls ]]; then      # the two tests on all workers: the SQL half runs on the cluster first
  # sbatch scripts/148_nulls_feasible.slurm there, then copy outputs_feasible/148_nulls/*_part_* (not blk_part_*) here
  JOB_NULLS_WORKERS="${JOB_NULLS_WORKERS:-2}" python scripts/148_nulls.py > "$L/148_nulls.log" 2>&1 || { echo "FAILED: 148_nulls"; exit 1; }
  log "nulls done"
fi
