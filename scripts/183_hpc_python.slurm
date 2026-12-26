#!/bin/bash
#SBATCH --job-name=feas183
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=interactive
#SBATCH --cpus-per-task=24
#SBATCH --mem=180G
#SBATCH --time=06:00:00
#SBATCH --output=logs/sbatch_183py_%j.out
#SBATCH --error=logs/sbatch_183py_%j.err

# Python scripts of 183_feasible_pipeline.sh on the cluster, one after another, in the site container pytorch-2.0.1.sif
# (Python 3.10, numpy 1.22, pandas 1.5, pyarrow 11, scipy 1.11, matplotlib 3.7; no duckdb module, nothing installed).
# Used for the bootstrap over workers (159: four hours on the local machine with four processes) and for the three
# further samples (108 + 126). The interactive partition allows 24 cores and 216 GB per user in total.
# usage: cd /scratch/USER/shared/job_shared && sbatch scripts/183_hpc_python.slurm 159_kernel_bootstrap
#        sbatch --export=ALL,JOB_SAMPLE=_b1 --cpus-per-task=5 --mem=40G scripts/183_hpc_python.slurm 108_canonical_fits 126_boomerang_or
# platform checks (must reproduce the tables of the local runs from the same inputs):
#        sbatch --export=ALL,JOB_OUTPUTS_DIR=tmp/platform_check_159,JOB_NBOOT=2,JOB_NPROC=3 --cpus-per-task=4 --mem=48G \
#               scripts/183_hpc_python.slurm 159_kernel_bootstrap
#        sbatch --export=ALL,JOB_SAMPLE=_b1,JOB_OUTPUTS_DIR=tmp/platform_check_b,JOB_DROP_BLOCKED=0 --cpus-per-task=5 --mem=40G \
#               scripts/183_hpc_python.slurm 108_canonical_fits 126_boomerang_or
module load apptainer
set -euo pipefail
cd /scratch/USER/shared/job_shared
export JOB_SHARED_ENV=hpc PYTHONUTF8=1 MPLBACKEND=Agg
export JOB_DROP_BLOCKED="${JOB_DROP_BLOCKED:-1}"
export JOB_OUTPUTS_DIR="${JOB_OUTPUTS_DIR:-outputs_feasible}"
export JOB_NPROC="${JOB_NPROC:-$((SLURM_CPUS_PER_TASK - 2))}"
export OMP_NUM_THREADS="${JOB_THREADS:-1}" OPENBLAS_NUM_THREADS="${JOB_THREADS:-1}" MKL_NUM_THREADS="${JOB_THREADS:-1}"
echo "=== node $(hostname), start $(date), scripts $*, outputs $JOB_OUTPUTS_DIR, sample '${JOB_SAMPLE:-}', drop blocked $JOB_DROP_BLOCKED, processes $JOB_NPROC, threads $OMP_NUM_THREADS ==="
for s in "$@"; do
  echo "--- $s $(date +%T)"
  apptainer exec -B /scratch/USER /share/resources/containers/singularity/pytorch-2.0.1.sif python "scripts/$s.py"
done
echo "=== end $(date) ==="
