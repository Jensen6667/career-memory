#!/bin/bash
#SBATCH --job-name=sampleB
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=4:00:00
#SBATCH --output=logs/sbatch_136_%j.out
#SBATCH --error=logs/sbatch_136_%j.err
# Experiment B shard extraction. Submit one job per shard:
#   for t in b1 b2 b3; do sbatch --export=ALL,TAG=$t scripts/136_sample_b.slurm; done
# TAG -> 95F parts: b1 = 2,3   b2 = 4,5   b3 = 6,7
set -e
cd /scratch/USER/shared/job_shared
export PATH="$HOME/.local/bin:$PATH"
case "$TAG" in
  b1) PA=2; PB=3 ;;
  b2) PA=4; PB=5 ;;
  b3) PA=6; PB=7 ;;
  *) echo "TAG must be b1/b2/b3 (got '$TAG')"; exit 1 ;;
esac
mkdir -p "outputs/107_canonical_$TAG" .duckdb_tmp logs
sed -e "s/__TAG__/$TAG/g" -e "s/__PA__/$PA/g" -e "s/__PB__/$PB/g" \
    scripts/136_sample_b_extract.sql > "outputs/107_canonical_$TAG/extract_$TAG.sql"
echo "=== 136 $TAG (parts $PA,$PB) start $(date) node $(hostname) ==="
duckdb < "outputs/107_canonical_$TAG/extract_$TAG.sql"
echo "=== done $(date) ==="
ls -lh "outputs/107_canonical_$TAG/"
