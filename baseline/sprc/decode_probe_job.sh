#!/bin/bash
#SBATCH --partition=debug
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --job-name=trn1-probe
#SBATCH --output=logs/probe_%j.log
# Decode instructions by engine, category and opcode, of decode graphs fetched by fetch.sh; submit from $SPRC_WORK.
#   sbatch decode_probe_job.sh [--dma] <tag>...    e.g. b1_s32768_tp2, read from profiles/<tag>_decode/
# Writes results/decode_probe/<tag>.csv, or with --dma the GpSimd DMA detail of every tag to
# results/decode_probe/gpsimd_dma_detail.log.
set -euo pipefail
W=${SPRC_WORK:?source baseline/sprc/env.sh before sbatch}
dma=; if [ "${1:-}" = --dma ]; then dma=1; shift; fi
export LD_LIBRARY_PATH=$W/lib
T=/tmp/$USER/probe-$SLURM_JOB_ID; mkdir -p $T; trap 'rm -rf $T' EXIT
P=$W/results/decode_probe
site=lib/python3.12/site-packages
if [ -n "$dma" ]; then : > $P/gpsimd_dma_detail.log; fi
for tag in "$@"; do
  dir=$W/profiles/${tag}_decode
  echo "== $tag $(date +%T)"
  /usr/bin/time -f "export: %e s, %M KB" $W/bin/neuron-explorer view -n $(ls $dir/neff_*.neff) -s $(ls $dir/*_vnc_0.ntff) \
    --output-format json --output-file $T/t.json
  if [ -n "$dma" ]; then
    { echo "== $tag"; python3 $BASELINE/decode_probe.py $T/t.json --dma; } >> $P/gpsimd_dma_detail.log
  else
    python3 $BASELINE/decode_probe.py $T/t.json --out $P/$tag.csv --remap $TRN1_VENV/$site=$CONDA_PREFIX/$site
  fi
  rm -f $T/t.json
done
