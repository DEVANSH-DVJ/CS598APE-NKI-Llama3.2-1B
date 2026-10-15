#!/bin/bash
#SBATCH --partition=main
#SBATCH --cpus-per-task=8
#SBATCH --mem=300G
#SBATCH --time=01:00:00
#SBATCH --job-name=trn1-attr
#SBATCH --output=logs/attr_%j.log
# Engine summary and operator split of one graph too large for the instance; submit from $SPRC_WORK.
#   sbatch attribute_job.sh <profile_dir> <graph> [<out_tag>]    e.g. b1_s8192_tp2_prefill prefill b1_s8192_tp2
# Reads profiles/<profile_dir>/ (one graph, from fetch.sh); writes results/summary_<graph>_<out_tag>.json
# and results/<graph>_<out_tag>_*.csv (out_tag defaults to profile_dir).
set -euo pipefail
W=${SPRC_WORK:?source baseline/sprc/env.sh before sbatch}
tag=$1; graph=$2; out=${3:-$1}
T=/tmp/$USER/trn1-$SLURM_JOB_ID; mkdir -p $T; trap 'rm -rf $T' EXIT
export LD_LIBRARY_PATH=$W/lib
ntff=$(ls $W/profiles/$tag/*_vnc_0.ntff); neff=$(ls $W/profiles/$tag/neff_*.neff)
# Source paths recorded on the instance resolve in this conda env (same package pins).
site=lib/python3.12/site-packages
echo "$(date +%T) summary + export $ntff on $(hostname)"
/usr/bin/time -f "summary: %e s, %M KB peak" $W/bin/neuron-explorer view -n $neff -s $ntff --output-format summary-json > $W/results/summary_${graph}_${out}.json
/usr/bin/time -f "export: %e s, %M KB peak" $W/bin/neuron-explorer view -n $neff -s $ntff --output-format json --output-file $T/trace.json
ls -la $T/trace.json
/usr/bin/time -f "attribute: %e s, %M KB peak" python3 $BASELINE/attribute.py $T/trace.json --out-prefix $W/results/${graph}_${out} \
  --remap $TRN1_VENV/$site=$CONDA_PREFIX/$site
echo "$(date +%T) done"
