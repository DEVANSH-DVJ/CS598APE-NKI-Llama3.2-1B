#!/bin/bash
#SBATCH --partition=debug
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --time=00:30:00
#SBATCH --job-name=trn1-sum
#SBATCH --output=logs/sum_%j.log
# Engine summary only, of one graph fetched by fetch.sh; submit from $SPRC_WORK.
#   sbatch summary_job.sh <profile_dir> <graph> <out_tag>    e.g. b1_s32768_tp2_prefill prefill b1_s32768_tp2
# Writes results/summary_<graph>_<out_tag>.json and prints its event and instruction counts.
set -euo pipefail
W=${SPRC_WORK:?source baseline/sprc/env.sh before sbatch}
export LD_LIBRARY_PATH=$W/lib
ntff=$(ls $W/profiles/$1/*_vnc_0.ntff); neff=$(ls $W/profiles/$1/neff_*.neff)
out=$W/results/summary_$2_$3.json
/usr/bin/time -f "summary: %e s, %M KB peak" $W/bin/neuron-explorer view -n $neff -s $ntff --output-format summary-json > $out
python3 - $out <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
s = s[0] if isinstance(s, list) else s
s = next(iter(s.values())) if len(s) == 1 else s
print({k: s.get(k) for k in s if k == 'event_count' or k.endswith('instruction_count') or k.startswith('total_')})
PY
