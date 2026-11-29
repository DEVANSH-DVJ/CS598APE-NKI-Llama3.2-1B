#!/bin/bash
# Every report experiment on device, from the builds in data/neffs/.
#   full.sh [--tuning] [--latency] [--kernels] [--versions] [--accuracy] [--compile]
set -euo pipefail
cd "$(dirname "$0")/.."

tuning='' latency='' kernels='' versions='' accuracy=''
for arg in "$@"; do
  case $arg in
    --tuning) tuning=1 ;;
    --latency) latency=1 ;;
    --kernels) kernels=1 ;;
    --versions) versions=1 ;;
    --accuracy) accuracy=1 ;;
    # recompile cells up to 4K
    --compile) export COMPILE=1 ;;
    *) echo "unknown flag: $arg" >&2; exit 1 ;;
  esac
done
# all sections when none chosen
[ "$tuning$latency$kernels$versions$accuracy" ] || tuning=1 latency=1 kernels=1 versions=1 accuracy=1

[ -e /dev/neuron0 ] || { echo 'needs a Neuron device' >&2; exit 1; }

# run dir and log, timestamped
NAME=full_run_$(date +%Y%m%d_%H%M%S)
RUN=plots/$NAME
exec > >(tee -a "$NAME.log") 2>&1

CONTEXTS='1024 2048 4096 8192 16384 32768'

# one latency row: config batch context file
row() {
  echo "=== Latency: $1 batch $2 context $3"
  docker/run.sh "python run/latency.py $1 $2 $3 $RUN/csv/$4"
}

# cell config: ours-kvwrite for ours at batch 4, 32K
cfg() { [ "$1 $2 $3" = 'ours 4 32768' ] && echo ours-kvwrite || echo "$1"; }

if [ "$tuning" ]; then
  echo "=== NxDI tuning: figures 2, 3"
  for config in nxdi-default nxdi-topk nxdi-tuned; do
    for batch in 1 4; do
      for seq in $CONTEXTS; do row $config $batch $seq tuning.csv; done
    done
  done
fi
if [ "$latency" ]; then
  echo "=== Latency sweep: figure 7, table 3"
  for config in nxdi-default nxdi-tuned ours; do
    for batch in 1 4; do
      for seq in $CONTEXTS; do row "$(cfg $config $batch $seq)" $batch $seq latency.csv; done
    done
  done
fi
if [ "$kernels" ]; then
  echo "=== Kernel build-up: table 1"
  for config in nxdi-tuned attn attn-prefill lmhead mlp ours; do row $config 1 32768 kernels.csv; done
fi
if [ "$versions" ]; then
  echo "=== Decode attention versions: figure 5"
  for config in nxdi-tuned attn-v2 attn-v3 attn; do
    for batch in 1 4; do
      for seq in 8192 32768; do
        echo "=== Step: $config batch $batch context $seq"
        docker/run.sh "python run/step.py $config $batch $seq $RUN/csv/versions.csv"
      done
    done
  done
fi
if [ "$accuracy" ]; then
  echo "=== Greedy replies: table 5"
  for config in nxdi-default nxdi-tuned ours; do
    for batch in 1 4; do
      c=$(cfg $config $batch 32768)
      echo "=== Accuracy: $c batch $batch context 32768"
      docker/run.sh "python run/accuracy.py $c $batch 32768 $RUN/csv/replies.txt"
    done
  done
fi

echo "=== Figures and tables into $RUN/pdf"
docker/run.sh --sim "plots/reference_plots.sh $RUN/csv $RUN/pdf"

echo "=== Done: $RUN (log $NAME.log)"
