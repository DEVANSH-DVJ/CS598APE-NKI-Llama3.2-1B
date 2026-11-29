#!/bin/bash
# Three configs at batch 1, context 32K, on device.
set -euo pipefail
cd "$(dirname "$0")/.."

[ -e /dev/neuron0 ] || { echo 'needs a Neuron device' >&2; exit 1; }

# run dir and log, timestamped
NAME=lite_run_$(date +%Y%m%d_%H%M%S)
RUN=plots/$NAME
exec > >(tee -a "$NAME.log") 2>&1

for config in nxdi-default nxdi-tuned ours; do
  echo "=== Latency: $config batch 1 context 32768"
  docker/run.sh "python run/latency.py $config 1 32768 $RUN/csv/latency.csv"
done

echo "=== Figures and tables into $RUN/pdf"
docker/run.sh --sim "plots/reference_plots.sh $RUN/csv $RUN/pdf"

echo "=== Done: $RUN (log $NAME.log)"
