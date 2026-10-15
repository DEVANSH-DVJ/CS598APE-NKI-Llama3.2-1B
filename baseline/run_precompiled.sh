#!/bin/bash
# Run a bench.py or capture.py command on a build compiled on sprc, and abort if the plugin starts
# compiling anyway (a 32K compile needs more host RAM than the instance has and hangs it).
#   baseline/run_precompiled.sh <log> python baseline/bench.py --batch 1 --seq-len 32768
# Any neuronx-cc compile on the host counts, including other users'.
source "$(dirname "$0")/env.sh"
log=$1; shift
setsid "$@" > "$log" 2>&1 < /dev/null &
pid=$!
while kill -0 $pid 2>/dev/null; do
  if pgrep -f "neuronx-cc compile" > /dev/null; then
    kill -TERM -- -$pid; sleep 5; kill -KILL -- -$pid 2>/dev/null
    echo "ABORTED: artifacts did not load and the plugin started compiling" | tee -a "$log"; exit 1
  fi
  sleep 3
done
wait $pid
