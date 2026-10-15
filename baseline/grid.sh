#!/bin/bash
# Benchmark grid for one sampler: batch {1,4} x context {1K, 8K, 32K}, smallest first.
#   baseline/grid.sh [dynamic|greedy]
# Skips configs that already have a result and waits while any process holds a NeuronCore.
# 32K builds come from sprc, so those points go through run_precompiled.sh.
D=$(cd "$(dirname "$0")" && pwd)
source "$D/env.sh"
sampler=${1:-dynamic}
suffix=$([ "$sampler" = dynamic ] || echo "_$sampler")
for seq in 1024 8192 32768; do
  for b in 1 4; do
    tag=b${b}_s${seq}_g128_tp2$suffix
    [ -f "$WORK/results/$tag.json" ] && { echo "skip $tag"; continue; }
    until "$D/cores_free.sh" >/dev/null; do echo "$(date +%T) cores busy, waiting"; sleep 60; done
    echo "$(date +%T) start $tag"
    log=$WORK/logs/bench_$tag.log
    cmd=(python "$D/bench.py" --batch $b --seq-len $seq --sampler "$sampler")
    if [ $seq = 32768 ]; then "$D/run_precompiled.sh" "$log" "${cmd[@]}"; else "${cmd[@]}" > "$log" 2>&1; fi
    echo "$(date +%T) end $tag rc=$? $(grep '\[bench\]' "$log" | cut -c1-300)"
  done
done
echo GRID_DONE
