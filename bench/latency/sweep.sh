#!/bin/bash
# One latency.py run per variant, each under the NeuronCore lock.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
source "$ROOT/bench/env.sh"

# --no-compile: passed on to lock.sh
lock=("$ROOT/bench/lock.sh")
if [ "${1:-}" = --no-compile ]; then
  lock+=(--no-compile)
  shift
fi

# batch, seq_len, then the variants
batch=$1
seq_len=$2
shift 2

# one locked run per variant, each to its own log
failed=0
for v in "$@"; do
  log=$DATA_DIR/logs/latency_b${batch}_s${seq_len}_$v.log
  echo "[sweep] $(date +%T) start $v, log $log"
  rc=0
  "${lock[@]}" python -u -m bench.latency.latency --batch "$batch" --seq-len "$seq_len" \
    --variant "$v" > "$log" 2>&1 || rc=$?

  # print the row, or the failure
  if [ $rc = 0 ]; then
    echo "[sweep] $(date +%T) done $(grep '^\[latency\]' "$log")"
  else
    echo "[sweep] $(date +%T) FAIL $v, rc $rc"
    failed=1
  fi
done
exit $failed
