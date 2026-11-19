#!/bin/bash
# One bench.py run per variant line "name|override JSON[|VAR=value ...]", under the NeuronCore lock.
#   opt/sweep.sh <variants file> <batch> <seq_len> <out dir> [extra bench.py args]
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
source "$here/baseline/env.sh"
variants=$1; batch=$2; seq=$3; out=$4; shift 4
limit=${LIMIT:-1800}
export PYTHONPATH=$here/opt/hook:$here${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$out"
while IFS='|' read -r name json envs; do
  [ -z "$name" ] || [ "${name:0:1}" = '#' ] && continue
  v=$([ "$name" = base ] && echo '' || echo "$name")
  res="$out/b${batch}_s${seq}_${name}.json"; log="$out/b${batch}_s${seq}_${name}.log"
  [ -s "$res" ] && { echo "skip $name (done)"; continue; }
  until "$here/baseline/cores_free.sh"; do echo "cores busy, waiting"; sleep 60; done
  echo "$(date +%T) start $name $json $envs"
  eval "envs_arr=($envs)"
  setsid env "${envs_arr[@]}" timeout -k 30 "$limit" python "$here/baseline/bench.py" --batch "$batch" --seq-len "$seq" \
    --variant "$v" --override "$json" --out "$res" "$@" > "$log" 2>&1 < /dev/null &
  pid=$!; wait $pid; rc=$?
  kill -KILL -- -$pid 2>/dev/null; sleep 5
  if [ -s "$res" ]; then
    echo "$(date +%T) done  $name: $(python -c "import json,sys;d=json.load(open(sys.argv[1]));print('ttft %.1f ms  tpot %.2f ms  %s'%(d['ttft_s']*1e3,d['tpot_ms'],repr(d['check_text'][:40])))" "$res")"
  else
    echo "$(date +%T) FAIL  $name rc=$rc: $(grep -E 'Error|error:|assert' "$log" | grep -v -i warn | tail -1 | cut -c1-220)"
  fi
done < "$variants"
