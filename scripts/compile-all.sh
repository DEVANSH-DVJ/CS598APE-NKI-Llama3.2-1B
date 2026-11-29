#!/bin/bash
# Every shipped cell into data/neffs/, in parallel on a host without a device.
#   scripts/compile-all.sh ["seq_len ..."] [budget_gb]
set -euo pipefail
cd "$(dirname "$0")/.."
IMAGE=cs598ape-nki-llama3.2-1b:latest
LOGS=data/logs/compile
mkdir -p data/neffs "$LOGS"

# memory cap per build by context, GB, above its peak RSS
declare -A CAP=([1024]=6 [2048]=6 [4096]=6 [8192]=8 [16384]=24 [32768]=82)
# batch,context overrides
CAP+=([4,32768]=117)
# memory budget across builds, GB, default available less 20
avail=$(free -g | awk '/^Mem:/{print $7}')
# contexts to build, default all
SEQS=" ${1:-1024 2048 4096 8192 16384 32768} "
BUDGET=${2:-$((avail - 20 < 220 ? avail - 20 : 220))}
echo "[compile] budget ${BUDGET} GB of ${avail} GB available"

# one cell per line: config batch seq_len
cells() {
  cat <<'EOF'
nxdi-default 1 1024
nxdi-default 1 2048
nxdi-default 1 4096
nxdi-default 1 8192
nxdi-default 1 16384
nxdi-default 1 32768
nxdi-default 4 1024
nxdi-default 4 2048
nxdi-default 4 4096
nxdi-default 4 8192
nxdi-default 4 16384
nxdi-default 4 32768
nxdi-topk 1 1024
nxdi-topk 1 2048
nxdi-topk 1 4096
nxdi-topk 1 8192
nxdi-topk 1 16384
nxdi-topk 1 32768
nxdi-topk 4 1024
nxdi-topk 4 2048
nxdi-topk 4 4096
nxdi-topk 4 8192
nxdi-topk 4 16384
nxdi-topk 4 32768
nxdi-tuned 1 1024
nxdi-tuned 1 2048
nxdi-tuned 1 4096
nxdi-tuned 1 8192
nxdi-tuned 1 16384
nxdi-tuned 1 32768
nxdi-tuned 4 1024
nxdi-tuned 4 2048
nxdi-tuned 4 4096
nxdi-tuned 4 8192
nxdi-tuned 4 16384
nxdi-tuned 4 32768
ours 1 1024
ours 1 2048
ours 1 4096
ours 1 8192
ours 1 16384
ours 1 32768
ours 4 1024
ours 4 2048
ours 4 4096
ours 4 8192
ours 4 16384
attn 1 8192
attn 1 32768
attn 4 8192
attn 4 32768
attn-prefill 1 32768
lmhead 1 32768
mlp 1 32768
ours-kvwrite 4 32768
attn-v2 1 8192
attn-v2 1 32768
attn-v2 4 8192
attn-v2 4 32768
attn-v3 1 8192
attn-v3 1 32768
attn-v3 4 8192
attn-v3 4 32768
EOF
}

# largest first, each in its own capped container
declare -A mem name
used=0
while read -r config batch seq; do
  cell=${config}_b${batch}_s${seq}
  [[ $SEQS == *" $seq "* ]] && [ ! -e "data/neffs/$cell/model.pt" ] || continue
  # skip a cell already compiling
  [ -z "$(docker ps -q -f name="^cs598ape-compile-$cell$")" ] || continue
  cap=${CAP[$batch,$seq]:-${CAP[$seq]}}
  ((cap <= BUDGET)) || { echo "[compile] $cell: ${cap} GB cap over ${BUDGET} GB budget" >&2; exit 1; }
  # wait for room in the budget
  while ((used + cap > BUDGET)); do
    wait -n -p pid || echo "[compile] FAILED ${name[$pid]}"
    used=$((used - mem[$pid]))
  done
  # wait up to an hour for the shared host to have room
  for ((i = 0; $(free -g | awk '/^Mem:/{print $7}') < cap + 20; i++)); do
    ((i < 120)) || { echo "[compile] $cell: host short of $((cap + 20)) GB" >&2; exit 1; }
    sleep 30
  done
  echo "[compile] start $cell, ${cap} GB cap, $(date +%T)"
  docker run --rm --name "cs598ape-compile-$cell" --memory="${cap}g" --memory-swap="${cap}g" \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -e USER="$(whoami)" -e PYTHONUNBUFFERED=1 \
    -v /usr/bin/time:/usr/bin/time:ro -v "$PWD:/repo" -w /repo "$IMAGE" \
    bash -c "/usr/bin/time -v python run/compile.py $config $batch $seq; rc=\$?
      echo cgroup memory.peak \$(cat /sys/fs/cgroup/memory.peak); exit \$rc" > "$LOGS/$cell.log" 2>&1 &
  mem[$!]=$cap name[$!]=$cell used=$((used + cap))
done < <(cells | sort -k3,3nr)

# drain the rest
while ((used > 0)); do
  wait -n -p pid || echo "[compile] FAILED ${name[$pid]}"
  used=$((used - mem[$pid]))
done
echo "[compile] done, logs in $LOGS"
