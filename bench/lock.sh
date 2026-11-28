#!/bin/bash
# Run a command holding the NeuronCore lock once no process holds a core.
set -euo pipefail

# --no-compile: abort if the command starts a compile
no_compile=0
if [ "${1:-}" = --no-compile ]; then
  no_compile=1
  shift
fi

# find the NeuronCore devices
shopt -s nullglob
devs=(/dev/neuron*)
if [ ${#devs[@]} -eq 0 ]; then
  echo '[lock] no /dev/neuron* device' >&2
  exit 1
fi

# take the lock, then wait until no process holds a core
exec 9> "${NEURON_LOCK:-/tmp/neuron.lock}"
flock -x 9
while fuser -s "${devs[@]}"; do
  sleep 20
done

# own process group, killed whenever lock.sh exits
setsid "$@" &
pid=$!
trap 'kill -KILL -- -$pid 2> /dev/null || true' EXIT
trap 'exit 143' INT TERM

# watch the command for a compile until it exits
while kill -0 $pid 2> /dev/null; do
  if [ $no_compile = 1 ] && pgrep -g $pid -f 'neuronx-cc compile' > /dev/null; then
    echo '[lock] a compile started, aborted' >&2
    exit 1
  fi
  sleep 3
done
wait $pid
