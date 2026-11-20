#!/bin/bash
# Run a command holding the NeuronCore lock, once no other process holds the cores.
here=$(cd "$(dirname "$0")/.." && pwd)
exec 9> "${NEURON_LOCK:-$HOME/yikang/neuron.lock}"
flock -x 9
until "$here/baseline/cores_free.sh" > /dev/null; do sleep 20; done
exec "$@"
