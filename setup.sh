#!/bin/bash
# Create the project venv on a trn1 instance (Neuron driver and runtime preinstalled).
#   ./setup.sh <venv dir>          e.g. ./setup.sh ~/venv
set -euo pipefail
VENV=${1:?usage: ./setup.sh <venv dir>}
cd "$(dirname "$0")"
python3 -m venv "$VENV"
"$VENV/bin/pip" install -U pip wheel
"$VENV/bin/pip" install -r requirements.txt
# torch_neuronx runs a helper from the venv bin on import
source "$VENV/bin/activate"
python -c 'import neuronxcc.nki, torch_neuronx, vllm; print("imports ok", vllm.__version__)'
