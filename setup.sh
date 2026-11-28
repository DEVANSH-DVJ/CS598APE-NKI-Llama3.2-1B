#!/bin/bash
# Create the project venv on a trn1 instance (Neuron driver and runtime preinstalled).
#   ./setup.sh <venv dir>          e.g. ./setup.sh ~/venv
set -euo pipefail
venv=${1:?usage: ./setup.sh <venv dir>}
cd "$(dirname "$0")"

# create the venv and install the requirements
python3 -m venv "$venv"
"$venv/bin/pip" install -U pip wheel
"$venv/bin/pip" install -r requirements.txt

# check the imports, venv active for torch_neuronx
source "$venv/bin/activate"
python -c 'import neuronxcc.nki, torch_neuronx, vllm; print("imports ok", vllm.__version__)'
