# Environment for every bench run, sourced by the scripts.

# the data directory and the activated venv
export DATA_DIR=${DATA_DIR:-$HOME}
if [ -n "${VENV:-}" ]; then
  source "$VENV/bin/activate"
fi
: "${VIRTUAL_ENV:?activate the venv made by setup.sh, or set VENV}"

# patch hook in every Python process, repo packages importable
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH=$root/hook:$root
export NEURON_PLATFORM_TARGET_OVERRIDE=trn1

# Neuron Explorer and libnrt copied to a host without a device
export PATH=$PATH:$DATA_DIR/bin
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$DATA_DIR/lib

# caches and temp files under DATA_DIR
export HF_HOME=$DATA_DIR/hf
export VLLM_CACHE_ROOT=$DATA_DIR/cache/vllm
export NXDI_CHECKPOINT_CACHE=$DATA_DIR/cache/checkpoints
export NEURON_COMPILE_CACHE_URL=$DATA_DIR/cache/neuron-compile-cache
export PIP_CACHE_DIR=$DATA_DIR/cache/pip
export TMPDIR=$DATA_DIR/tmp

# vLLM runs models through NxDI
export VLLM_NEURON_FRAMEWORK=neuronx-distributed-inference

# make the temp and log dirs
mkdir -p "$TMPDIR" "$DATA_DIR/logs"
