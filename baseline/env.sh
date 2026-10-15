# Environment for every baseline run on the instance: source baseline/env.sh
# WORK is the state dir (models, caches, profiles, analysis, results, logs), default $HOME.
# Needs the venv made by ../setup.sh, either active or named by VENV.
export WORK=${WORK:-$HOME}
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; fi
: "${VIRTUAL_ENV:?activate the venv made by setup.sh, or set VENV}"
export HF_HOME=$WORK/hf
export VLLM_CACHE_ROOT=$WORK/cache/vllm
export NXDI_CHECKPOINT_CACHE=$WORK/cache/checkpoints
export NEURON_COMPILE_CACHE_URL=$WORK/cache/neuron-compile-cache
export PIP_CACHE_DIR=$WORK/cache/pip
export TMPDIR=$WORK/tmp
export VLLM_NEURON_FRAMEWORK=neuronx-distributed-inference
mkdir -p "$TMPDIR" "$WORK/logs"
