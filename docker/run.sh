#!/bin/bash
# Ephemeral container with the repo at /repo and the Neuron device, if any.
#   ./docker/run.sh "<cmd>"        one command, device stack
#   ./docker/run.sh --sim "<cmd>"  CPU simulator stack, no devices
#   e.g. ./docker/run.sh "python -m pytest -q"
set -euo pipefail
IMAGE=cs598ape-nki-llama3.2-1b:latest
ROOT=$(cd "$(dirname "$0")/.." && pwd)

# simulator venv, or the device stack with the device if present
opts=()
if [ "${1:-}" = --sim ]; then
  shift
  opts=(-e PATH=/opt/venv-sim/bin:/usr/local/bin:/usr/bin:/bin)
elif [ -e /dev/neuron0 ]; then
  opts=(--device=/dev/neuron0)
fi
# a command is required, and the image built
: "${1:?usage: ./docker/run.sh [--sim] \"<cmd>\"}"
docker image inspect "$IMAGE" > /dev/null 2>&1 || { echo "no $IMAGE: run scripts/setup.sh" >&2; exit 1; }

# run as the host user, with the repo mounted, COMPILE passed through
exec docker run --rm "${opts[@]}" --user "$(id -u):$(id -g)" -e HOME=/tmp -e USER \
  -e PYTHONUNBUFFERED=1 -e COMPILE -v "$ROOT:/repo" -w /repo "$IMAGE" bash -c "$*"
