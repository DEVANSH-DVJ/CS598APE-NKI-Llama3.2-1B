#!/bin/bash
# Throwaway simulator container with the repo at /workspace.
#   ./docker/run.sh                interactive shell
#   ./docker/run.sh "<cmd>"        one command, e.g. ./docker/run.sh "python -m pytest -q"
set -euo pipefail
IMAGE=cs598ape-nki-sim:latest
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TTY=()
[ -t 0 ] && [ -t 1 ] && TTY=(-it)
CMD=(bash)
[ $# -gt 0 ] && CMD=(bash -c "$*")
exec docker run --rm "${TTY[@]}" --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$ROOT:/workspace" -w /workspace "$IMAGE" "${CMD[@]}"
