#!/bin/bash
# Throwaway simulator container with the repo at /repo.
#   ./docker/run.sh                interactive shell
#   ./docker/run.sh "<cmd>"        one command, e.g. ./docker/run.sh "python -m pytest -q"
set -euo pipefail
IMAGE=cs598ape-nki-sim:latest
ROOT=$(cd "$(dirname "$0")/.." && pwd)

# a terminal only when stdin and stdout are one
tty=()
[ -t 0 ] && [ -t 1 ] && tty=(-it)

# a shell, or the one command given
cmd=(bash)
[ $# -gt 0 ] && cmd=(bash -c "$*")

# run as the host user, with the repo mounted
exec docker run --rm "${tty[@]}" --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$ROOT:/repo" -w /repo "$IMAGE" "${cmd[@]}"
