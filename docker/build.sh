#!/bin/bash
# Build the simulator image; --rebuild replaces an existing one.
set -euo pipefail
IMAGE=cs598ape-nki-sim:latest
cd "$(dirname "$0")"
if docker image inspect "$IMAGE" >/dev/null 2>&1 && [ "${1:-}" != --rebuild ]; then
  echo "$IMAGE exists; pass --rebuild to replace it"
  exit 0
fi
docker build -t "$IMAGE" .
