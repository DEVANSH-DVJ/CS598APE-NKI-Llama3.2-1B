#!/bin/bash
# Build the simulator image, or replace it with --rebuild.
set -euo pipefail
IMAGE=cs598ape-nki-sim:latest
cd "$(dirname "$0")"

# keep an existing image unless --rebuild
if docker image inspect "$IMAGE" > /dev/null 2>&1 && [ "${1:-}" != --rebuild ]; then
  echo "$IMAGE exists; pass --rebuild to replace it"
  exit 0
fi

# build the image
docker build -t "$IMAGE" .
