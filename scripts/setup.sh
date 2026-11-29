#!/bin/bash
# Build the image, download the weights and, on a device, the builds.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== Building the image"
docker/build.sh

echo "=== Weights into data/models/Llama-3.2-1B"
docker/run.sh "hf download unsloth/Llama-3.2-1B --local-dir data/models/Llama-3.2-1B"

# builds only where a device runs them
[ -e /dev/neuron0 ] || exit 0
URL=https://github.com/DEVANSH-DVJ/CS598APE-NKI-Llama3.2-1B/releases/download/v1.0
echo "=== Builds into data/neffs"
for file in SHA256SUMS neffs-b{1,4}-s{1024,2048,4096,8192,16384,32768}.tar.gz; do
  # a local file in data/ first
  [ -e "data/$file" ] || { curl -fL --retry 3 -o "data/$file.part" "$URL/$file" && mv "data/$file.part" "data/$file"; }
done
(cd data && sha256sum -c SHA256SUMS)
for file in data/neffs-*.tar.gz; do tar -xzf "$file" -C data; done
