#!/bin/bash
# Release archives of data/neffs/, one per batch and context, into data/.
set -euo pipefail
cd "$(dirname "$0")/../data"

for batch in 1 4; do
  for seq in 1024 2048 4096 8192 16384 32768; do
    echo "=== neffs-b$batch-s$seq.tar.gz"
    # ours-kvwrite replaces ours at batch 4, 32K
    tar -czf "neffs-b$batch-s$seq.tar.gz" --exclude=neffs/ours_b4_s32768 neffs/*_b${batch}_s${seq}
  done
done
