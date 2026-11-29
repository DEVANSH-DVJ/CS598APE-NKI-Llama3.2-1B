#!/bin/bash
# Every report figure and table from one data dir.
# reference_plots.sh [data dir] [out dir], out defaults to data
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
data=${1:-$here/paper_data}
out=${2:-$data}
mkdir -p "$out"

for script in "$here"/figure-*.py "$here"/table-*.py; do
  echo "== $(basename "$script")"
  python3 "$script" "$data" "$out"
done
