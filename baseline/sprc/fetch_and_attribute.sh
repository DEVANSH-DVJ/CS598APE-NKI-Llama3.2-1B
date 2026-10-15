#!/bin/bash
# Fetch one graph's device profile from the instance and submit its attribution job.
#   baseline/sprc/fetch_and_attribute.sh <tag> <prefill|decode> [sbatch args...]
set -euo pipefail
tag=$1; graph=$2; shift 2
D=$(cd "$(dirname "$0")" && pwd)
"$D/fetch.sh" "$tag" "$graph"
cd "$SPRC_WORK" && sbatch -p debug --time=01:00:00 "$@" "$D/attribute_job.sh" "${tag}_$graph" "$graph" "$tag"
