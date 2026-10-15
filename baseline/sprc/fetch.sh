#!/bin/bash
# Copy one graph's rank-0 device profile (NTFF + NEFF) from the instance to profiles/<tag>_<graph>/.
#   baseline/sprc/fetch.sh <tag> <prefill|decode>
# Needs analysis/<tag>/system.json in the instance state dir (written there by analyze.py).
set -euo pipefail
: "${SPRC_WORK:?source baseline/sprc/env.sh first}"
tag=$1; graph=$2
model=$([ "$graph" = prefill ] && echo context_encoding || echo token_generation)
# Graph id from the system trace, then its files in the profile's run dir.
paths=$(ssh -o BatchMode=yes "$TRN1_HOST" python3 - "$tag" "$model" ${TRN1_WORK:-} <<'PY'
import glob, json, os, sys
tag, model, *work = sys.argv[1:]
work = work[0] if work else os.path.expanduser('~')
with open(f'{work}/analysis/{tag}/system.json') as f:
    events = json.load(f)['trace_event']
ids = {str(e['model_id']) for e in events if e.get('name') == 'nc_exec_running' and model in e['model_name']}
i = ids.pop()
run = glob.glob(f'{work}/profiles/{tag}/i-*/*')[0]
print(f'{run}/{i}_vnc_0.ntff', sorted(glob.glob(f'{run}/neff_{i}_vnc_*.neff'))[0])
PY
)
read -r ntff neff <<< "$paths"
dst=$SPRC_WORK/profiles/${tag}_$graph
mkdir -p "$dst"; rm -f "$dst"/*
rsync -a "$TRN1_HOST:$ntff" "$TRN1_HOST:$neff" "$dst/"
echo "$dst"
