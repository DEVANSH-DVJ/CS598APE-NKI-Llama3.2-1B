#!/bin/bash
# Format and lint Python with ruff: ./format/format.sh [paths...]
set -euo pipefail
cd "$(dirname "$0")/.."

# the given paths, or the whole repo
paths=("${@:-.}")

# format, then lint with fixes
ruff format "${paths[@]}"
ruff check --fix "${paths[@]}"
