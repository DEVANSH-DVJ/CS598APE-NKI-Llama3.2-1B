#!/bin/bash
# Format and lint Python with ruff, in the project venv: ./format/format.sh [paths...]
set -euo pipefail
cd "$(dirname "$0")/.."
paths=("${@:-.}")
ruff format "${paths[@]}"
ruff check --fix "${paths[@]}"
