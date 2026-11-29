#!/bin/bash
# Simulator tests and the report figures, no device: cpu-only.sh [--slow]
set -euo pipefail
cd "$(dirname "$0")/.."

# the full-model test only with --slow
marks="-m 'not slow'"
[ "${1:-}" = --slow ] && marks=''

echo "=== Kernel tests in the CPU simulator"
docker/run.sh --sim "python -m pytest -q $marks"

echo "=== Figures and tables into plots/paper_data"
docker/run.sh --sim "plots/reference_plots.sh"
