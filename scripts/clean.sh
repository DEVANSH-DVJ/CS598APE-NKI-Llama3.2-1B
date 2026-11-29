#!/bin/bash
# Remove run dirs, run logs, and generated report outputs.
set -euo pipefail
cd "$(dirname "$0")/.."

rm -rf plots/lite_run_*/ plots/full_run_*/
rm -f lite_run_*.log full_run_*.log
rm -f plots/paper_data/figure-*.pdf plots/paper_data/table-*.csv
