# Environment for the sprc side: source baseline/sprc/env.sh, then submit jobs from $SPRC_WORK.
# Needs SPRC_WORK (work dir on sprc), TRN1_VENV (the instance venv path recorded in its traces)
# and an active conda env made from ../requirements.txt; jobs inherit all of it.
# TRN1_HOST is the ssh alias of the instance; TRN1_WORK its state dir, default the home dir there.
: "${SPRC_WORK:?set SPRC_WORK to your work dir on sprc}"
: "${TRN1_VENV:?set TRN1_VENV to the instance venv path the traces were captured with}"
: "${CONDA_PREFIX:?activate the conda env made from requirements.txt}"
BASELINE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export SPRC_WORK TRN1_VENV BASELINE
export TRN1_HOST=${TRN1_HOST:-trn1-ape}
mkdir -p "$SPRC_WORK"/{bin,lib,models,configs,compiled,profiles,results/decode_probe,logs}
