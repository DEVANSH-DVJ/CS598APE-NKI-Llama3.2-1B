#!/bin/bash
#SBATCH --partition=main
#SBATCH --cpus-per-task=128
#SBATCH --mem=512G
#SBATCH --time=06:00:00
#SBATCH --job-name=trn1-compile
#SBATCH --output=logs/compile_%j.log
# Compile builds that need more host RAM than the instance has (30 GB); submit from $SPRC_WORK.
#   sbatch compile_job.sh "<out_tag>:<config_tag>[:debug[:noflow]]" ...
# Each spec compiles configs/<config_tag>/neuron_config.json into compiled/<out_tag>, with the
# weights in models/Llama-3.2-1B; all specs run in parallel.
set -uo pipefail
W=${SPRC_WORK:?source baseline/sprc/env.sh before sbatch}
L=/tmp/$USER/trn1-$SLURM_JOB_ID; mkdir -p $L/tmp; trap 'rm -rf $L' EXIT
export TMPDIR=$L/tmp NEURON_COMPILE_CACHE_URL=$L/neuron-cache
# torch_neuronx refuses to import without /opt/aws/neuron/lib/libnrt.so.1; compiling never touches a device
export NEURON_INTERNAL_SKIP_LIBNRT_CHECK=1 LD_LIBRARY_PATH=$W/lib:$CONDA_PREFIX/lib  # compute nodes lack a system libpython3.12
MODEL=$W/models/Llama-3.2-1B
echo "$(date +%T) on $(hostname), model $MODEL"
for spec in "$@"; do
  IFS=: read -r out cfg dbg flow <<< "$spec"
  rm -rf $W/compiled/$out; mkdir -p $W/compiled
  # Parallel compiles need their own dirs: NxDI wipes BASE_COMPILE_WORK_DIR (default /tmp/nxd_model/) on start,
  # and the model builder writes and deletes <graph>_0.hlo in the current directory.
  ( export BASE_COMPILE_WORK_DIR=$L/work_$out/; mkdir -p $L/cwd_$out; cd $L/cwd_$out && /usr/bin/time -f "[$out] %e s, %M KB peak" python $BASELINE/sprc/compile_artifacts.py \
      $W/configs/$cfg $W/compiled/$out --model $MODEL ${dbg:+--debug} ${flow:+--no-modular-flow} > $W/logs/compile_$out.log 2>&1
    rc=$?; echo "$(date +%T) $out rc=$rc $(tail -1 $W/logs/compile_$out.log)" ) &
done
wait
echo "$(date +%T) all done"
