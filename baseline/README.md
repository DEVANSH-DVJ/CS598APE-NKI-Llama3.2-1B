# Baseline

Benchmarks and profiles the baseline: Llama 3.2 1B in BF16 on a trn1.2xlarge (1 Trainium chip, 2 NeuronCore-v2, 30 GB host RAM, no swap).
The stack is vLLM 0.13.0 with vllm-neuron 0.4.1 on NxD Inference 0.8.16251 (Neuron SDK 2.28.1, `../requirements.txt`), TP=2 with one rank per NeuronCore.
SDK 2.28.1 is the last release whose vLLM plugin supports trn1.
Task 1 measures TTFT and TPOT over batch {1, 4} x context {1K, 8K, 32K}.
Task 2 profiles one prefill and one decode graph per configuration and attributes their device time to operators and engines.
The engine runs with bucketing off, prefix caching off, `max_model_len` = context, `max_num_seqs` = batch and the plugin's default on-device sampler.
The weights are `unsloth/Llama-3.2-1B`, whose `model.safetensors` has the same sha256 as `meta-llama/Llama-3.2-1B`.

## Layout

| Path | Does |
|---|---|
| `env.sh` | environment for every run on the instance |
| `common.py` | state dir, configuration arguments and tags, vLLM engine, prompts |
| `bench.py` | TTFT and TPOT of one configuration |
| `grid.sh` | the benchmark grid for one sampler |
| `capture.py` | system and device profile of one configuration |
| `analyze.py` | engine summary and operator split of one profile |
| `attribute.py` | operator split of one exported instruction trace (`attribute()` and a CLI) |
| `decode_probe.py` | decode instructions by engine, category and opcode, or the GpSimd DMA detail |
| `run_precompiled.sh` | runs a bench or capture on a build compiled on sprc, aborting if the plugin starts compiling |
| `cores_free.sh` | exits 0 when no process holds a NeuronCore |
| `collect.py` | merges the instance's and sprc's outputs into `results/` |
| `sprc/env.sh` | environment for the sprc side |
| `sprc/compile_artifacts.py`, `sprc/compile_job.sh` | compile builds that need more host RAM than the instance has |
| `sprc/fetch.sh` | copies one graph's device profile from the instance |
| `sprc/fetch_and_attribute.sh`, `sprc/attribute_job.sh` | engine summary and operator split of a graph too large for the instance |
| `sprc/summary_job.sh` | engine summary only |
| `sprc/decode_probe_job.sh` | runs `decode_probe.py` on fetched decode graphs |
| `configs/` | `neuron_config.json` of each build compiled on sprc |
| `results/` | the data (below) |

## Setup

### Instance

`ssh trn1-ape` reaches the shared instance; the repo checkout lives in the home directory there.
Create the venv once from the repo root: `./setup.sh ~/venv`.
`WORK` is the state dir and defaults to `$HOME`.
Before any run, from the repo root: `source ~/venv/bin/activate && source baseline/env.sh` (or `VENV=~/venv source baseline/env.sh`).
Download the weights once: `hf download unsloth/Llama-3.2-1B --local-dir $WORK/models/Llama-3.2-1B`.
Before a hardware run, check that no process holds a NeuronCore: `baseline/cores_free.sh`.

| `$WORK/` | Holds |
|---|---|
| `models/Llama-3.2-1B` | weights |
| `cache/compiled/<tag>` | one build per configuration (`NEURON_COMPILED_ARTIFACTS`); `prof_<tag>` for profiling builds |
| `hf/`, `cache/`, `tmp/` | Hugging Face, vLLM, NxD Inference, compiler and pip caches |
| `profiles/<tag>` | raw profiles from `capture.py` |
| `analysis/<tag>` | system trace and engine summaries from `analyze.py` |
| `results/` | outputs of `bench.py` and `analyze.py` |
| `logs/` | run logs |

### sprc

Create a conda env with python 3.12 and install the same stack: `conda create -n <env> python=3.12 && conda activate <env> && pip install -r requirements.txt`.
Set `SPRC_WORK` (your work dir on sprc) and `TRN1_VENV` (the instance venv the traces were captured with, e.g. `/home/ubuntu/venv`), then `source baseline/sprc/env.sh`.
`TRN1_HOST` overrides the ssh alias of the instance (default `trn1-ape`) and `TRN1_WORK` its state dir (default the home dir there).
Copy Neuron Explorer from the instance: `rsync -a trn1-ape:/opt/aws/neuron/bin/neuron-explorer $SPRC_WORK/bin/` and `rsync -aL trn1-ape:/opt/aws/neuron/lib/libnrt.so.1 $SPRC_WORK/lib/`, plus any library `ldd` still reports missing.
Download the weights to `$SPRC_WORK/models/Llama-3.2-1B`.
Submit every job from `$SPRC_WORK` (their logs go to its `logs/`); jobs inherit the environment of the submitting shell.

| `$SPRC_WORK/` | Holds |
|---|---|
| `bin/neuron-explorer`, `lib/` | Neuron Explorer and its libraries |
| `models/Llama-3.2-1B` | weights |
| `configs/<config_tag>/neuron_config.json` | build configs |
| `compiled/<out_tag>` | builds |
| `profiles/<tag>_<graph>` | one graph's rank-0 NTFF and NEFF, from `sprc/fetch.sh` |
| `results/` | engine summaries, attribution files, `decode_probe/` |
| `logs/` | job and compile logs |

## Naming

- `b<batch>_s<context>_tp2`: one configuration; context is `max_model_len`, and the prompt fills it up to the generated tokens.
- `g128`: a benchmark run with 128 generated tokens per request; profile tags have no `g`.
- `_greedy`: on-device argmax sampler, a reference only; the baseline uses the default dynamic top-k sampler.
- `_noflow`: prefill compiled with layer outlining off, so every instruction keeps its operator label; these builds run 8-12% slower than the real ones.
- `_instruction512`: profile taken with a 512 MB instruction buffer, so the trace is complete; `collect.py` stores its files under the plain tag.
- `prof_`: a profiling build (debug metadata on), in `cache/compiled/` and `configs/`.
- `_sprc`: a build compiled on sprc and run on the instance, to check sprc builds against instance ones.

## Reproduce

Commands run from the repo root after the setup above.
Paths on `$TRN1_HOST` are relative to the home dir there, the default `WORK`.

### Benchmarks (instance)

One configuration: `python baseline/bench.py --batch 1 --seq-len 1024 [--sampler greedy]`, writing `$WORK/results/<tag>.json`.
The grid: `nohup baseline/grid.sh > $WORK/logs/grid.log 2>&1 &`, and again with `greedy` as argument for the `_greedy` runs.
The 32K points need the sprc builds below; without them `run_precompiled.sh` aborts the point.

### Builds compiled on sprc

vllm-neuron writes `neuron_config.json` into `NEURON_COMPILED_ARTIFACTS` before it compiles.
A new config therefore comes from a run that `run_precompiled.sh` aborts as the compile starts, e.g. `baseline/run_precompiled.sh $WORK/logs/config.log python baseline/bench.py --batch 1 --seq-len 32768`.
The configs used here are in `configs/`: `rsync -a baseline/configs/ $SPRC_WORK/configs/`.
A profiling build uses the same config as the benchmark build, with `:debug`.
Compile, with every spec of one job running in parallel:

```
cd $SPRC_WORK && sbatch $BASELINE/sprc/compile_job.sh \
  b1_s32768_g128_tp2:b1_s32768_g128_tp2 b4_s32768_g128_tp2:b4_s32768_g128_tp2 \
  prof_b1_s32768_tp2:b1_s32768_g128_tp2:debug b1_s8192_g128_tp2_sprc:b1_s8192_g128_tp2 \
  prof_b1_s8192_tp2_noflow:prof_b1_s8192_tp2:debug:noflow prof_b4_s1024_tp2_noflow:prof_b4_s1024_tp2:debug:noflow
```

Copy each build into the instance state dir: `rsync -a $SPRC_WORK/compiled/<out_tag>/ $TRN1_HOST:cache/compiled/<out_tag>/`.
On the instance, every run on such a build goes through `run_precompiled.sh`:

```
baseline/run_precompiled.sh $WORK/logs/bench_b1_s32768_g128_tp2.log python baseline/bench.py --batch 1 --seq-len 32768
NEURON_COMPILED_ARTIFACTS=$WORK/cache/compiled/b1_s8192_g128_tp2_sprc baseline/run_precompiled.sh $WORK/logs/validation.log \
  python baseline/bench.py --batch 1 --seq-len 8192 --out $WORK/results/validation/b1_s8192_g128_tp2_sprc.json
```

### Profiles (instance)

One configuration: `python baseline/capture.py --batch B --seq-len S`, writing `$WORK/profiles/<tag>`.
The profiles behind `results/`:

```
python baseline/capture.py --batch 1 --seq-len 1024
python baseline/capture.py --batch 4 --seq-len 1024
python baseline/capture.py --batch 1 --seq-len 1024 --sampler greedy
python baseline/capture.py --batch 1 --seq-len 8192 --buf INSTRUCTION=512
python baseline/capture.py --batch 4 --seq-len 8192 --buf INSTRUCTION=512
baseline/run_precompiled.sh $WORK/logs/profile_b1_s32768_tp2.log python baseline/capture.py --batch 1 --seq-len 32768
baseline/run_precompiled.sh $WORK/logs/profile_b4_s1024_tp2_noflow.log \
  python baseline/capture.py --batch 4 --seq-len 1024 --suffix _noflow
baseline/run_precompiled.sh $WORK/logs/profile_b1_s8192_tp2_noflow.log \
  python baseline/capture.py --batch 1 --seq-len 8192 --suffix _noflow --buf INSTRUCTION=512
```

### Analysis

On the instance, for each profile: `python baseline/analyze.py $WORK/profiles/<tag>`.
It writes the system trace and engine summaries to `$WORK/analysis/<tag>/`, `<graph>_<tag>_*.csv` to `$WORK/results/attribution/`, and appends one row per graph to `engines.csv` there.
It skips the JSON export of a graph whose NTFF exceeds 100 MB, and the engine summary too above 400 MB; the 8K and 32K prefill graphs go to sprc.
On sprc, after `analyze.py` has run on the instance: `baseline/sprc/fetch_and_attribute.sh <tag> prefill [sbatch args]`.
The 32K prefill export peaks at about 292 GB of host RAM, so give that job a node and time limit to match.
For its engines row, copy the summary back and rerun `analyze.py` on the instance, which reuses it: `scp $SPRC_WORK/results/summary_prefill_<tag>.json $TRN1_HOST:analysis/<tag>/summary_prefill.json`.

### Decode probe (sprc)

```
for t in b1_s1024_tp2 b1_s8192_tp2_instruction512 b1_s32768_tp2 b4_s1024_tp2 b4_s8192_tp2_instruction512; do
  baseline/sprc/fetch.sh $t decode
done
cd $SPRC_WORK
sbatch $BASELINE/sprc/decode_probe_job.sh b1_s1024_tp2 b1_s8192_tp2_instruction512 b1_s32768_tp2 b4_s1024_tp2 b4_s8192_tp2_instruction512
sbatch $BASELINE/sprc/decode_probe_job.sh --dma b1_s32768_tp2 b4_s8192_tp2_instruction512 b1_s8192_tp2_instruction512
```

### Collect

Copy the instance results next to the sprc ones, then merge both into `baseline/results/`:

```
rsync -a --delete $TRN1_HOST:results/ $SPRC_WORK/instance-results/
python baseline/collect.py $SPRC_WORK/instance-results $SPRC_WORK/results
```

## Method

- Benchmark: prompts are context - 128 seeded random token ids, and each request generates 128 tokens with `ignore_eos`.
- TTFT is the median of 5 one-token requests; TPOT is (median of 5 128-token end-to-end times - TTFT) / 127; one warmup of each comes first.
- Every benchmark run first checks the output for "The capital of France is".
- Capture: a separate build with `XLA_IR_DEBUG`, `XLA_HLO_DEBUG` and `NEURON_FRAMEWORK_DEBUG` on runs under the runtime inspector.
- It records a system profile and a device profile (NTFF) of the first execution of each graph: prefill is the context-encoding NEFF, decode the token-generation NEFF.
- Only rank 0 (`vnc_0`) is analyzed; both TP ranks run the same program.
- Engine activity, DMA, collectives, MFU and MBU come from `neuron-explorer view --output-format summary-json`.
- Operator split: each compute instruction maps to an operator by its NxD Inference module path, else its NKI kernel's source path, else its Python call site.
- Wall clock is swept: an instant with k operators active on any compute engine credits 1/k to each, and an instant with none goes to `dma/sync wait`.
- Collectives come from the trace's `cc_ops`, and the shares sum to the graph's device time.
- Trace cap: by default the runtime keeps only the first 2^22 instructions (64 MB buffer) and silently drops the rest.
- An 8K prefill has 5.09M instructions, so the 8K profiles use `NEURON_RT_PROFILE_BUF_INSTRUCTION_MB=512` (`capture.py --buf INSTRUCTION=512`).
- `attribute.py` treats a trace whose instruction count sits at a power of two and whose last instruction ends well before the graph does as capped, and attributes over the traced window.
- Outlining: the prefill NEFF is compiled with `--modular-flow-mac-threshold=10`, which outlines the decoder layer and strips the module path, the operator label, from its instructions.
- Those instructions fall back to call-site categories or `unresolved (outlined)`.
- The `_noflow` builds (`compile_artifacts.py --no-modular-flow`: `--modular-flow-mac-threshold=1e15 --recursive-layer-det=false`) keep every label.
- Host RAM: `neuronx-cc` needs about 72 GB at 32K, so 32K builds compile on sprc.
- Trace export needs about 30x the NTFF size for the engine summary and about 150x for the JSON trace.
- Source lines recorded in a trace are read from the venv that captured it; on sprc, `--remap` points them at the conda env, which has the same pins.
- `run_precompiled.sh` aborts on any `neuronx-cc compile` process on the host, other users' included.

## results/

| Path | Holds | Written by |
|---|---|---|
| `<tag>.json` | one benchmark run: `ttft_s`, `tpot_ms`, per-request times, check text | `bench.py` |
| `validation/` | the 8K build compiled on sprc, run on the instance | `bench.py --out` |
| `attribution/<graph>_<tag>_operators.csv` | wall-clock time and share per operator | `attribute.py`, via `analyze.py` or `sprc/attribute_job.sh` |
| `attribution/<graph>_<tag>_engine_busy.csv` | busy time per engine and operator | same |
| `attribution/<graph>_<tag>_unresolved.csv` | top unlabelled sources | same |
| `attribution/<graph>_<tag>_window.json` | instruction count, cap detection, traced window | same |
| `attribution/engines.csv` | one row per graph: execution times, engine active shares, MFU, MBU, HBM bytes | `analyze.py` |
| `decode_probe/<tag>.csv` | decode busy time and count by engine, category and opcode | `sprc/decode_probe_job.sh` |
| `decode_probe/gpsimd_dma_detail.log` | GpSimd `DMA_DIRECT2D` detail | `sprc/decode_probe_job.sh --dma` |

`collect.py` gathers all of them from both machines.

## Not in the repo

- Profiles (NTFF + NEFF) live in `$WORK/profiles/` on the instance and fetched graphs in `$SPRC_WORK/profiles/`.
- Builds live in `$WORK/cache/compiled/` on the instance and `$SPRC_WORK/compiled/` on sprc.
- The profiles (19 GB) and sprc builds (578 MB) behind `results/` are kept by Yikang, in his state dir on the instance and on sprc.
