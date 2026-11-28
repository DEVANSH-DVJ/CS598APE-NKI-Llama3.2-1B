# NKI Kernels for Llama 3.2 1B on AWS Trainium

Kernels in the Neuron Kernel Interface (NKI) for Llama 3.2 1B inference on a trn1.2xlarge, served by vLLM on AWS's NeuronX Distributed Inference (NxDI).
It compares three configurations, each named by a variant (see [Variants](#variants)).

| Configuration         | Variant                                     | What it is                                 |
| --------------------- | ------------------------------------------- | ------------------------------------------ |
| NxDI (default)        | `baseline`                                  | Neuron SDK 2.28.1 at its defaults          |
| NxDI (tuned)          | `topk-ktrans`                               | NxDI's top-k kernel and transposed K cache |
| Optimized NKI Kernels | `topk-ktrans-attn-attncte-lmhead-qkv-oproj` | the tuned configuration plus our kernels   |

- Optimized NKI Kernels at batch 4 and 32K: `topk-ktrans-attn-attncte-kvwrite-lmhead-qkv-oproj`, which avoids a spill-heavy prefill.

## Layout

| Path              | Holds                                                                                                      |
| ----------------- | ---------------------------------------------------------------------------------------------------------- |
| `kernels/ops/`    | one NKI kernel per tensor operator, any 2-D shape: elementwise, reduce, matmul, layout, index              |
| `kernels/model/`  | the model's kernels, listed below                                                                          |
| `hook/`           | the hook that installs the kernels into NxDI, chosen by `OPT_KERNELS`                                      |
| `bench/`          | shared by the drivers: paths and tags in `common.py`, variant atoms in `variants.txt`, `env.sh`, `lock.sh` |
| `bench/latency/`  | drivers that compile builds and measure latency, and the latency sweep                                     |
| `bench/accuracy/` | the driver that records tokens and checks accuracy                                                         |
| `bench/profile/`  | drivers that capture, analyze, and attribute profiles, and profile one kernel                              |
| `bench/plot/`     | the report figures                                                                                         |
| `results/`        | `latency.csv` and `decode_step.csv`, the tables the figures plot, and `replies.txt`, the 32K replies       |
| `tests/`          | kernel tests against PyTorch, in the simulator or on a NeuronCore                                          |
| `docker/`         | CPU image with the NKI simulator, for machines without a Neuron device                                     |
| `format/`         | the formatter and linter script                                                                            |

| Kernel in `kernels/model/` | Computes                                                    |
| -------------------------- | ----------------------------------------------------------- |
| `decode_attn.py`           | decode attention over a transposed K cache                  |
| `prefill_attn.py`          | causal prefill attention                                    |
| `k_transpose.py`           | prefill K transposed for the transposed cache               |
| `decode_lmhead.py`         | decode LM head fused with a greedy argmax                   |
| `decode_qkv.py`            | decode QKV projection with the input RMSNorm and RoPE fused |
| `decode_oproj.py`          | decode O projection, before the all-reduce                  |
| `decode_mlp.py`            | decode MLP                                                  |
| `prefill_mlp.py`           | prefill MLP with the input RMSNorm fused                    |

## Hardware and software

| Item     | Value                                                                                  |
| -------- | -------------------------------------------------------------------------------------- |
| Instance | trn1.2xlarge with the Neuron driver and runtime, tensor parallel over both NeuronCores |
| AMI      | Deep Learning AMI Neuron (Ubuntu 24.04) 20260818                                       |
| Software | Neuron SDK 2.28.1 and `vllm-neuron` 0.4.1, pinned in `requirements.txt`                |
| NKI      | `nki` 0.2.0 in the venv, 0.6.0 in the image through `nki.simulate` on the CPU          |

- A simulator pass is not a hardware pass: the 0.2.0 tracer rejects code that 0.6.0 accepts, such as tuple targets in `for` loops.

## Setup

### On the instance

```bash
./setup.sh ~/venv
source ~/venv/bin/activate
source bench/env.sh
```

- `setup.sh <venv dir>`: makes the venv from `requirements.txt` and ends by printing `imports ok`.
- `bench/env.sh`: the environment of every bench run, with the patch hook on `PYTHONPATH`.
  - `VENV`: a venv to activate when none is active.
  - `DATA_DIR`: the data directory: weights, builds, caches, and logs, `$HOME` by default.
- `$DATA_DIR/models/Llama-3.2-1B`: the model every driver loads.
  - Download the Hugging Face checkpoint `meta-llama/Llama-3.2-1B` into it.
- `$DATA_DIR/cache/compiled/<tag>`: the build of one configuration, tagged `b<batch>_s<seq_len>_g128_tp2[_<variant>]`, no suffix for `baseline`.
- `$DATA_DIR/bin`, `$DATA_DIR/lib`: Neuron Explorer and `libnrt.so.1`, copied there on a host without a device.
- `bench/lock.sh [--no-compile] <cmd>`: runs a command once it holds `${NEURON_LOCK:-/tmp/neuron.lock}` and no process holds a NeuronCore.
  - `--no-compile`: aborts the command if it starts a compile.

### On any x86 machine

```bash
./docker/build.sh
./docker/run.sh
./docker/run.sh "<cmd>"
```

- `build.sh --rebuild`: replaces an existing image.
- `run.sh`: a throwaway container with the repo at `/repo`, as a shell or for one command.
- The image holds the simulator, `pytest`, and `ruff`, but not `matplotlib`.

## Variants

A variant names a configuration by atoms of `bench/variants.txt` joined by `-`, such as `topk-ktrans-attn`.

- Each atom appears at most once, in file order, and `baseline` is the empty variant.
- `hook/patches.py` installs the kernel of each of our atoms, and raises an error when the atom's need is missing.

| Atom                                                                                                                                                                                | Switches                                                        | Needs              |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- | ------------------ |
| `greedy`                                                                                                                                                                            | on-device greedy sampling                                       |                    |
| `cpu`                                                                                                                                                                               | host sampling                                                   |                    |
| `topk`                                                                                                                                                                              | on-device sampling by NxDI's top-k kernel                       |                    |
| `ktrans`                                                                                                                                                                            | K cache stored transposed                                       |                    |
| `fused_qkv`, `qkv_cte_nki_kernel_fuse_rope`                                                                                                                                         | NxDI's flag of that name                                        |                    |
| `qkv_kernel`, `qkv_nki_kernel`, `attn_kernel`, `attn_tkg_nki_kernel`, `attn_tkg_builtin_kernel`, `attn_block_tkg_nki_kernel`, `out_proj_kernel`, `mlp_kernel`, `mlp_tkg_nki_kernel` | NxDI's `<atom>_enabled` flag                                    |                    |
| `attn`                                                                                                                                                                              | our decode attention                                            | `ktrans`           |
| `attncte`                                                                                                                                                                           | our prefill attention, one sequence of a multiple of 512 tokens |                    |
| `mlp`                                                                                                                                                                               | our decode MLP                                                  | `mlp_kernel`       |
| `mlpcte`                                                                                                                                                                            | our prefill MLP, a token count that is a multiple of 512        | `mlp_kernel`       |
| `kvwrite`                                                                                                                                                                           | prefill K transposed into the cache                             | `ktrans`           |
| `lmhead`                                                                                                                                                                            | our LM head with greedy argmax, the final RMSNorm folded in     | `greedy` or `topk` |
| `qkv`                                                                                                                                                                               | our decode QKV projection with the input RMSNorm and RoPE       |                    |
| `oproj`                                                                                                                                                                             | our decode O projection                                         |                    |
| `dgescalar`, `dgevec`, `dgespill`, `dgeio`, `nolayerdet`, `o3`, `o1`                                                                                                                | decode compiler flags                                           |                    |
| `noflow`                                                                                                                                                                            | prefill compiler flags                                          |                    |

## Runs

Each driver runs after `source bench/env.sh`, and a driver that uses a NeuronCore runs under `bench/lock.sh`.

- A driver runs as a module, `python -m bench.<folder>.<driver>`, from any directory once `env.sh` is sourced.

### Latency and compile

```bash
bench/lock.sh python -m bench.latency.latency --batch 1 --seq-len 1024 --variant topk-ktrans
bench/latency/sweep.sh 1 1024 baseline topk-ktrans topk-ktrans-attn-attncte-lmhead-qkv-oproj
python -m bench.latency.compile b1_s1024_g128_tp2_topk-ktrans
```

- `latency.py`: one row in `results/latency.csv`, replacing the row of the same `tag` and `compiled_by`.
  - `--batch`: sequences per call, 1 by default.
  - `--seq-len`: `max_model_len`, a random prompt plus 128 generated tokens, 1024 by default.
  - `--variant`: atoms joined by `-`, `baseline` by default.
  - `--out`: the directory of `latency.csv`, `results/` by default.
  - A missing build is compiled by vLLM into `$DATA_DIR/cache/compiled/<tag>`.
- `sweep.sh [--no-compile] <batch> <seq_len> <variant>...`: one locked `latency.py` run per variant.
  - Each run logs to `$DATA_DIR/logs/latency_b<batch>_s<seq_len>_<variant>.log`.
- `compile.py <tag>`: compiles a build dir that holds `neuron_config.json`, on any x86 host with enough memory.
  - A `prof_` tag prefix makes a profiling build.

### Accuracy

```bash
bench/lock.sh python -m bench.accuracy.accuracy --seq-len 1024 --variant cpu
bench/lock.sh python -m bench.accuracy.accuracy --seq-len 1024 --variant topk-ktrans-attn-attncte-lmhead-qkv-oproj
python -m bench.accuracy.accuracy --compare b1_s1024_g128_tp2_cpu b1_s1024_g128_tp2_topk-ktrans-attn-attncte-lmhead-qkv-oproj
```

- `accuracy.py`: 128 greedy tokens for four text prompts and `--batch` random prompts, in `$DATA_DIR/accuracy/<tag>.json`.
  - `--batch`, `--seq-len`, `--variant`: as for `latency.py`.
  - `--compare REF NEW`: compares two recordings by tag and writes a row to `results/accuracy.csv`.
- Exit code of `--compare`: 0 for pass, 1 for fail, 2 for short, under 8 steps compared.
- Pass: logprob drift at most 0.25 before the first divergence, and there both tokens in the reference's top-2, at most 0.5 apart.
- The reference needs the `cpu` atom, since only host sampling records logprobs.
  - A new recording without logprobs skips the drift check.

### Profiles

```bash
bench/lock.sh python -m bench.profile.capture --batch 1 --seq-len 1024 --variant topk-ktrans
python -m bench.profile.analyze $DATA_DIR/profiles/b1_s1024_tp2_topk-ktrans
bench/lock.sh python -m bench.profile.kernel mlp --batch 1 --seq-len 1024
python -m bench.profile.kernel attn --profile $DATA_DIR/profiles/<tag>
```

- `capture.py`: 8 generated tokens, built in `$DATA_DIR/cache/compiled/prof_<tag>`, profiled into `$DATA_DIR/profiles/<tag>`, a tag without `_g128`.
- `analyze.py <profile>`: engine, operator, opcode, and DMA tables of the `prefill` and `decode` graphs, as `engines.csv`, `operators.csv`, `opcodes.csv`, and `dma.csv`.
  - `--out`: the directory of the tables, the profile dir by default.
  - `--remap OLD=NEW`: rewrites source paths recorded on another host, repeatable.
  - It stops before an export larger than host memory: a 32K profile needs a large-memory host.
- `kernel.py {mlp,attn,prefill}`: device time, DMA rate, and engine busy time of one call of `decode_mlp`, `decode_attn`, or `prefill_attn`, printed.
  - `--batch`, `--seq-len`: the call's shape, 1 and 1024 by default.
  - `--profile`: the kernel's share of a `capture.py` profile's decode graph instead.

### Figures

```bash
python -m bench.plot.plot <out dir>
```

- `plot.py <out dir>`: the figures `latency.pdf`, `tuning.pdf`, `roofline.pdf`, and `versions.pdf` from the csv files in `results/`.
  - It needs `matplotlib`: run it in the venv, not the image.
  - It plots both variants of Optimized NKI Kernels as one configuration.
  - It keeps the last `latency.csv` row per variant, batch, and sequence length.

## Tests

`tests/device.py` runs a kernel on a NeuronCore when the host has `/dev/neuron*`, and in `nki.simulate` otherwise.

```bash
./docker/run.sh "python -m pytest -q"
bench/lock.sh python -m pytest -q
python -m pytest -q -m slow
./format/format.sh
./docker/run.sh ./format/format.sh
```

- Simulator suite: every test but the slow one, with `test_nxdi_topk.py` skipped for lack of a device.
- Hardware suite: the same tests on a NeuronCore, in the venv on the instance.
- `slow`: `test_generation.py`, greedy decode with `decode_attn`, `decode_mlp`, and `k_transpose` against PyTorch.
  - It is deselected by default and skips unless `$DATA_DIR/models/Llama-3.2-1B` exists.
  - In the image, `DATA_DIR` must lie under `/repo`.
- `format.sh [paths...]`: `ruff format`, then `ruff check --fix`, over the repo or the given paths.

## Results

### `results/latency.csv`

One row per build and compiler, from five timed calls of each kind after one warm-up call.

```bash
bench/lock.sh python -m bench.latency.latency --batch <batch> --seq-len <seq_len> --variant <variant>
```

| Column                | Holds                                                                                   |
| --------------------- | --------------------------------------------------------------------------------------- |
| `tag`                 | the build tag                                                                           |
| `batch`               | sequences per call                                                                      |
| `seq_len`             | `max_model_len`                                                                         |
| `variant`             | the variant                                                                             |
| `compiled_by`         | `compile.py` or `vllm-neuron`                                                           |
| `ttft_median_ms`      | median time of a one-token call, in ms                                                  |
| `tpot_ms`             | median 128-token call time less the TTFT, over 127 tokens, in ms                        |
| `ttft_calls_ms`       | the five one-token call times, in ms                                                    |
| `france_continuation` | the greedy 16-token continuation of `The capital of France is`                          |
| `tokens_sha1`         | the first 12 hex digits of the SHA-1 of the last call's tokens, equal for equal outputs |

### `results/decode_step.csv`

One row per decode attention version and profiled cell, copied by hand from that version's profile.

```bash
bench/lock.sh python -m bench.profile.capture --batch <batch> --seq-len <seq_len> --variant <variant>
python -m bench.profile.analyze $DATA_DIR/profiles/b<batch>_s<seq_len>_tp2_<variant>
```

| Column           | Holds                                                                                                     |
| ---------------- | --------------------------------------------------------------------------------------------------------- |
| `batch`          | sequences per call                                                                                        |
| `seq_len`        | `max_model_len`                                                                                           |
| `version`        | `tuned`, `v2`, `v3`, or `v4`                                                                              |
| `step_median_ms` | `later_exec_median_us` of the `decode` row in the `engines.csv` that `analyze.py` writes, divided by 1000 |

| Version | Variant            | `kernels/model/decode_attn.py` from |
| ------- | ------------------ | ----------------------------------- |
| `tuned` | `topk-ktrans`      |                                     |
| `v2`    | `topk-ktrans-attn` | commit `3244970`                    |
| `v3`    | `topk-ktrans-attn` | commit `fb3102a`                    |
| `v4`    | `topk-ktrans-attn` | commit `bb5df8f`, as in this tree   |

### `results/replies.txt`

- `replies.txt`: the greedy replies of each configuration at batch sizes 1 and 4 and 32K, after the commands that produced them.
  - The France reply is the `france_continuation` of `latency.py`, and the four text prompts are those of `accuracy.py`.
