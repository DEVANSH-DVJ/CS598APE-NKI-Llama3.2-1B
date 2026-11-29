# NKI Kernels for Llama 3.2 1B on AWS Trainium

Kernels in the Neuron Kernel Interface (NKI) for Llama 3.2 1B inference on a trn1.2xlarge, served by vLLM on AWS's NeuronX Distributed Inference (NxDI).
It compares three configurations, each named by a variant (see [Variants](#variants)).

| Configuration         | Variant                                     |
| --------------------- | ------------------------------------------- |
| NxDI (default)        | `baseline`                                  |
| NxDI (tuned)          | `topk-ktrans`                               |
| Optimized NKI Kernels | `topk-ktrans-attn-attncte-lmhead-qkv-oproj` |

## Hardware and software

| Item     | Value                                                                   |
| -------- | ----------------------------------------------------------------------- |
| Instance | trn1.2xlarge, tensor parallel over both NeuronCores                     |
| Software | Neuron SDK 2.28.1 and `vllm-neuron` 0.4.1, pinned in `requirements.txt` |
| AMI      | Deep Learning AMI Neuron (Ubuntu 24.04) 20260818                        |

## Setup

### On the instance

```bash
./setup.sh ~/venv
source ~/venv/bin/activate
source bench/env.sh
```

- `DATA_DIR`: holds weights, builds, caches, and logs, `$HOME` by default, set before `./setup.sh` and `source bench/env.sh`.
- `setup.sh <venv dir>`: makes the venv and downloads the model into `$DATA_DIR/models/Llama-3.2-1B`.
- `bench/lock.sh <cmd>`: runs a command once no process holds a NeuronCore.

### On any x86 machine

```bash
./docker/build.sh
./docker/run.sh
./docker/run.sh "<cmd>"
```

## Variants

- A variant joins atoms of `bench/variants.txt` with `-`, in file order, and `baseline` is the empty variant.

## Artifact evaluation

Four parts, run in order, each after the setup of its machine.

| Part                        | Machine                               | Checks                                                                   |
| --------------------------- | ------------------------------------- | ------------------------------------------------------------------------ |
| 1. Kick the tires           | x86, then the instance                | the setup, one kernel test, the figures from `results/`                  |
| 2. Kernels in the simulator | x86                                   | every kernel against PyTorch, greedy decode with our kernels             |
| 3. Key results on trn1      | the instance                          | latency and accuracy at batch 1, `seq_len` 1024, one decode step profile |
| 4. Other runs               | the instance, a large-memory x86 host | hardware tests, every cell, off-device compiles, kernel profiles         |

- Each driver runs after `source bench/env.sh`, under `bench/lock.sh` when it uses a NeuronCore.

### 1. Kick the tires

```bash
./docker/run.sh "python -m pytest -q tests/test_elementwise.py"
```

On the instance:

```bash
python -m bench.plot.plot figures
```

- `plot.py <out dir>`: writes `latency.pdf`, `tuning.pdf`, `roofline.pdf`, and `versions.pdf` from the csv files in `results/`.
  - It needs `matplotlib`: run it in the venv, not the image.

### 2. Kernels in the simulator

```bash
./docker/run.sh "python -m pytest -q"
./docker/run.sh "hf download unsloth/Llama-3.2-1B --local-dir data/models/Llama-3.2-1B"
./docker/run.sh "DATA_DIR=/repo/data python -m pytest -q -m slow"
```

- `python -m pytest -q`: every test but `slow`, with `test_nxdi_topk.py` skipped for lack of a device.
- `slow`: greedy decode with our kernels against PyTorch, skipped unless `data/models/Llama-3.2-1B` exists.

### 3. Key results on trn1

```bash
bench/latency/sweep.sh 1 1024 baseline topk-ktrans topk-ktrans-attn-attncte-lmhead-qkv-oproj
```

- `sweep.sh <batch> <seq_len> <variant>...`: one row per variant in `results/latency.csv`, replacing the row of the same tag and `compiled_by`.
  - A missing build is compiled into `$DATA_DIR/cache/compiled/<tag>`.

```bash
bench/lock.sh python -m bench.accuracy.accuracy --seq-len 1024 --variant cpu
bench/lock.sh python -m bench.accuracy.accuracy --seq-len 1024 --variant topk-ktrans-attn-attncte-lmhead-qkv-oproj
python -m bench.accuracy.accuracy --compare b1_s1024_g128_tp2_cpu b1_s1024_g128_tp2_topk-ktrans-attn-attncte-lmhead-qkv-oproj
```

- `accuracy.py`: records 128 greedy tokens per prompt in `$DATA_DIR/accuracy/<tag>.json`.
- The reference needs the `cpu` atom, since only host sampling records logprobs.
- `--compare` exit code: 0 pass, 1 fail, 2 short (under 8 steps compared).

```bash
bench/lock.sh python -m bench.profile.capture --batch 1 --seq-len 8192 --variant topk-ktrans-attn
python -m bench.profile.analyze $DATA_DIR/profiles/b1_s8192_tp2_topk-ktrans-attn
```

- `results/decode_step.csv`: `step_median_ms` is `later_exec_median_us` / 1000 of the `decode` row of `engines.csv`.
  - Version `tuned` uses `topk-ktrans`, and `v2`, `v3`, `v4` use `topk-ktrans-attn`.
  - Only `tuned` and `v4` reproduce from this tree.

```bash
python -m bench.plot.plot figures
```

### 4. Other runs

```bash
bench/lock.sh python -m pytest -q
```

- `bench/lock.sh python -m pytest -q`: the Part 2 tests on a NeuronCore, `test_nxdi_topk.py` included, over an hour.
- Full sweep: `sweep.sh` with `topk` added, at batch 1 and 4 and at `seq_len` 1024, 2048, 4096, 8192, 16384, and 32768.
  - At batch 4 and 32K, our variant is `topk-ktrans-attn-attncte-kvwrite-lmhead-qkv-oproj`.
- Decode step: `capture.py` and `analyze.py` at batch 1 and 4 and `--seq-len` 8192 and 32768, with `topk-ktrans` and `topk-ktrans-attn`.
  - A 32K profile needs a large-memory host for `analyze.py`.

```bash
python -m bench.latency.compile b1_s1024_g128_tp2_topk-ktrans
```

- `compile.py <tag>`: compiles a build dir that holds `neuron_config.json`.
  - On a host without a device: run it in the venv, with `libnrt.so.1` copied to `$DATA_DIR/lib`.
  - Copy the build dir and the model from the instance into the same `$DATA_DIR` paths.

```bash
bench/lock.sh python -m bench.profile.kernel mlp --batch 1 --seq-len 1024
python -m bench.profile.kernel attn --profile $DATA_DIR/profiles/<tag>
```

- `kernel.py --profile`: for `mlp` and `attn` only.
