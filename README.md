# NKI Kernels for Llama 3.2 1B on AWS Trainium

This is the artifact for our report "Profiling and Optimizing NKI Kernels for Llama 3.2 1B on AWS Trainium".
It holds our Neuron Kernel Interface (NKI) kernels, the patches that load them into NeuronX Distributed Inference (NxDI), and the reproduction scripts.
Every experiment runs in a locally built Docker image on one AWS trn1.2xlarge, with tensor parallelism over its two NeuronCores (TP=2).
The scripts run context lengths 1K to 32K from release builds in `data/neffs/`, compiled ahead of time and loaded by trn1 as they are.
With `--compile`, the cells up to 4K are recompiled on trn1 instead.
Step 1 takes about 15 minutes, Step 2 about 20 minutes, and Step 3 about 2 hours.

## System Requirements

| Steps      | Machine                                                     | CPU and RAM          | Needs                                                           |
| ---------- | ----------------------------------------------------------- | -------------------- | --------------------------------------------------------------- |
| Step 1     | any x86_64 (amd64) host                                     | 4+ cores, 16+ GB RAM | Docker                                                          |
| Steps 2, 3 | AWS trn1.2xlarge, `Deep Learning AMI Neuron (Ubuntu 24.04)` | 8 vCPU, 30 GB RAM    | Docker, Neuron driver 2.30.2 (`/dev/neuron0`), both in the AMI  |

- **Docker**: version 23 or later.
  Install it with the [installation guide](https://docs.docker.com/engine/install/).
- **Docker group**: the scripts call `docker` without `sudo`, so add your user to the `docker` group, then log in again:

  ```bash
  sudo usermod -aG docker $USER
  ```

- **Disk**: 15 GB for the image, 2.5 GB for the weights, and on trn1 6.5 GB for the builds (2.7 GB of archives, 3.8 GB extracted).
- **Network**: the image build, the download of `unsloth/Llama-3.2-1B` from Hugging Face, and on trn1 the builds' download need internet access.
- **Architecture**: amd64 only.

## Artifact Overview

### Scripts

`scripts/` contains the bash scripts that automate the experiments:

- `setup.sh`: build the Docker image and download the model weights into `data/models/Llama-3.2-1B`, and on trn1 the builds into `data/neffs/`.
- `cpu-only.sh`: run the kernel tests in the CPU simulator and plot the report's data, with no device.
  - `--slow`: also run the full-model test, as in Step 1.
- `lite.sh`: measure the three main configurations at batch size 1 and context length 32K, then plot them.
- `full.sh`: run every experiment at the report's own cells, from 1K to 32K, then plot them.
- `clean.sh`: remove the run dirs, the run logs, and the plots generated in `plots/paper_data/`.
- `compile-all.sh`: compile every cell into `data/neffs/` on a large-memory host without a device.
- `pack.sh`: pack `data/neffs/` into the release archives in `data/`.

`docker/run.sh` runs one command in a fresh container, with the repo at `/repo`:

- `docker/run.sh "<cmd>"`: on the device stack.
- `docker/run.sh --sim "<cmd>"`: on the CPU simulator stack, with no device.

### Docker image

`docker/build.sh` builds `cs598ape-nki-llama3.2-1b:latest` with two Python stacks.

| Stack     | venv            | Installed                                                         | Used for                  | Dockerfile          |
| --------- | --------------- | ----------------------------------------------------------------- | ------------------------- | ------------------- |
| Device    | `/opt/venv`     | Neuron SDK 2.28.1, vLLM's Neuron plugin 0.4.1, `requirements.txt` | latency and accuracy runs | `docker/Dockerfile` |
| Simulator | `/opt/venv-sim` | NKI 0.6.0, PyTorch 2.9.0 CPU, pytest, matplotlib                  | kernel tests and plots    | `docker/Dockerfile` |

- `docker/build.sh` keeps an existing image, and `docker/build.sh --rebuild` replaces it.

### Configurations

`run/configs.py` maps each configuration to its NxDI flags and the kernels that `nxdi/patches.py` swaps in.

| Config         | Report name or role                        | What it is                                                     |
| -------------- | ------------------------------------------ | -------------------------------------------------------------- |
| `nxdi-default` | NxDI (default)                             | NxDI with its default flags                                    |
| `nxdi-topk`    | + top-k kernel (Figure 2)                  | NxDI sampling greedily on device with its top-k kernel         |
| `nxdi-tuned`   | NxDI (tuned)                               | `nxdi-topk` with the transposed K cache                        |
| `attn`         | Attention (Table 1), v4 (Figure 5)         | `nxdi-tuned` with our decode attention kernel                  |
| `attn-prefill` | Prefill attention (Table 1)                | `attn` with our prefill attention kernel                       |
| `lmhead`       | LM head, sampling (Table 1)                | `attn-prefill` with our LM head kernel                         |
| `ours`         | Optimized NKI Kernels                      | `lmhead` with our QKV and output projection kernels            |
| `ours-kvwrite` | Optimized NKI Kernels at batch size 4, 32K | `ours` with our K cache write kernel                           |
| `mlp`          | MLP (Table 1)                              | `attn-prefill` with our prefill MLP kernel and NxDI's MLP flag |
| `attn-v2`      | v2 (Figure 5)                              | `nxdi-tuned` with v2 of our decode attention kernel            |
| `attn-v3`      | v3 (Figure 5)                              | `nxdi-tuned` with v3 of our decode attention kernel            |

- The plots and tables label `ours-kvwrite` as `ours`, as the report does.

### Generated CSV data files and PDF plots

| Filename                | Metric                                                                                | Cells (configs x batch sizes x contexts) | Report Reference                     |
| ----------------------- | ------------------------------------------------------------------------------------- | ---------------------------------------- | ------------------------------------ |
| `tuning.csv`            | TTFT (time to first token) and TPOT (time per output token) of the three NxDI configs | 3 x {1, 4} x 1K to 32K                   | Raw data for Figures 2, 3            |
| `latency.csv`           | TTFT and TPOT of the three main configurations                                        | 3 x {1, 4} x 1K to 32K                   | Raw data for Figure 7, Table 3       |
| `kernels.csv`           | TTFT and TPOT of each kernel build-up config                                          | 6 x {1} x 32K                            | Raw data for Table 1                 |
| `versions.csv`          | Median device decode step per attention version                                       | 4 x {1, 4} x {8K, 32K}                   | Raw data for Figure 5                |
| `replies.txt`           | Greedy replies to five text prompts                                                   | 3 x {1, 4} x 32K                         | Raw data for Table 5                 |
| `figure-2-tuning.pdf`   | TPOT of NxDI as two of its flags are switched on                                      | from `tuning.csv`                        | Figure 2 (Tuning NxDI's flags)       |
| `figure-3-roofline.pdf` | Percentage of the roofline of NxDI (default) and NxDI (tuned)                         | from `tuning.csv`                        | Figure 3 (Roofline of NxDI)          |
| `figure-5-versions.pdf` | Device decode step of each decode attention version                                   | from `versions.csv`                      | Figure 5 (Decode attention versions) |
| `figure-7-latency.pdf`  | TTFT and TPOT of the three main configurations                                        | from `latency.csv`                       | Figure 7 (End-to-end latency)        |
| `table-1-kernels.csv`   | TPOT or TTFT without and with each of our kernels, batch size 1                       | from `kernels.csv`                       | Table 1 (Our kernels)                |
| `table-3-latency.csv`   | TTFT and TPOT of the three main configurations                                        | from `latency.csv`                       | Table 3 (Latency per cell)           |
| `table-5-responses.csv` | First 16 words of each greedy reply, grouped by wording                               | from `replies.txt`                       | Table 5 (Greedy responses)           |

## Step-by-step Instructions to Reproduce Results

### (Step 1) CPU Only: Simulator Tests and Quick Plot Generation

On any x86_64 host, this takes about 15 minutes.
`setup.sh` builds the image in about 11 minutes and downloads the weights in 1 to 2 minutes.
`cpu-only.sh` runs the kernel tests in the CPU simulator in about a minute, then plots the report's data.

```bash
git clone --branch v1.0 https://github.com/DEVANSH-DVJ/CS598APE-NKI-Llama3.2-1B
cd CS598APE-NKI-Llama3.2-1B
./scripts/setup.sh
./scripts/cpu-only.sh
```

- `--slow`: also run the full-model test, greedy decode of the real weights with our decode kernels against PyTorch, in about 14 minutes more.

`cpu-only.sh` writes:

- `plots/paper_data/figure-*.pdf`: Figures 2, 3, 5, and 7 from the report's data.
- `plots/paper_data/table-*.csv`: Tables 1, 3, and 5 from the report's data.

### (Step 2) Lite Run

On trn1, in a clone of the repo as in Step 1, this takes about 20 minutes.
`lite.sh` measures `nxdi-default`, `nxdi-tuned`, and `ours` at batch size 1 and context length 32K, the report's headline cell, in about 5 minutes.

```bash
./scripts/setup.sh
./scripts/lite.sh
```

- `setup.sh`: about 15 minutes on a fresh host.
  It also downloads the 12 build archives of the `v1.0` release into `data/`, checks them against `SHA256SUMS`, and extracts them into `data/neffs/`.
- `data/`: an archive already there, such as `data/neffs-b1-s32768.tar.gz`, is used in place of its download.

Each run writes `plots/lite_run_<timestamp>/` and the log `lite_run_<timestamp>.log`.

- `csv/latency.csv`: raw data, one row per configuration.
- `pdf/figure-7-latency.pdf`: Figure 7 at batch size 1 and 32K, with n/a at the other cells.
- `pdf/table-3-latency.csv`: the 32K row of Table 3 at batch size 1.

Not generated in this step:

- The other cells of `latency.csv`, at batch size 4 and below 32K.
- `tuning.csv`, `kernels.csv`, `versions.csv`, `replies.txt`, and their Figures 2, 3, 5 and Tables 1, 5 (Step 3 runs them).

### (Step 3) Full Run

On trn1, after Step 2's `setup.sh`, this runs every report cell in about 2 hours.

```bash
./scripts/full.sh
```

With no section flag it runs every section, and section flags run only the sections named:

```bash
./scripts/full.sh --latency --kernels
```

| Flag         | Configs                                                       | Batch sizes | Context lengths | Data file      | Report Reference  |
| ------------ | ------------------------------------------------------------- | ----------- | --------------- | -------------- | ----------------- |
| `--tuning`   | `nxdi-default`, `nxdi-topk`, `nxdi-tuned`                     | 1, 4        | 1K to 32K       | `tuning.csv`   | Figures 2, 3      |
| `--latency`  | `nxdi-default`, `nxdi-tuned`, `ours`                          | 1, 4        | 1K to 32K       | `latency.csv`  | Figure 7, Table 3 |
| `--kernels`  | `nxdi-tuned`, `attn`, `attn-prefill`, `lmhead`, `mlp`, `ours` | 1           | 32K             | `kernels.csv`  | Table 1           |
| `--versions` | `nxdi-tuned`, `attn-v2`, `attn-v3`, `attn`                    | 1, 4        | 8K, 32K         | `versions.csv` | Figure 5          |
| `--accuracy` | `nxdi-default`, `nxdi-tuned`, `ours`                          | 1, 4        | 32K             | `replies.txt`  | Table 5           |
| `--compile`  | the cells of the sections run                                 | 1, 4        | 1K, 2K, 4K      | --             | --                |

- `--tuning` takes about 40 minutes, `--versions` about 15 minutes, and the other sections together about 55 minutes.
- `--latency` and `--accuracy` run `ours-kvwrite` in place of `ours` at batch size 4 and 32K.
- `--compile` recompiles the cells up to 4K on trn1 into `data/compiled/`, and the larger cells still load from `data/neffs/`.
- A failed cell stops the run, and a rerun with only the remaining flags picks up from there in a new run dir.

Each run writes `plots/full_run_<timestamp>/` and the log `full_run_<timestamp>.log`.

- `csv/tuning.csv`, `csv/latency.csv`, `csv/kernels.csv`, `csv/versions.csv`: raw data, one row per cell.
- `csv/replies.txt`: raw data, one block per cell.
- `pdf/figure-2-tuning.pdf`, `pdf/figure-3-roofline.pdf`: Figures 2 and 3, from `--tuning`.
- `pdf/figure-5-versions.pdf`: Figure 5, from `--versions`.
- `pdf/figure-7-latency.pdf`, `pdf/table-3-latency.csv`: Figure 7 and Table 3, from `--latency`.
- `pdf/table-1-kernels.csv`: Table 1, from `--kernels`.
- `pdf/table-5-responses.csv`: Table 5, from `--accuracy`.

### (Optional) Other Runs

`compile-all.sh` compiles every cell missing from `data/neffs/`, in parallel, on a large-memory x86_64 host, after `scripts/setup.sh` there:

```bash
./scripts/compile-all.sh ["seq_len ..."] [budget_gb]
```

- `seq_len ...`: the contexts to build, all six by default.
- `budget_gb`: the memory shared by the parallel builds, by default the available memory less 20 GB, at most 220 GB.
- Each build runs in its own container, capped at 6 GB up to 4K, 8 GB at 8K, 24 GB at 16K, 82 GB at 32K, and 117 GB at batch size 4, 32K.
  - The 32K cells need a host with about 140 GB of free memory.
- Logs go to `data/logs/compile/`, and the host needs GNU time at `/usr/bin/time`.

`pack.sh` then rebuilds the release archives from `data/neffs/`, one `data/neffs-b<batch>-s<seq_len>.tar.gz` per batch size and context length:

```bash
./scripts/pack.sh
```

`docker/run.sh` runs one cell on trn1, here a latency row appended to `<out>`:

```bash
./docker/run.sh "python run/latency.py <config> <batch> <seq_len> <out>"
```

- `run/step.py` and `run/accuracy.py` take the same arguments.

### (Optional) Cleanup/Fresh Start

```bash
./scripts/clean.sh
```

`clean.sh` keeps `data/`, and deleting it makes the next `setup.sh` download from scratch:

```bash
rm -rf data
```

## Observations

When running `full.sh`, you should observe the following trends.

### Tuning NxDI (Figure 2, Figure 3)

- The top-k kernel lowers TPOT at every batch size and context length.
- NxDI (tuned) cuts the TPOT of NxDI (default) by about 40% at batch size 1, and by 30% to 47% at batch size 4.
- In decode, NxDI (default) attains at most about a quarter of its memory roofline, and NxDI (tuned) 32% to 44%.
- In prefill, both attain about a third of their compute roofline up to 8K, and about 23% at 32K.

### Kernel Build-up (Table 1)

- At batch size 1 and 32K, each decode kernel lowers TPOT, from 10.75 ms in NxDI (tuned) to 8.51 ms in `ours`.
- The prefill attention kernel cuts TTFT almost in half, from 3131 ms to 1733 ms.
- The MLP kernel raises TTFT to 1908 ms, so `ours` leaves it out.

### Decode Attention Versions (Figure 5)

- v2 is slower than NxDI (tuned) at every batch size and context length.
- v4 (`attn`) is the fastest version at batch size 4, and at 32K it cuts the step of NxDI (tuned) by 36%.

### End-to-end Latency (Figure 7, Table 3)

- `ours` has the lowest TPOT at every batch size and context length.
- `ours` cuts the TPOT of NxDI (tuned) by 9% to 21% at batch size 1, and by 17% to 38% at batch size 4, most at 32K.
- `ours` cuts TTFT by 22% to 46% from 4K up, and changes it by about 5% at most below 4K.
- TTFT at 1K and 2K varies by tens of ms from run to run.

### Accuracy (Table 5)

- Every greedy reply is legible text.
- Wordings differ across the configurations, NxDI's two included, and each wording is its own row of `table-5-responses.csv`.

## Project Structure

- `kernels/ops/`: operator kernels, one per tensor operator.
- `kernels/model/`: model kernels that replace parts of NxDI.
- `nxdi/`: the patches that load our kernels into NxDI.
- `run/`: the latency, step, and accuracy experiments on device, and `compile.py`, which compiles one cell without a device.
- `plots/`: one script per figure or table, and the report's data.
- `tests/`: kernel tests against PyTorch.
- `docker/`: the image and its launcher.
- `format/`: the formatter and linter script.
- `data/`: weights, the release builds in `data/neffs/`, one dir per cell, `--compile` builds, profiles, and logs, not tracked.
