# NKI Kernels for Llama 3.2 1B on AWS Trainium

Kernels written in the Neuron Kernel Interface (NKI) for Llama 3.2 1B inference on a trn1.2xlarge, and the vLLM baseline they are measured against.
The workload is the NKI Llama contest's: contexts of 1K to 128K tokens at batch sizes one to four, in BF16.

Team Big O No (CS598APE, UIUC): Devansh Jain and Yikang Yue.

## Layout

```
setup.sh            creates the project venv on a trn1 instance
requirements.txt    pinned Neuron SDK 2.28.1 stack, plus pytest and ruff
docker/             CPU image with the NKI simulator, for machines without a Neuron device
kernels/            one folder per operator with one NKI kernel per shape
tutorials/          the NKI tutorial kernels
tests/              one test file per operator and per tutorial, against NumPy; tests/device.py runs a kernel on hardware or in the simulator
baseline/           vLLM baseline: benchmark, profiling, and time attribution (see its README)
format/format.sh    ruff format and lint
```

## Instance setup

|               |                                                                                                  |
| ------------- | ------------------------------------------------------------------------------------------------ |
| Instance type | trn1.2xlarge: 1 Trainium chip, 2 NeuronCore-v2, 32 GB device memory, 8 vCPUs, 32 GiB host memory |
| AMI           | Deep Learning AMI Neuron (Ubuntu 24.04) 20260818                                                 |

The AMI ships Python 3.12, the Neuron driver, runtime, and tools (`neuron-ls`, `neuron-explorer`, `neuron-profile`).
The Python stack comes from `requirements.txt`: Neuron SDK 2.28.1 is the last release whose vLLM plugin supports trn1, and the AMI's newer runtime runs it.

```bash
git clone git@github.com:DEVANSH-DVJ/CS598APE-NKI-Llama3.2-1B.git
cd CS598APE-NKI-Llama3.2-1B
./setup.sh ~/venv                 # a few minutes; ends with "imports ok"
source ~/venv/bin/activate
neuron-ls                         # lists one device with 2 cores
```

Before a hardware run, check that no other process holds a NeuronCore: `fuser -v /dev/neuron*` prints nothing when the cores are free.

## Kernels and tests

Kernels are written with the standalone `nki` package and use only the API shared by two versions of it:

| Where                              | NKI                           | Runs kernels                          |
| ---------------------------------- | ----------------------------- | ------------------------------------- |
| trn1 instance, `~/venv`            | 0.2.0, from Neuron SDK 2.28.1 | on the NeuronCores, through torch-xla |
| any other machine, `docker/` image | 0.6.0, CPU only               | in the NKI simulator, set to trn1     |

The tests launch every kernel through `tests.device.run`, which takes and returns NumPy arrays and picks the target itself: the NeuronCores when the host has a Neuron device (`/dev/neuron*`), the simulator otherwise.
NKI 0.2.0 has no simulator, and 0.6.0 does not compile with the SDK 2.28.1 compiler.

Each operator has one kernel per shape, written for that shape alone: 128 x 512 is one tile, 256 x 1024 is two tiles on each axis, 127 x 511 falls one short of a tile on both axes, and 129 x 513 one past.
Matmul takes them as M x K x N (128 x 128 x 512 and so on); concatenate and broadcast have a kernel per axis as well.
Each kernel is checked against the same operator in NumPy in FP32.
A BF16 output passes within 2^-7 relative plus 2^-7 absolute per element; integer and cast outputs must match exactly.

```bash
python -m pytest -q                         # on a trn1 instance, in ~/venv
./docker/build.sh                           # elsewhere: build the simulator image once
./docker/run.sh "python -m pytest -q"       # then run the suite in it
```

## Formatting

Ruff runs in either environment: `./format/format.sh` on a trn1 instance, or `./docker/run.sh ./format/format.sh` elsewhere.

```bash
./format/format.sh                # whole tree
./format/format.sh kernels tests  # given paths
```

## License

Apache-2.0, see `LICENSE`.
