# Optimizations

Kernels, NxDI patches and measurements on top of the baseline in `../baseline`, for Llama 3.2 1B on
trn1.2xlarge (TP=2, BF16, vLLM 0.13, Neuron SDK 2.28.1). Every number below is a `bench.py` median
(5 runs) on the shared instance, with tokens recorded for comparison.

## Results

| Config | Change | TTFT (ms) | TPOT (ms) |
|---|---|---:|---:|
| b1 1K | baseline | 37.0 | 12.05 |
| b1 1K | top-k kernel | 32-48 (by build) | 6.69-6.98 |
| b1 8K | baseline | 340.2 | 13.21 |
| b1 8K | top-k kernel | 334.8 | 7.95 |
| b1 8K | top-k kernel + rotary table | 331.5 | 7.88 |
| b1 8K | top-k kernel + transposed K cache | 346.4 | 7.79 |
| b4 8K | baseline | 1395.3 | 20.94 |
| b4 8K | top-k kernel | 1374.1 | 15.65 |
| b4 8K | transposed K cache | 1387.9 | 17.47 |
| b4 8K | top-k kernel + transposed K cache | 1365.2 | 12.29 |
| b4 8K | top-k kernel + transposed K cache + rotary table | 1359.4 | 12.32 |

- **Top-k kernel** (`on_device_sampling_config.top_k_kernel_enabled`): NxD's rotated top-k replaces the
  generic top-k that took 5.6 ms of each decode step. It is exact and breaks ties like the generic one
  (`tests/test_topk_rotated.py`).
- **Transposed K cache** (`k_cache_transposed`): K reads become contiguous rows. Within the logprob noise
  of NxD's own fused-QKV path (`logprob_check.py`); at b1 8K it costs 11.6 ms of TTFT for 0.16 ms of TPOT.
- **Rotary table** (`OPT_KERNELS=rope`): prefill cos/sin from a host-computed table, about 1.5 ms per
  sequence at 8K; also within the logprob noise.
- Token differences between builds are BF16 near-ties: every variant, including NxD's fused-QKV path,
  first differs where the baseline's top-2 gap is one BF16 step (0.0625).
- The 1K TTFT varies from 32 to 48 ms across builds with the same prefill graph (stable within a build);
  the cause is open.

## Kernels that do not gain yet

- `kernels/decode_attn.py`: decode attention over the transposed cache; correct to 32K, slower end to end
  than the compiler (14.49 vs 12.29 ms TPOT at b4 8K).
- `kernels/mlp_decode.py`: decode MLP at 350 GB/s standalone against the compiler's ~240; inside the decode
  graph an extra 0.69 GB per step of intermediate copies cancels the gain (cause open).
- `kernels/k_transpose.py` (`OPT_KERNELS=kvwrite`): prefill writes K into the transposed cache with its own
  kernel and a constant-index write, while decode keeps its path; tokens unchanged, but b1 8K TTFT is
  349.9 ms against 346.3 with NxD's write and 334.8 without the transposed cache (that gap is still unexplained).

## Tools

| Path | Does |
|---|---|
| `sweep.sh`, `*.txt` | one bench run per variant (NxDI overrides, `OPT_KERNELS`), under the NeuronCore lock |
| `devrun.sh` | runs a command holding the NeuronCore lock |
| `hook/`, `nxdi_patch.py` | installs the `OPT_KERNELS` patches inside vLLM's engine process |
| `logprob_check.py`, `logprob_compare.py` | host-sampling logprobs and the first divergence between builds |
| `probe/kernel_profile.py` | device time and DMA picture of one kernel call |
| `probe/dma_profile.py` | DMA bytes, queues, descriptor types and rate of an exported trace |

32K and 128K are not measured: their builds need more host RAM than the instance has.
