# Step-sliced tensor_copy and V load rates by wall clock (trn1).
import contextlib
import os
import statistics
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, __file__.rsplit('/opt/', 1)[0])
os.environ.setdefault('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn1')
import nki  # noqa: E402
import nki.isa as nisa  # noqa: E402
import nki.language as nl  # noqa: E402
import torch  # noqa: E402
import torch_xla  # noqa: E402

NBC = 4
S, D, R = 32768, 64, 16


@nki.jit
def step_copy(kt):
    """out[:, j, :] = kt[:, j::NBC] via tensor_copy: reorder a [128, 128*NBC] tile into blocks."""
    out = nl.ndarray((128, NBC, 128), dtype=kt.dtype, buffer=nl.shared_hbm)
    k = nl.ndarray((128, 128 * NBC), dtype=kt.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=k, src=kt)
    kb = nl.ndarray((128, NBC, 128), dtype=kt.dtype, buffer=nl.sbuf)
    for j in range(NBC):
        nisa.tensor_copy(dst=kb[:, j, :], src=k[:, j : 128 * NBC : NBC])
    nisa.dma_copy(dst=out, src=kb)
    return out


def _sink(acc, tile):
    nisa.tensor_tensor(dst=acc, data1=acc, data2=tile, op=nl.add)


@nki.jit
def empty(v):
    out = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.shared_hbm)
    acc = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)
    nisa.dma_copy(dst=out, src=acc)
    return out


@nki.jit
def v_blocks(v4):
    """v4 [S/4096, 32, 128, D]: one DMA per 128-token block, one 128 B token row per partition."""
    out = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.shared_hbm)
    acc = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)
    ng = v4.shape[0]
    for r in range(R):
        for g in range(ng):
            t = nl.ndarray((128, 32, D), dtype=v4.dtype, buffer=nl.sbuf)
            for j in range(32):
                nisa.dma_copy(dst=t[:, j, :], src=v4[g, j])
            _sink(acc, t[:, 0, :])
    nisa.dma_copy(dst=out, src=acc)
    return out


@nki.jit
def v_contig(v2):
    """v2 [128, S/128 * D]: each partition one contiguous row (S/128 tokens)."""
    out = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.shared_hbm)
    acc = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)
    w = v2.shape[1]
    for r in range(R):
        for h in range(4):
            t = nl.ndarray((128, w // 4), dtype=v2.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=t, src=v2[:, h * (w // 4) : (h + 1) * (w // 4)])
            _sink(acc, t[:, 0:D])
    nisa.dma_copy(dst=out, src=acc)
    return out


def wall(kernel, x, reps=7):
    dev = torch_xla.device()
    xt = torch.from_numpy(x).to(torch.bfloat16).to(dev)
    with contextlib.chdir(tempfile.mkdtemp(prefix='probe3-')):
        kernel(xt).cpu()  # compile + warm up
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            kernel(xt).cpu()
            ts.append(time.perf_counter() - t)
    return statistics.median(ts)


if __name__ == '__main__':
    import ml_dtypes

    from tests.device import run

    rng = np.random.default_rng(0)
    kt = rng.standard_normal((128, 128 * NBC)).astype(np.float32)
    ref = np.stack([kt[:, j::NBC] for j in range(NBC)], axis=1)
    try:
        print(
            f'[probe] step_copy: max err {np.abs(run(step_copy, kt) - ref).max():.2e}', flush=True
        )
    except Exception as e:
        print(f'[probe] step_copy: FAILED {type(e).__name__}: {str(e)[:300]}', flush=True)

    v = rng.standard_normal((S, D)).astype(ml_dtypes.bfloat16)
    mb = R * S * D * 2 / 1e6
    base = wall(empty, v)
    print(f'[probe] empty kernel {base * 1e3:.3f} ms', flush=True)
    for name, k, x in (
        ('v_blocks (128 B rows)', v_blocks, v.reshape(S // 4096, 32, 128, D)),
        ('v_contig (8 KB rows)', v_contig, v.reshape(128, S // 128 * D)),
    ):
        try:
            t = wall(k, x) - base
            print(
                f'[probe] {name}: {t * 1e3:.3f} ms for {mb:.0f} MB -> {mb / t / 1e3:.0f} GB/s',
                flush=True,
            )
        except Exception as e:
            print(f'[probe] {name}: FAILED {type(e).__name__}: {str(e)[:300]}', flush=True)
