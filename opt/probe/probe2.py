# Step-sliced matmul operands and V load rates (trn1).
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit('/opt/', 1)[0])
import nki  # noqa: E402
import nki.isa as nisa  # noqa: E402
import nki.language as nl  # noqa: E402

from tests.device import run  # noqa: E402

NBC = 4
S, D, R = 8192, 64, 8


@nki.jit
def step_stationary(kt, q):
    out = nl.ndarray((NBC, 128, 8), dtype=nl.float32, buffer=nl.shared_hbm)
    k = nl.ndarray((128, 128 * NBC), dtype=kt.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=k, src=kt)
    qq = nl.ndarray((128, 8), dtype=q.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=qq, src=q)
    for j in range(NBC):
        ps = nl.ndarray((128, 8), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps, stationary=k[:, j : 128 * NBC : NBC], moving=qq)
        o = nl.ndarray((128, 8), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=o, src=ps)
        nisa.dma_copy(dst=out[j], src=o)
    return out


@nki.jit
def step_moving(kt, q):
    """out[j] = q.T @ kt[:, j::NBC]: [8, 128] per j, the step slice as the moving operand."""
    out = nl.ndarray((NBC, 8, 128), dtype=nl.float32, buffer=nl.shared_hbm)
    k = nl.ndarray((128, 128 * NBC), dtype=kt.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=k, src=kt)
    qq = nl.ndarray((128, 8), dtype=q.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=qq, src=q)
    for j in range(NBC):
        ps = nl.ndarray((8, 128), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps, stationary=qq, moving=k[:, j : 128 * NBC : NBC])
        o = nl.ndarray((8, 128), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=o, src=ps)
        nisa.dma_copy(dst=out[j], src=o)
    return out


def _sink(acc, tile):
    nisa.tensor_tensor(dst=acc, data1=acc, data2=tile, op=nl.add)


@nki.jit
def v_rows128(v):
    """V [S, 64] in 128-token blocks, one 128 B row per partition: S/128 DMAs per pass."""
    out = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.shared_hbm)
    acc = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)
    for r in range(R):
        for j in range(S // 128):
            t = nl.ndarray((128, D), dtype=v.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=t, src=v[j * 128 : (j + 1) * 128, :])
            _sink(acc, t)
    nisa.dma_copy(dst=out, src=acc)
    return out


@nki.jit
def v_contig(v):
    """V [S, 64] viewed [128, S/128 * 64]: one contiguous 8 KB row per partition, one DMA."""
    out = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.shared_hbm)
    acc = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)
    nb = S // 128
    for r in range(R):
        t = nl.ndarray((128, nb * D), dtype=v.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=v.reshape((128, nb * D)))
        for j in range(nb):
            _sink(acc, t[:, j * D : (j + 1) * D])
    nisa.dma_copy(dst=out, src=acc)
    return out


@nki.jit
def kt_rows(kt):
    """K^T [128, S] (two heads x 64 dims): each partition one contiguous 16 KB row a pass."""
    out = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.shared_hbm)
    acc = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)
    for r in range(R):
        t = nl.ndarray((128, S), dtype=kt.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=kt)
        for j in range(S // 128 // 2):
            _sink(acc, t[:, j * D : (j + 1) * D])
    nisa.dma_copy(dst=out, src=acc)
    return out


if __name__ == '__main__':
    import ml_dtypes

    rng = np.random.default_rng(0)
    kt = rng.standard_normal((128, 128 * NBC)).astype(np.float32)
    q = rng.standard_normal((128, 8)).astype(np.float32)
    for f, ref in (
        (step_stationary, np.stack([kt[:, j::NBC].T @ q for j in range(NBC)])),
        (step_moving, np.stack([q.T @ kt[:, j::NBC] for j in range(NBC)])),
    ):
        name = f.func.__name__ if hasattr(f, 'func') else str(f)
        try:
            print(f'[probe] {name}: max err {np.abs(run(f, kt, q) - ref).max():.2e}', flush=True)
        except Exception as e:
            print(f'[probe] {name}: FAILED {type(e).__name__}: {str(e)[:300]}', flush=True)

    v = rng.standard_normal((S, D)).astype(ml_dtypes.bfloat16)
    k2 = rng.standard_normal((128, S)).astype(ml_dtypes.bfloat16)
    mb = R * S * D * 2 / 1e6
    for f, x, moved in ((v_rows128, v, mb), (v_contig, v, mb), (kt_rows, k2, 2 * mb)):
        name = f.func.__name__ if hasattr(f, 'func') else str(f)
        try:
            bench = nki.benchmark(warmup=5, iters=20)(f.func if hasattr(f, 'func') else f)
            bench(x)
            lat = bench.benchmark_result.nc_latency.get_latency_percentile(50) / 1e3
            print(
                f'[probe] {name}: p50 {lat:.1f} us, {moved:.1f} MB, {moved / lat * 1e3:.1f} GB/s',
                flush=True,
            )
        except Exception as e:
            print(f'[probe] {name}: bench FAILED {type(e).__name__}: {str(e)[:300]}', flush=True)
