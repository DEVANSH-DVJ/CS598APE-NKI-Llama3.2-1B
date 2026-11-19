# Step-sliced and 3D-sliced stationary operands (trn1).
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit('/opt/', 1)[0])
import nki  # noqa: E402
import nki.isa as nisa  # noqa: E402
import nki.language as nl  # noqa: E402

from tests.device import run  # noqa: E402

NBC = 4


@nki.jit
def step_stationary(kt, q):
    """out[j] = kt[:, j::NBC].T @ q for kt [128, 128*NBC], q [128, 8]: a step-sliced stationary."""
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
def view3d_stationary(kt, q):
    """Same product with kt loaded into a [128, 128, NBC] tile and sliced as k3[:, :, j]."""
    out = nl.ndarray((NBC, 128, 8), dtype=nl.float32, buffer=nl.shared_hbm)
    k3 = nl.ndarray((128, 128, NBC), dtype=kt.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=k3, src=kt.reshape((128, 128, NBC)))
    qq = nl.ndarray((128, 8), dtype=q.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=qq, src=q)
    for j in range(NBC):
        ps = nl.ndarray((128, 8), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps, stationary=k3[:, :, j], moving=qq)
        o = nl.ndarray((128, 8), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=o, src=ps)
        nisa.dma_copy(dst=out[j], src=o)
    return out


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    kt = rng.standard_normal((128, 128 * NBC)).astype(np.float32)
    q = rng.standard_normal((128, 8)).astype(np.float32)
    ref = np.stack([kt[:, j::NBC].T @ q for j in range(NBC)])
    for f in (step_stationary, view3d_stationary):
        try:
            out = run(f, kt, q)
            print(f.__name__ if hasattr(f, '__name__') else f, 'max err', np.abs(out - ref).max())
        except Exception as e:
            print(f, 'FAILED:', type(e).__name__, str(e)[:400])
