# Prefill MLP kernel against an FP32 NumPy reference.
import ml_dtypes
import numpy as np
import pytest

from kernels.model.prefill_mlp import prefill_mlp
from tests import device
from tests.device import rounded

H, NI = 2048, 4096  # hidden, intermediate per TP rank
EPS = 1e-5
TOL = 2**-7  # BF16 normalized input and output, per element


@pytest.mark.parametrize('N', [512, 1024])
def test_prefill_mlp_matches_reference(N):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((N, H)) * rng.uniform(0.1, 4, (N, 1))
    # rows with mean square near eps
    x[:8] *= 1e-2
    x, w = rounded(x), rounded(rng.uniform(0.5, 1.5, H))
    gw, uw = (rounded(rng.standard_normal((H, NI)) / np.sqrt(H)) for _ in range(2))
    dw = rounded(rng.standard_normal((NI, H)) / np.sqrt(NI))

    # LlamaRMSNorm: FP32 statistics, both products rounded to BF16
    xn = rounded(w * rounded(x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)))
    g, u = xn @ gw, xn @ uw
    # the kernel rounds the gated product to BF16
    ref = rounded(g / (1 + np.exp(-g)) * u) @ dw

    b = ml_dtypes.bfloat16
    gamma = np.ascontiguousarray(w.reshape(H // 128, 128).T)
    out = device.run(prefill_mlp, x.astype(b), gamma, gw.astype(b), uw.astype(b), dw.astype(b), EPS)
    np.testing.assert_allclose(out.astype(np.float32), ref, rtol=TOL, atol=TOL)
