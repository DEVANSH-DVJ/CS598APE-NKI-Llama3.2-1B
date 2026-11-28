# Decode MLP kernel against an FP32 NumPy reference.
import numpy as np
import pytest

from kernels.model.decode_mlp import decode_mlp
from tests import device
from tests.device import f32, normal, rounded

H, NI = 2048, 4096  # hidden, intermediate per TP rank
RTOL, ATOL = 2**-8, 2**-12  # FP32 accumulation, BF16 output


@pytest.mark.parametrize('B', [1, 4])
def test_decode_mlp_matches_reference(B):
    rng = np.random.default_rng(0)
    x = normal(rng, (B, H))
    gw, uw = normal(rng, (H, NI), H**-0.5), normal(rng, (H, NI), H**-0.5)
    dw = normal(rng, (NI, H), NI**-0.5)

    g, u = f32(x) @ f32(gw), f32(x) @ f32(uw)
    # the kernel rounds the gated product to BF16
    ref = rounded(g / (1 + np.exp(-g)) * u) @ f32(dw)

    out = device.run(decode_mlp, np.ascontiguousarray(x.T), gw, uw, dw)
    np.testing.assert_allclose(out.astype(np.float32), ref, rtol=RTOL, atol=ATOL)
