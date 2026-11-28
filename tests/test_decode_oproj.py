# Decode O projection kernel against an FP32 NumPy reference.
import numpy as np
import pytest

from kernels.model.decode_oproj import decode_oproj
from tests import device
from tests.device import f32, normal

NQ, H = 1024, 2048  # attention columns per TP rank, hidden
TOL = 2**-7  # BF16 output of unit scale


@pytest.mark.parametrize('B', [1, 4])
def test_decode_oproj_matches_reference(B):
    rng = np.random.default_rng(0)
    x, w = normal(rng, (B, NQ)), normal(rng, (NQ, H), NQ**-0.5)
    ref = f32(x) @ f32(w)

    out = device.run(decode_oproj, x.reshape(B, 128, NQ // 128), w.reshape(128, NQ // 128, H))
    np.testing.assert_allclose(out.astype(np.float32), ref, rtol=TOL, atol=TOL)
