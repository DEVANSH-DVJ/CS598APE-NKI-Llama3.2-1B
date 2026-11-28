# Matmul kernel against NumPy.
import ml_dtypes
import numpy as np
import pytest

from kernels.ops.matmul import matmul
from tests import device
from tests.device import f32, normal

# (M, K, N): one tile, two per axis, short, past, two plus an edge
SHAPES = [(128, 128, 512), (256, 1024, 1024), (127, 511, 513), (129, 513, 511), (257, 1025, 1025)]
TOL = 2**-7  # BF16 output, per element


@pytest.mark.parametrize('shape', SHAPES, ids=lambda shape: 'x'.join(map(str, shape)))
def test_matmul_matches_reference(shape):
    rng = np.random.default_rng(0)
    M, K, N = shape
    a, b = normal(rng, (M, K)), normal(rng, (K, N))
    out = device.run(matmul, a, b)
    assert out.dtype == ml_dtypes.bfloat16
    np.testing.assert_allclose(out.astype(np.float32), f32(a) @ f32(b), rtol=TOL, atol=TOL)
