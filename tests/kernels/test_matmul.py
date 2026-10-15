import numpy as np
import pytest
from ml_dtypes import bfloat16

from kernels.matmul.matmul_127x511x513 import matmul_127x511x513
from kernels.matmul.matmul_128x128x512 import matmul_128x128x512
from kernels.matmul.matmul_129x513x511 import matmul_129x513x511
from kernels.matmul.matmul_256x1024x1024 import matmul_256x1024x1024
from tests.device import run

# one kernel per (M, K, N): single tiles, two tiles per axis, ragged short and past a tile
KERNELS = [
    ((128, 128, 512), matmul_128x128x512),
    ((256, 1024, 1024), matmul_256x1024x1024),
    ((127, 511, 513), matmul_127x511x513),
    ((129, 513, 511), matmul_129x513x511),
]
IDS = ['128x128x512', '256x1024x1024', '127x511x513', '129x513x511']


@pytest.mark.parametrize('shape, matmul', KERNELS, ids=IDS)
def test_matmul(shape, matmul):
    M, K, N = shape
    rng = np.random.default_rng(0)
    a = rng.standard_normal((M, K)).astype(bfloat16)
    b = rng.standard_normal((K, N)).astype(bfloat16)
    out = run(matmul, a, b)
    ref = a.astype(np.float32) @ b.astype(np.float32)
    assert out.dtype == bfloat16
    # 2^-7 relative plus 2^-7 absolute, per element
    np.testing.assert_allclose(out.astype(np.float32), ref, rtol=2**-7, atol=2**-7)
