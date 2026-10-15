import numpy as np
import pytest
from ml_dtypes import bfloat16

from kernels.sigmoid.sigmoid_127x511 import sigmoid_127x511
from kernels.sigmoid.sigmoid_128x512 import sigmoid_128x512
from kernels.sigmoid.sigmoid_129x513 import sigmoid_129x513
from kernels.sigmoid.sigmoid_256x1024 import sigmoid_256x1024
from tests.device import run

# one kernel per shape: one tile, two tiles per axis, one short of a tile, one past a tile
KERNELS = [
    ((128, 512), sigmoid_128x512),
    ((256, 1024), sigmoid_256x1024),
    ((127, 511), sigmoid_127x511),
    ((129, 513), sigmoid_129x513),
]
IDS = ['128x512', '256x1024', '127x511', '129x513']


@pytest.mark.parametrize('shape, sigmoid', KERNELS, ids=IDS)
def test_sigmoid(shape, sigmoid):
    rng = np.random.default_rng(0)
    a = rng.standard_normal(shape).astype(bfloat16)
    out = run(sigmoid, a)
    ref = 1 / (1 + np.exp(-a.astype(np.float32)))
    assert out.dtype == bfloat16
    # 2^-7 relative plus 2^-7 absolute, per element
    np.testing.assert_allclose(out.astype(np.float32), ref, rtol=2**-7, atol=2**-7)
