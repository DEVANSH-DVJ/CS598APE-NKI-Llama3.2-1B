import numpy as np
import pytest
from ml_dtypes import bfloat16

from kernels.divide.divide_127x511 import divide_127x511
from kernels.divide.divide_128x512 import divide_128x512
from kernels.divide.divide_129x513 import divide_129x513
from kernels.divide.divide_256x1024 import divide_256x1024
from tests.device import run

# one kernel per shape: one tile, two tiles per axis, one short of a tile, one past a tile
KERNELS = [
    ((128, 512), divide_128x512),
    ((256, 1024), divide_256x1024),
    ((127, 511), divide_127x511),
    ((129, 513), divide_129x513),
]
IDS = ['128x512', '256x1024', '127x511', '129x513']


@pytest.mark.parametrize('shape, divide', KERNELS, ids=IDS)
def test_divide(shape, divide):
    rng = np.random.default_rng(0)
    a = rng.standard_normal(shape).astype(bfloat16)
    # divisors at least 0.5 in magnitude
    b = rng.standard_normal(shape)
    b = (np.sign(b) * (np.abs(b) + 0.5)).astype(bfloat16)
    out = run(divide, a, b)
    ref = a.astype(np.float32) / b.astype(np.float32)
    assert out.dtype == bfloat16
    # 2^-7 relative plus 2^-7 absolute, per element
    np.testing.assert_allclose(out.astype(np.float32), ref, rtol=2**-7, atol=2**-7)
