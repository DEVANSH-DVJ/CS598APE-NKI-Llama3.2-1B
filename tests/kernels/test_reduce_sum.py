import numpy as np
import pytest
from ml_dtypes import bfloat16

from kernels.reduce_sum.reduce_sum_127x511 import reduce_sum_127x511
from kernels.reduce_sum.reduce_sum_128x512 import reduce_sum_128x512
from kernels.reduce_sum.reduce_sum_129x513 import reduce_sum_129x513
from kernels.reduce_sum.reduce_sum_256x1024 import reduce_sum_256x1024
from tests.device import run

# one kernel per shape: one tile, two tiles per axis, one short of a tile, one past a tile
KERNELS = [
    ((128, 512), reduce_sum_128x512),
    ((256, 1024), reduce_sum_256x1024),
    ((127, 511), reduce_sum_127x511),
    ((129, 513), reduce_sum_129x513),
]
IDS = ['128x512', '256x1024', '127x511', '129x513']


@pytest.mark.parametrize('shape, reduce_sum', KERNELS, ids=IDS)
def test_reduce_sum(shape, reduce_sum):
    rng = np.random.default_rng(0)
    a = rng.standard_normal(shape).astype(bfloat16)
    out = run(reduce_sum, a)
    ref = a.astype(np.float32).sum(axis=1, keepdims=True)
    assert out.dtype == bfloat16
    # 2^-7 relative plus 2^-7 absolute, per element
    np.testing.assert_allclose(out.astype(np.float32), ref, rtol=2**-7, atol=2**-7)
