import numpy as np
import pytest
from ml_dtypes import bfloat16

from kernels.reduce_max.reduce_max_127x511 import reduce_max_127x511
from kernels.reduce_max.reduce_max_128x512 import reduce_max_128x512
from kernels.reduce_max.reduce_max_129x513 import reduce_max_129x513
from kernels.reduce_max.reduce_max_256x1024 import reduce_max_256x1024
from tests.device import run

# one kernel per shape: one tile, two tiles per axis, one short of a tile, one past a tile
KERNELS = [
    ((128, 512), reduce_max_128x512),
    ((256, 1024), reduce_max_256x1024),
    ((127, 511), reduce_max_127x511),
    ((129, 513), reduce_max_129x513),
]
IDS = ['128x512', '256x1024', '127x511', '129x513']


@pytest.mark.parametrize('shape, reduce_max', KERNELS, ids=IDS)
def test_reduce_max(shape, reduce_max):
    rng = np.random.default_rng(0)
    # all-negative rows expose padding read as zero
    a = (rng.standard_normal(shape) - 4).astype(bfloat16)
    out = run(reduce_max, a)
    ref = a.astype(np.float32).max(axis=1, keepdims=True)
    assert out.dtype == bfloat16
    # 2^-7 relative plus 2^-7 absolute, per element
    np.testing.assert_allclose(out.astype(np.float32), ref, rtol=2**-7, atol=2**-7)
