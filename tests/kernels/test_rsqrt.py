import numpy as np
import pytest
from ml_dtypes import bfloat16

from kernels.rsqrt.rsqrt_127x511 import rsqrt_127x511
from kernels.rsqrt.rsqrt_128x512 import rsqrt_128x512
from kernels.rsqrt.rsqrt_129x513 import rsqrt_129x513
from kernels.rsqrt.rsqrt_256x1024 import rsqrt_256x1024
from tests.device import run

# one kernel per shape: one tile, two tiles per axis, one short of a tile, one past a tile
KERNELS = [
    ((128, 512), rsqrt_128x512),
    ((256, 1024), rsqrt_256x1024),
    ((127, 511), rsqrt_127x511),
    ((129, 513), rsqrt_129x513),
]
IDS = ['128x512', '256x1024', '127x511', '129x513']


@pytest.mark.parametrize('shape, rsqrt', KERNELS, ids=IDS)
def test_rsqrt(shape, rsqrt):
    rng = np.random.default_rng(0)
    # positive inputs, at least 0.125
    a = (np.abs(rng.standard_normal(shape)) + 0.125).astype(bfloat16)
    out = run(rsqrt, a)
    ref = 1 / np.sqrt(a.astype(np.float32))
    assert out.dtype == bfloat16
    # 2^-7 relative plus 2^-7 absolute, per element
    np.testing.assert_allclose(out.astype(np.float32), ref, rtol=2**-7, atol=2**-7)
