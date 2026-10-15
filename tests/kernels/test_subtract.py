import numpy as np
import pytest
from ml_dtypes import bfloat16

from kernels.subtract.subtract_127x511 import subtract_127x511
from kernels.subtract.subtract_128x512 import subtract_128x512
from kernels.subtract.subtract_129x513 import subtract_129x513
from kernels.subtract.subtract_256x1024 import subtract_256x1024
from tests.device import run

# one kernel per shape: one tile, two tiles per axis, one short of a tile, one past a tile
KERNELS = [
    ((128, 512), subtract_128x512),
    ((256, 1024), subtract_256x1024),
    ((127, 511), subtract_127x511),
    ((129, 513), subtract_129x513),
]
IDS = ['128x512', '256x1024', '127x511', '129x513']


@pytest.mark.parametrize('shape, subtract', KERNELS, ids=IDS)
def test_subtract(shape, subtract):
    rng = np.random.default_rng(0)
    a = rng.standard_normal(shape).astype(bfloat16)
    b = rng.standard_normal(shape).astype(bfloat16)
    out = run(subtract, a, b)
    ref = a.astype(np.float32) - b.astype(np.float32)
    assert out.dtype == bfloat16
    # 2^-7 relative plus 2^-7 absolute, per element
    np.testing.assert_allclose(out.astype(np.float32), ref, rtol=2**-7, atol=2**-7)
