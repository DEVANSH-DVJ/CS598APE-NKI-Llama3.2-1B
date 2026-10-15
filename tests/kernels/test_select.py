import numpy as np
import pytest
from ml_dtypes import bfloat16

from kernels.select.select_127x511 import select_127x511
from kernels.select.select_128x512 import select_128x512
from kernels.select.select_129x513 import select_129x513
from kernels.select.select_256x1024 import select_256x1024
from tests.device import run

# one kernel per shape: one tile, two tiles per axis, one short of a tile, one past a tile
KERNELS = [
    ((128, 512), select_128x512),
    ((256, 1024), select_256x1024),
    ((127, 511), select_127x511),
    ((129, 513), select_129x513),
]
IDS = ['128x512', '256x1024', '127x511', '129x513']


@pytest.mark.parametrize('shape, select', KERNELS, ids=IDS)
def test_select(shape, select):
    rng = np.random.default_rng(0)
    pred = (rng.random(shape) < 0.5).astype(np.uint8)
    a = rng.standard_normal(shape).astype(bfloat16)
    b = rng.standard_normal(shape).astype(bfloat16)
    out = run(select, pred, a, b)
    ref = np.where(pred, a.astype(np.float32), b.astype(np.float32))
    assert out.dtype == bfloat16
    # 2^-7 relative plus 2^-7 absolute, per element
    np.testing.assert_allclose(out.astype(np.float32), ref, rtol=2**-7, atol=2**-7)
