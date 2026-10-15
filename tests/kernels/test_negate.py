import numpy as np
import pytest
from ml_dtypes import bfloat16

from kernels.negate.negate_127x511 import negate_127x511
from kernels.negate.negate_128x512 import negate_128x512
from kernels.negate.negate_129x513 import negate_129x513
from kernels.negate.negate_256x1024 import negate_256x1024
from tests.device import run

# one kernel per shape: one tile, two tiles per axis, one short of a tile, one past a tile
KERNELS = [
    ((128, 512), negate_128x512),
    ((256, 1024), negate_256x1024),
    ((127, 511), negate_127x511),
    ((129, 513), negate_129x513),
]
IDS = ['128x512', '256x1024', '127x511', '129x513']


@pytest.mark.parametrize('shape, negate', KERNELS, ids=IDS)
def test_negate(shape, negate):
    rng = np.random.default_rng(0)
    a = rng.standard_normal(shape).astype(bfloat16)
    out = run(negate, a)
    ref = -a.astype(np.float32)
    assert out.dtype == bfloat16
    # 2^-7 relative plus 2^-7 absolute, per element
    np.testing.assert_allclose(out.astype(np.float32), ref, rtol=2**-7, atol=2**-7)
