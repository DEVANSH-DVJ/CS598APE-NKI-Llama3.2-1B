import numpy as np
import pytest
from ml_dtypes import bfloat16

from kernels.transpose.transpose_127x511 import transpose_127x511
from kernels.transpose.transpose_128x512 import transpose_128x512
from kernels.transpose.transpose_129x513 import transpose_129x513
from kernels.transpose.transpose_256x1024 import transpose_256x1024
from tests.device import run

# one kernel per shape: one tile, two tiles per axis, one short of a tile, one past a tile
KERNELS = [
    ((128, 512), transpose_128x512),
    ((256, 1024), transpose_256x1024),
    ((127, 511), transpose_127x511),
    ((129, 513), transpose_129x513),
]
IDS = ['128x512', '256x1024', '127x511', '129x513']


@pytest.mark.parametrize('shape, transpose', KERNELS, ids=IDS)
def test_transpose(shape, transpose):
    rng = np.random.default_rng(0)
    a = rng.standard_normal(shape).astype(bfloat16)
    out = run(transpose, a)
    ref = a.astype(np.float32).T
    assert out.dtype == bfloat16
    # 2^-7 relative plus 2^-7 absolute, per element
    np.testing.assert_allclose(out.astype(np.float32), ref, rtol=2**-7, atol=2**-7)
