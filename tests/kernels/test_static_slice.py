import numpy as np
import pytest
from ml_dtypes import bfloat16

from kernels.static_slice.static_slice_127x511 import static_slice_127x511
from kernels.static_slice.static_slice_128x512 import static_slice_128x512
from kernels.static_slice.static_slice_129x513 import static_slice_129x513
from kernels.static_slice.static_slice_256x1024 import static_slice_256x1024
from tests.device import run

# one kernel per shape: one tile, two tiles per axis, one short of a tile, one past a tile
KERNELS = [
    ((128, 512), static_slice_128x512),
    ((256, 1024), static_slice_256x1024),
    ((127, 511), static_slice_127x511),
    ((129, 513), static_slice_129x513),
]
IDS = ['128x512', '256x1024', '127x511', '129x513']


@pytest.mark.parametrize('shape, static_slice', KERNELS, ids=IDS)
def test_static_slice(shape, static_slice):
    M, N = shape
    rng = np.random.default_rng(0)
    a = rng.standard_normal(shape).astype(bfloat16)
    out = run(static_slice, a)
    # every kernel takes rows 3 to M - 2 and columns 5 to N - 7
    ref = a.astype(np.float32)[3 : M - 2, 5 : N - 7]
    assert out.dtype == bfloat16
    # 2^-7 relative plus 2^-7 absolute, per element
    np.testing.assert_allclose(out.astype(np.float32), ref, rtol=2**-7, atol=2**-7)
