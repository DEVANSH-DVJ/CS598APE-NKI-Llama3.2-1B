import numpy as np
import pytest
from ml_dtypes import bfloat16

from kernels.broadcast.broadcast_col_127x511 import broadcast_col_127x511
from kernels.broadcast.broadcast_col_128x512 import broadcast_col_128x512
from kernels.broadcast.broadcast_col_129x513 import broadcast_col_129x513
from kernels.broadcast.broadcast_col_256x1024 import broadcast_col_256x1024
from kernels.broadcast.broadcast_row_127x511 import broadcast_row_127x511
from kernels.broadcast.broadcast_row_128x512 import broadcast_row_128x512
from kernels.broadcast.broadcast_row_129x513 import broadcast_row_129x513
from kernels.broadcast.broadcast_row_256x1024 import broadcast_row_256x1024
from tests.device import run

# one kernel per output shape: one tile, two tiles per axis, one short of a tile, one past a tile
ROW_KERNELS = [
    ((128, 512), broadcast_row_128x512),
    ((256, 1024), broadcast_row_256x1024),
    ((127, 511), broadcast_row_127x511),
    ((129, 513), broadcast_row_129x513),
]
COL_KERNELS = [
    ((128, 512), broadcast_col_128x512),
    ((256, 1024), broadcast_col_256x1024),
    ((127, 511), broadcast_col_127x511),
    ((129, 513), broadcast_col_129x513),
]
IDS = ['128x512', '256x1024', '127x511', '129x513']


@pytest.mark.parametrize('shape, broadcast_row', ROW_KERNELS, ids=IDS)
def test_broadcast_row(shape, broadcast_row):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, shape[1])).astype(bfloat16)
    out = run(broadcast_row, x)
    ref = np.broadcast_to(x.astype(np.float32), shape)
    assert out.dtype == bfloat16
    # 2^-7 relative plus 2^-7 absolute, per element
    np.testing.assert_allclose(out.astype(np.float32), ref, rtol=2**-7, atol=2**-7)


@pytest.mark.parametrize('shape, broadcast_col', COL_KERNELS, ids=IDS)
def test_broadcast_col(shape, broadcast_col):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((shape[0], 1)).astype(bfloat16)
    out = run(broadcast_col, x)
    ref = np.broadcast_to(x.astype(np.float32), shape)
    assert out.dtype == bfloat16
    # 2^-7 relative plus 2^-7 absolute, per element
    np.testing.assert_allclose(out.astype(np.float32), ref, rtol=2**-7, atol=2**-7)
