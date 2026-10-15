import numpy as np
import pytest
from ml_dtypes import bfloat16

from kernels.dynamic_update_slice.dynamic_update_slice_127x511 import dynamic_update_slice_127x511
from kernels.dynamic_update_slice.dynamic_update_slice_128x512 import dynamic_update_slice_128x512
from kernels.dynamic_update_slice.dynamic_update_slice_129x513 import dynamic_update_slice_129x513
from kernels.dynamic_update_slice.dynamic_update_slice_256x1024 import (
    dynamic_update_slice_256x1024,
)
from tests.device import run

# one kernel per shape: one tile, two tiles per axis, one short of a tile, one past a tile
KERNELS = [
    ((128, 512), dynamic_update_slice_128x512),
    ((256, 1024), dynamic_update_slice_256x1024),
    ((127, 511), dynamic_update_slice_127x511),
    ((129, 513), dynamic_update_slice_129x513),
]
IDS = ['128x512', '256x1024', '127x511', '129x513']
OFFSET = 37


@pytest.mark.parametrize('shape, dynamic_update_slice', KERNELS, ids=IDS)
def test_dynamic_update_slice(shape, dynamic_update_slice):
    T, N = shape
    rng = np.random.default_rng(0)
    # rows past the update stay inside the cache, so a stray write would show
    cache = rng.standard_normal((T + 200, N)).astype(bfloat16)
    update = rng.standard_normal((T, N)).astype(bfloat16)
    offset = np.array([OFFSET], dtype=np.int32)
    out = run(dynamic_update_slice, cache, update, offset)
    ref = cache.astype(np.float32)
    ref[OFFSET : OFFSET + T] = update.astype(np.float32)
    assert out.dtype == bfloat16
    # 2^-7 relative plus 2^-7 absolute, per element
    np.testing.assert_allclose(out.astype(np.float32), ref, rtol=2**-7, atol=2**-7)
