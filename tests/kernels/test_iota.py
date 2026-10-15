import numpy as np
import pytest

from kernels.iota.iota_127x511 import iota_127x511
from kernels.iota.iota_128x512 import iota_128x512
from kernels.iota.iota_129x513 import iota_129x513
from kernels.iota.iota_256x1024 import iota_256x1024
from tests.device import run

# one kernel per shape: one tile, two tiles per axis, one short of a tile, one past a tile
KERNELS = [
    ((128, 512), iota_128x512),
    ((256, 1024), iota_256x1024),
    ((127, 511), iota_127x511),
    ((129, 513), iota_129x513),
]
IDS = ['128x512', '256x1024', '127x511', '129x513']


@pytest.mark.parametrize('shape, iota', KERNELS, ids=IDS)
def test_iota_rows(shape, iota):
    M, N = shape
    like = np.zeros(shape, dtype=np.int32)
    out = run(iota, like, 0)
    ref = np.broadcast_to(np.arange(M, dtype=np.int32)[:, None], (M, N))
    assert out.dtype == np.int32
    np.testing.assert_array_equal(out, ref)


@pytest.mark.parametrize('shape, iota', KERNELS, ids=IDS)
def test_iota_cols(shape, iota):
    M, N = shape
    like = np.zeros(shape, dtype=np.int32)
    out = run(iota, like, 1)
    ref = np.broadcast_to(np.arange(N, dtype=np.int32)[None, :], (M, N))
    assert out.dtype == np.int32
    np.testing.assert_array_equal(out, ref)
