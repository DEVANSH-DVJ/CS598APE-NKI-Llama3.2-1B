import numpy as np
import pytest
from ml_dtypes import bfloat16

from kernels.gather.gather_127x511 import gather_127x511
from kernels.gather.gather_128x512 import gather_128x512
from kernels.gather.gather_129x513 import gather_129x513
from kernels.gather.gather_256x1024 import gather_256x1024
from tests.device import run

# one kernel per shape: one tile, two tiles per axis, one short of a tile, one past a tile
KERNELS = [
    ((128, 512), gather_128x512),
    ((256, 1024), gather_256x1024),
    ((127, 511), gather_127x511),
    ((129, 513), gather_129x513),
]
IDS = ['128x512', '256x1024', '127x511', '129x513']
VOCAB = 1000


@pytest.mark.parametrize('shape, gather', KERNELS, ids=IDS)
def test_gather(shape, gather):
    T, D = shape
    rng = np.random.default_rng(0)
    table = rng.standard_normal((VOCAB, D)).astype(bfloat16)
    ids = rng.integers(0, VOCAB, size=T).astype(np.int32)
    out = run(gather, table, ids)
    ref = table.astype(np.float32)[ids]
    assert out.dtype == bfloat16
    # 2^-7 relative plus 2^-7 absolute, per element
    np.testing.assert_allclose(out.astype(np.float32), ref, rtol=2**-7, atol=2**-7)
