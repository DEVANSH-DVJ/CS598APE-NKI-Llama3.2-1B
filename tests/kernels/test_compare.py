import numpy as np
import pytest
from ml_dtypes import bfloat16

from kernels.compare.compare_127x511 import compare_127x511
from kernels.compare.compare_128x512 import compare_128x512
from kernels.compare.compare_129x513 import compare_129x513
from kernels.compare.compare_256x1024 import compare_256x1024
from tests.device import run

# one kernel per shape: one tile, two tiles per axis, one short of a tile, one past a tile
KERNELS = [
    ((128, 512), compare_128x512),
    ((256, 1024), compare_256x1024),
    ((127, 511), compare_127x511),
    ((129, 513), compare_129x513),
]
IDS = ['128x512', '256x1024', '127x511', '129x513']

OPS = [
    ('eq', np.equal),
    ('ne', np.not_equal),
    ('lt', np.less),
    ('le', np.less_equal),
    ('gt', np.greater),
    ('ge', np.greater_equal),
]


@pytest.mark.parametrize('op, ref', OPS, ids=[op for op, _ in OPS])
@pytest.mark.parametrize('shape, compare', KERNELS, ids=IDS)
def test_compare(shape, compare, op, ref):
    rng = np.random.default_rng(0)
    a = rng.standard_normal(shape).astype(bfloat16)
    c = rng.standard_normal(shape).astype(bfloat16)
    # a quarter of b equals a, so eq, le, ge see ties
    b = np.where(rng.random(shape) < 0.25, a, c)
    out = run(compare, a, b, op)
    expected = ref(a.astype(np.float32), b.astype(np.float32)).astype(np.uint8)
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out, expected)
