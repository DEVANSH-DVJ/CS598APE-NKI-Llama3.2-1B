import numpy as np
import pytest
from ml_dtypes import bfloat16

from tests.device import run
from tutorials.tensor_add import tensor_add

# one tile, two tiles per axis, one short of a tile, one past a tile
SHAPES = [(128, 512), (256, 1024), (127, 511), (129, 513)]


@pytest.mark.parametrize('shape', SHAPES, ids=str)
def test_tensor_add(shape):
    rng = np.random.default_rng(0)
    a = rng.standard_normal(shape).astype(bfloat16)
    b = rng.standard_normal(shape).astype(bfloat16)
    out = run(tensor_add, a, b)
    ref = a.astype(np.float32) + b.astype(np.float32)
    assert out.dtype == bfloat16
    # 2^-7 relative plus 2^-7 absolute, per element
    np.testing.assert_allclose(out.astype(np.float32), ref, rtol=2**-7, atol=2**-7)
