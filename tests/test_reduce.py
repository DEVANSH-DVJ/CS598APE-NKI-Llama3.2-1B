# Row reduction kernels against NumPy.
import ml_dtypes
import numpy as np
import pytest

from kernels.ops import reduce
from tests import device
from tests.device import SHAPES, f32

TOL = 2**-7  # BF16 output, per element


def peaked(rng, shape, shift):
    # even rows peak in the last column, the edge tile
    a = rng.standard_normal(shape) + shift
    a[::2, -1] = a[::2].max(axis=1) + 0.125
    return a.astype(ml_dtypes.bfloat16)


def reduce_sum(rng, shape):
    # row sums of peaked rows
    a = peaked(rng, shape, 0)
    return (a,), (), f32(a).sum(axis=1, keepdims=True)


def reduce_max(rng, shape):
    # all-negative rows expose padding read as zero
    a = peaked(rng, shape, -4)
    return (a,), (), f32(a).max(axis=1, keepdims=True)


# id, kernel, case, out dtype
CASES = [
    ('reduce-sum', reduce.reduce_sum, reduce_sum, ml_dtypes.bfloat16),
    ('reduce-max', reduce.reduce_max, reduce_max, ml_dtypes.bfloat16),
]


@pytest.mark.parametrize('shape', SHAPES, ids=lambda shape: 'x'.join(map(str, shape)))
@pytest.mark.parametrize('kernel, case, dtype', [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_reduce_matches_reference(kernel, case, dtype, shape):
    xs, args, expected = case(np.random.default_rng(0), shape)
    out = device.run(kernel, *xs, *args)
    assert out.dtype == dtype
    np.testing.assert_allclose(out.astype(np.float32), expected, rtol=TOL, atol=TOL)
