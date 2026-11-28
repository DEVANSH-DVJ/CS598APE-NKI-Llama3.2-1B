# Indexed read and write kernels against NumPy.
import ml_dtypes
import numpy as np
import pytest

from kernels.ops import index
from tests import device
from tests.device import SHAPES, f32, normal

VOCAB = 1000  # gather table rows
OFFSET = 37  # update row offset
SPARE = 200  # cache rows past the update


# each case maps (rng, [T, N]) to inputs, args, and the reference


def gather(rng, shape):
    # T table rows of width N by id
    T, N = shape
    table = normal(rng, (VOCAB, N))
    ids = rng.integers(0, VOCAB, size=T).astype(np.int32)
    return (table, ids), (), f32(table)[ids]


def dynamic_update_slice(rng, shape):
    # spare cache rows expose a stray write
    T, N = shape
    cache, update = normal(rng, (T + SPARE, N)), normal(rng, shape)
    ref = f32(cache)
    ref[OFFSET : OFFSET + T] = f32(update)
    return (cache, update, np.array([OFFSET], dtype=np.int32)), (), ref


# id, kernel, case, out dtype
CASES = [
    ('gather', index.gather, gather, ml_dtypes.bfloat16),
    ('dynamic-update-slice', index.dynamic_update_slice, dynamic_update_slice, ml_dtypes.bfloat16),
]


@pytest.mark.parametrize('shape', SHAPES, ids=lambda shape: 'x'.join(map(str, shape)))
@pytest.mark.parametrize('kernel, case, dtype', [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_index_is_exact(kernel, case, dtype, shape):
    xs, args, expected = case(np.random.default_rng(0), shape)
    out = device.run(kernel, *xs, *args)
    assert out.dtype == dtype
    np.testing.assert_array_equal(out.astype(np.float32), expected)
