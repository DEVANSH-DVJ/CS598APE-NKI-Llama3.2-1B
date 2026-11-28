# Layout kernels against NumPy.
import ml_dtypes
import numpy as np
import pytest

from kernels.ops import layout
from tests import device
from tests.device import SHAPES, f32, normal

# each case maps (rng, [M, N]) to inputs, args, and the reference


def transpose(rng, shape):
    # a [M, N] to [N, M]
    a = normal(rng, shape)
    return (a,), (), f32(a).T


def static_slice(rng, shape):
    # an [M + 5, N + 12] input sliced to [M, N]
    M, N = shape
    a = normal(rng, (M + 5, N + 12))
    return (a,), (3, M + 3, 5, N + 5), f32(a)[3 : M + 3, 5 : N + 5]


def concatenate_rows(rng, shape):
    # b has half the rows of a plus one
    M, N = shape
    a, b = normal(rng, shape), normal(rng, (M // 2 + 1, N))
    return (a, b), (), np.concatenate([f32(a), f32(b)], axis=0)


def concatenate_cols(rng, shape):
    # b has half the columns of a plus one
    M, N = shape
    a, b = normal(rng, shape), normal(rng, (M, N // 2 + 1))
    return (a, b), (), np.concatenate([f32(a), f32(b)], axis=1)


def broadcast_row(rng, shape):
    # a [1, N] to [M, N]
    a = normal(rng, (1, shape[1]))
    return (a,), (shape[0],), np.broadcast_to(f32(a), shape)


def broadcast_col(rng, shape):
    # a [M, 1] to [M, N]
    a = normal(rng, (shape[0], 1))
    return (a,), (shape[1],), np.broadcast_to(f32(a), shape)


def iota_rows(rng, shape):
    # row indices in the shape of like
    ref = np.broadcast_to(np.arange(shape[0], dtype=np.int32)[:, None], shape)
    return (np.zeros(shape, dtype=np.int32),), (0,), ref


def iota_cols(rng, shape):
    # column indices in the shape of like
    ref = np.broadcast_to(np.arange(shape[1], dtype=np.int32)[None, :], shape)
    return (np.zeros(shape, dtype=np.int32),), (1,), ref


# id, kernel, case, out dtype
CASES = [
    ('transpose', layout.transpose, transpose, ml_dtypes.bfloat16),
    ('static-slice', layout.static_slice, static_slice, ml_dtypes.bfloat16),
    ('concatenate-rows', layout.concatenate_rows, concatenate_rows, ml_dtypes.bfloat16),
    ('concatenate-cols', layout.concatenate_cols, concatenate_cols, ml_dtypes.bfloat16),
    ('broadcast-row', layout.broadcast_row, broadcast_row, ml_dtypes.bfloat16),
    ('broadcast-col', layout.broadcast_col, broadcast_col, ml_dtypes.bfloat16),
    ('iota-rows', layout.iota, iota_rows, np.int32),
    ('iota-cols', layout.iota, iota_cols, np.int32),
]


@pytest.mark.parametrize('shape', SHAPES, ids=lambda shape: 'x'.join(map(str, shape)))
@pytest.mark.parametrize('kernel, case, dtype', [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_layout_is_exact(kernel, case, dtype, shape):
    xs, args, expected = case(np.random.default_rng(0), shape)
    out = device.run(kernel, *xs, *args)
    assert out.dtype == dtype
    np.testing.assert_array_equal(out.astype(np.float32), expected)
