import numpy as np
import pytest
from ml_dtypes import bfloat16

from kernels.concatenate.concatenate_cols_127x511 import concatenate_cols_127x511
from kernels.concatenate.concatenate_cols_128x512 import concatenate_cols_128x512
from kernels.concatenate.concatenate_cols_129x513 import concatenate_cols_129x513
from kernels.concatenate.concatenate_cols_256x1024 import concatenate_cols_256x1024
from kernels.concatenate.concatenate_rows_127x511 import concatenate_rows_127x511
from kernels.concatenate.concatenate_rows_128x512 import concatenate_rows_128x512
from kernels.concatenate.concatenate_rows_129x513 import concatenate_rows_129x513
from kernels.concatenate.concatenate_rows_256x1024 import concatenate_rows_256x1024
from tests.device import run

# one kernel per shape of a: one tile, two tiles per axis, one short of a tile, one past a tile
ROWS_KERNELS = [
    ((128, 512), concatenate_rows_128x512),
    ((256, 1024), concatenate_rows_256x1024),
    ((127, 511), concatenate_rows_127x511),
    ((129, 513), concatenate_rows_129x513),
]
COLS_KERNELS = [
    ((128, 512), concatenate_cols_128x512),
    ((256, 1024), concatenate_cols_256x1024),
    ((127, 511), concatenate_cols_127x511),
    ((129, 513), concatenate_cols_129x513),
]
IDS = ['128x512', '256x1024', '127x511', '129x513']


@pytest.mark.parametrize('shape, concatenate_rows', ROWS_KERNELS, ids=IDS)
def test_concatenate_rows(shape, concatenate_rows):
    M, N = shape
    rng = np.random.default_rng(0)
    a = rng.standard_normal(shape).astype(bfloat16)
    # b has half the rows of a plus one
    b = rng.standard_normal((M // 2 + 1, N)).astype(bfloat16)
    out = run(concatenate_rows, a, b)
    ref = np.concatenate([a.astype(np.float32), b.astype(np.float32)], axis=0)
    assert out.dtype == bfloat16
    # 2^-7 relative plus 2^-7 absolute, per element
    np.testing.assert_allclose(out.astype(np.float32), ref, rtol=2**-7, atol=2**-7)


@pytest.mark.parametrize('shape, concatenate_cols', COLS_KERNELS, ids=IDS)
def test_concatenate_cols(shape, concatenate_cols):
    M, N = shape
    rng = np.random.default_rng(0)
    a = rng.standard_normal(shape).astype(bfloat16)
    # b has half the columns of a plus one
    b = rng.standard_normal((M, N // 2 + 1)).astype(bfloat16)
    out = run(concatenate_cols, a, b)
    ref = np.concatenate([a.astype(np.float32), b.astype(np.float32)], axis=1)
    assert out.dtype == bfloat16
    # 2^-7 relative plus 2^-7 absolute, per element
    np.testing.assert_allclose(out.astype(np.float32), ref, rtol=2**-7, atol=2**-7)
