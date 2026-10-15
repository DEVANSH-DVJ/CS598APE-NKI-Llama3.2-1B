import numpy as np
import pytest
from ml_dtypes import bfloat16

from tests.device import run
from tutorials.matmul import matmul_tiled


@pytest.mark.parametrize('k, m, n', [(128, 128, 512), (384, 256, 1024)], ids=str)
def test_matmul_tiled(k, m, n):
    rng = np.random.default_rng(0)
    lhs_t = rng.standard_normal((k, m)).astype(bfloat16)
    rhs = rng.standard_normal((k, n)).astype(bfloat16)
    out = run(matmul_tiled, lhs_t, rhs)
    ref = lhs_t.astype(np.float32).T @ rhs.astype(np.float32)
    assert out.dtype == bfloat16
    # 2^-7 relative plus 2^-7 absolute, per element
    np.testing.assert_allclose(out.astype(np.float32), ref, rtol=2**-7, atol=2**-7)
