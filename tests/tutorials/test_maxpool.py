import numpy as np
import pytest
from ml_dtypes import bfloat16

from tests.device import run
from tutorials.maxpool import maxpool2d


@pytest.mark.parametrize('c, h, w, pool', [(128, 16, 32, 2), (64, 12, 24, 3)], ids=str)
def test_maxpool2d(c, h, w, pool):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((c, h, w)).astype(bfloat16)
    out = run(maxpool2d, x, pool)
    ref = x.astype(np.float32).reshape(c, h // pool, pool, w // pool, pool).max(axis=(2, 4))
    assert out.dtype == bfloat16
    # 2^-7 relative plus 2^-7 absolute, per element
    np.testing.assert_allclose(out.astype(np.float32), ref, rtol=2**-7, atol=2**-7)
