import numpy as np
import pytest
from ml_dtypes import bfloat16

from tests.device import run
from tutorials.transpose2d import transpose2d


@pytest.mark.parametrize('c, f1, f2', [(128, 8, 64), (37, 16, 12)], ids=str)
def test_transpose2d(c, f1, f2):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((c, f1 * f2)).astype(bfloat16)
    out = run(transpose2d, x, f1, f2)
    ref = x.astype(np.float32).reshape(c, f1, f2).transpose(0, 2, 1).reshape(c, f1 * f2)
    assert out.dtype == bfloat16
    # 2^-7 relative plus 2^-7 absolute, per element
    np.testing.assert_allclose(out.astype(np.float32), ref, rtol=2**-7, atol=2**-7)
