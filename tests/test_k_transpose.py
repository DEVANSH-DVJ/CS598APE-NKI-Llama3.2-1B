# K transpose kernel against NumPy, bit for bit.
import ml_dtypes
import numpy as np
import pytest

from kernels.model.k_transpose import k_transpose
from tests import device


@pytest.mark.parametrize('N, S', [(4, 1024), (16, 1024), (4, 8192), (16, 8192), (4, 32768)])
def test_k_transpose_is_exact(N, S):
    k = np.random.default_rng(0).standard_normal((N, S, 64)).astype(ml_dtypes.bfloat16)
    out = device.run(k_transpose, k)
    np.testing.assert_array_equal(out.astype(np.float32), k.astype(np.float32).transpose(0, 2, 1))
