import numpy as np
import pytest
from ml_dtypes import bfloat16

from kernels.exp.exp_127x511 import exp_127x511
from kernels.exp.exp_128x512 import exp_128x512
from kernels.exp.exp_129x513 import exp_129x513
from kernels.exp.exp_256x1024 import exp_256x1024
from tests.device import run

# one kernel per shape: one tile, two tiles per axis, one short of a tile, one past a tile
KERNELS = [
    ((128, 512), exp_128x512),
    ((256, 1024), exp_256x1024),
    ((127, 511), exp_127x511),
    ((129, 513), exp_129x513),
]
IDS = ['128x512', '256x1024', '127x511', '129x513']


@pytest.mark.parametrize('shape, exp', KERNELS, ids=IDS)
def test_exp(shape, exp):
    rng = np.random.default_rng(0)
    a = rng.standard_normal(shape).astype(bfloat16)
    out = run(exp, a)
    ref = np.exp(a.astype(np.float32))
    assert out.dtype == bfloat16
    # 2^-7 relative plus 2^-7 absolute, per element
    np.testing.assert_allclose(out.astype(np.float32), ref, rtol=2**-7, atol=2**-7)
