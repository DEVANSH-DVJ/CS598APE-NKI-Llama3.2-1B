import nki.language as nl
import numpy as np
import pytest
from ml_dtypes import bfloat16

from kernels.convert.convert_127x511 import convert_127x511
from kernels.convert.convert_128x512 import convert_128x512
from kernels.convert.convert_129x513 import convert_129x513
from kernels.convert.convert_256x1024 import convert_256x1024
from tests.device import run

# one kernel per shape: one tile, two tiles per axis, one short of a tile, one past a tile
KERNELS = [
    ((128, 512), convert_128x512),
    ((256, 1024), convert_256x1024),
    ((127, 511), convert_127x511),
    ((129, 513), convert_129x513),
]
IDS = ['128x512', '256x1024', '127x511', '129x513']


@pytest.mark.parametrize('shape, convert', KERNELS, ids=IDS)
def test_convert_bf16_to_fp32(shape, convert):
    rng = np.random.default_rng(0)
    a = rng.standard_normal(shape).astype(bfloat16)
    out = run(convert, a, nl.float32)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, a.astype(np.float32))


@pytest.mark.parametrize('shape, convert', KERNELS, ids=IDS)
def test_convert_fp32_to_bf16(shape, convert):
    rng = np.random.default_rng(0)
    a = rng.standard_normal(shape).astype(np.float32)
    out = run(convert, a, nl.bfloat16)
    assert out.dtype == bfloat16
    np.testing.assert_array_equal(out.astype(np.float32), a.astype(bfloat16).astype(np.float32))
