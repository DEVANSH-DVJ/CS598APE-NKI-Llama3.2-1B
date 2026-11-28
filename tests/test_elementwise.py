# Elementwise kernels against NumPy.
import ml_dtypes
import nki.language as nl
import numpy as np
import pytest

from kernels.ops import elementwise
from tests import device
from tests.device import SHAPES, f32, normal, rounded

TOL = 2**-7  # BF16 output, per element


def single(rng, shape):
    # one BF16 input
    return (normal(rng, shape),)


def single_fp32(rng, shape):
    # one FP32 input
    return (rng.standard_normal(shape).astype(np.float32),)


def pair(rng, shape):
    # two BF16 inputs
    return normal(rng, shape), normal(rng, shape)


def divisors(rng, shape):
    # divisors at least 0.5 in magnitude
    b = rng.standard_normal(shape)
    return normal(rng, shape), (np.sign(b) * (np.abs(b) + 0.5)).astype(ml_dtypes.bfloat16)


def positive(rng, shape):
    # positive inputs, at least 0.125
    return ((np.abs(rng.standard_normal(shape)) + 0.125).astype(ml_dtypes.bfloat16),)


def ties(rng, shape):
    # a quarter of b equals a: ties for eq, le, ge
    a, c = pair(rng, shape)
    return a, np.where(rng.random(shape) < 0.25, a, c)


def masked(rng, shape):
    # a uint8 mask and two BF16 inputs
    return ((rng.random(shape) < 0.5).astype(np.uint8), *pair(rng, shape))


def case_of(inputs, ref, *args):
    # a case from an input builder and a reference on FP32
    def case(rng, shape):
        xs = inputs(rng, shape)
        return xs, args, ref(*map(f32, xs))

    return case


# id, kernel, case, out dtype, exact
CASES = [
    ('add', elementwise.add, case_of(pair, np.add), ml_dtypes.bfloat16, False),
    ('subtract', elementwise.subtract, case_of(pair, np.subtract), ml_dtypes.bfloat16, False),
    ('multiply', elementwise.multiply, case_of(pair, np.multiply), ml_dtypes.bfloat16, False),
    ('divide', elementwise.divide, case_of(divisors, np.divide), ml_dtypes.bfloat16, False),
    ('negate', elementwise.negate, case_of(single, np.negative), ml_dtypes.bfloat16, True),
    ('exp', elementwise.exp, case_of(single, np.exp), ml_dtypes.bfloat16, False),
    (
        'sigmoid',
        elementwise.sigmoid,
        case_of(single, lambda a: 1 / (1 + np.exp(-a))),
        ml_dtypes.bfloat16,
        False,
    ),
    (
        'rsqrt',
        elementwise.rsqrt,
        case_of(positive, lambda a: 1 / np.sqrt(a)),
        ml_dtypes.bfloat16,
        False,
    ),
    ('compare-eq', elementwise.compare, case_of(ties, np.equal, 'eq'), np.uint8, True),
    ('compare-ne', elementwise.compare, case_of(ties, np.not_equal, 'ne'), np.uint8, True),
    ('compare-lt', elementwise.compare, case_of(ties, np.less, 'lt'), np.uint8, True),
    ('compare-le', elementwise.compare, case_of(ties, np.less_equal, 'le'), np.uint8, True),
    ('compare-gt', elementwise.compare, case_of(ties, np.greater, 'gt'), np.uint8, True),
    ('compare-ge', elementwise.compare, case_of(ties, np.greater_equal, 'ge'), np.uint8, True),
    ('select', elementwise.select, case_of(masked, np.where), ml_dtypes.bfloat16, True),
    ('convert-to-fp32', elementwise.convert, case_of(single, f32, nl.float32), np.float32, True),
    (
        'convert-to-bf16',
        elementwise.convert,
        case_of(single_fp32, rounded, nl.bfloat16),
        ml_dtypes.bfloat16,
        True,
    ),
]


@pytest.mark.parametrize('shape', SHAPES, ids=lambda shape: 'x'.join(map(str, shape)))
@pytest.mark.parametrize(
    'kernel, case, dtype, exact', [c[1:] for c in CASES], ids=[c[0] for c in CASES]
)
def test_elementwise_matches_reference(kernel, case, dtype, exact, shape):
    xs, args, expected = case(np.random.default_rng(0), shape)
    out = device.run(kernel, *xs, *args)
    assert out.dtype == dtype
    if exact:
        np.testing.assert_array_equal(out.astype(np.float32), expected)
    else:
        np.testing.assert_allclose(out.astype(np.float32), expected, rtol=TOL, atol=TOL)
