# NxDI's rotated top-k kernel against a NumPy sort, up to tie-breaking.
import numpy as np
import pytest

from tests import device

pytestmark = device.needs_device

V_RANK = 128256 // 2  # vocabulary per TP rank
K = 256  # candidates per sampling step


def rotated_topk(x):
    # NxDI's sorted top-k, rotated kernel
    from neuronx_distributed.operators.topk import get_topk_implementation

    _, sorted_topk, _ = get_topk_implementation(use_topk_rotated_kernel=True, lnc=1, dim=-1)
    return device.run(sorted_topk, x, K, -1)


def assert_topk_up_to_ties(x):
    # top-k values exact, indices distinct and pointing at them
    vals, idx = rotated_topk(x)
    assert np.all((idx >= 0) & (idx < x.shape[1])), 'index out of range'
    assert np.all(np.diff(np.sort(idx, axis=1), axis=1) > 0), 'repeated index'
    np.testing.assert_array_equal(vals, np.sort(x, axis=1)[:, : -K - 1 : -1])
    np.testing.assert_array_equal(np.take_along_axis(x, idx, axis=1), vals)


@pytest.mark.parametrize('B, scale', [(1, 4.0), (4, 4.0), (4, 0.05)])
def test_rotated_topk_up_to_ties_on_random_logits(B, scale):
    rng = np.random.default_rng(0)
    x = (rng.standard_normal((B, V_RANK)) * scale + 10).astype(np.float32)
    assert_topk_up_to_ties(x)


@pytest.mark.parametrize(
    'tied, above',
    [
        ([(100, 200), (5000, 60000), (31, 32), (64000, 64100)], []),
        ([(0, V_RANK - 1)], []),
        ([range(1000, 1300)], []),
        ([np.random.default_rng(0).choice(V_RANK, 300, replace=False)], []),
        ([range(1000, 1300)], range(2000, 2100)),
    ],
    ids=['pairs', 'first-last', 'block-across-k', 'random-across-k', 'block-below-untied'],
)
def test_rotated_topk_up_to_ties_on_tied_logits(tied, above):
    x = np.random.default_rng(0).standard_normal((len(tied), V_RANK)).astype(np.float32)
    # equal values at the tied indices, distinct larger ones above
    for r, cols in enumerate(tied):
        x[r, list(cols)] = 50.0
    x[:, list(above)] = 60.0 + np.arange(len(above))
    assert_topk_up_to_ties(x)
