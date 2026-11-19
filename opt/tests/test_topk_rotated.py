# NxD's rotated top-k kernel against torch.topk, and its tie order (trn1).
import os

import numpy as np
import pytest
import torch

os.environ.setdefault('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn1')

V_RANK = 128256 // 2


@pytest.mark.parametrize('B, scale', [(1, 4.0), (4, 4.0), (4, 0.05)])
def test_topk_rotated(B, scale):
    import torch_xla
    from neuronx_distributed.operators.topk import get_topk_implementation

    rng = np.random.default_rng(B)
    x = (rng.standard_normal((B, V_RANK)) * scale + 10).astype(np.float32)
    x_dev = torch.from_numpy(x).to(torch_xla.device())
    topk_unsorted, topk_sorted, _ = get_topk_implementation(
        use_topk_rotated_kernel=True, lnc=1, dim=-1, tensor=x_dev
    )
    vals, idx = topk_sorted(x_dev, 256, -1)
    vals, idx = vals.cpu().float().numpy(), idx.cpu().numpy().astype(np.int64)
    ref_v, ref_i = torch.topk(torch.from_numpy(x), 256, dim=-1)
    ref_v, ref_i = ref_v.numpy(), ref_i.numpy()
    picked = np.take_along_axis(x, idx, axis=1)
    print(
        f'B={B} scale={scale}: max |value - x[index]| {np.abs(vals - picked).max():.3e}, '
        f'top-1 index equal {np.mean(idx[:, 0] == ref_i[:, 0]):.2f}, '
        f'top-256 sets equal {np.mean([set(a) == set(b) for a, b in zip(idx, ref_i)]):.2f}, '
        f'max top-1 shortfall {np.max(ref_v[:, 0] - picked[:, 0]):.3e}'
    )
    assert np.array_equal(picked[:, 0], ref_v[:, 0]), 'top-1 value differs from the true maximum'


def test_tie_order():
    import torch_xla
    from neuronx_distributed.operators.topk import get_topk_implementation
    from torch_neuronx.xla_impl.ops import TopK

    rng = np.random.default_rng(7)
    x = rng.standard_normal((4, V_RANK)).astype(np.float32)
    pairs = [(100, 200), (5000, 60000), (31, 32), (64000, 64100)]
    for r, (i, j) in enumerate(pairs):
        x[r, i] = x[r, j] = 50.0
    x_dev = torch.from_numpy(x).to(torch_xla.device())
    _, rotated, _ = get_topk_implementation(
        use_topk_rotated_kernel=True, lnc=1, dim=-1, tensor=x_dev
    )
    _, rot_i = rotated(x_dev, 256, -1)
    _, gen_i = TopK.apply(x_dev, 256, -1)
    rot_i, gen_i = rot_i.cpu().numpy(), gen_i.cpu().numpy()
    for r, (i, j) in enumerate(pairs):
        print(f'tie at {i},{j}: rotated first {rot_i[r, 0]}, generic first {gen_i[r, 0]}')
