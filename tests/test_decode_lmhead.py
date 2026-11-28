# Decode LM head kernel against an FP32 NumPy argmax.
import numpy as np
import pytest
import torch

from kernels.model.decode_lmhead import decode_lmhead, greedy_tokens
from tests import device
from tests.device import f32, normal

H, V = 2048, 4736  # hidden, vocab per rank with a short last block
TOL = 2**-8  # FP32 logit, per element


@pytest.mark.parametrize('B', [1, 4])
def test_decode_lmhead_matches_reference(B):
    rng = np.random.default_rng(0)
    x, w = normal(rng, (B, H)), normal(rng, (H, V), H**-0.5)
    ref = f32(x) @ f32(w)

    out = device.run(decode_lmhead, np.ascontiguousarray(x.T), w)
    val, idx = out[:, :, 0].T, out[:, :, 1].T.astype(np.int64)

    # partition p holds the max over vocab t*128 + p
    part_max = ref.reshape(B, V // 128, 128).max(axis=1)
    np.testing.assert_allclose(val, part_max, rtol=TOL, atol=TOL)
    np.testing.assert_array_equal(idx % 128, np.broadcast_to(np.arange(128), (B, 128)))
    np.testing.assert_allclose(np.take_along_axis(ref, idx, 1), part_max, rtol=TOL, atol=TOL)

    # rank 1 holds the same rows plus one: its argmax wins, offset by V
    parts = torch.from_numpy(np.ascontiguousarray(out.transpose(1, 0, 2)).reshape(B, 256))
    higher = parts.clone().reshape(B, 128, 2)
    higher[:, :, 0] += 1
    tokens = greedy_tokens(torch.cat([parts, higher.reshape(B, 256)], dim=1), V).numpy()
    assert (tokens >= V).all()
    np.testing.assert_allclose(ref[np.arange(B), tokens - V], ref.max(axis=1), rtol=TOL, atol=TOL)
