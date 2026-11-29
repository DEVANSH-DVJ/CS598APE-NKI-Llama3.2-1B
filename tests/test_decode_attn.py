# Decode attention kernel against an FP32 NumPy reference.
import functools

import numpy as np
import pytest
import torch

from kernels.model import decode_attn, decode_attn_v2, decode_attn_v3
from tests import device
from tests.device import rounded

KVH, GROUP, D = decode_attn.KVH, decode_attn.GROUP, decode_attn.D
RTOL = 2**-7  # BF16 output, per element
ATOL = 2**-9  # BF16 probabilities, near-zero outputs


def reference(q, k, v, kt_cache, v_cache, lens):
    """FP32 decode attention: q [B,16,64], k/v [B,4,64], caches [B,4,64,S] / [B,4,S,64]."""
    B = q.shape[0]
    out = np.zeros((B, KVH * GROUP, D), np.float32)
    for b in range(B):
        L = int(lens[b])
        for g in range(KVH):
            keys = np.concatenate([kt_cache[b, g, :, :L].T, k[b, g][None]], 0)
            vals = np.concatenate([v_cache[b, g, :L], v[b, g][None]], 0)
            for h in range(GROUP):
                s = keys @ q[b, g * GROUP + h] / np.sqrt(D)
                p = np.exp(s - s.max())
                out[b, g * GROUP + h] = p @ vals / p.sum()
    return out


def kernel_via_run(*args, kernel=decode_attn.decode_attn):
    outs = device.run(kernel, *(device.to_numpy(a) for a in args))
    return tuple(torch.from_numpy(o) for o in outs)


@pytest.mark.parametrize(
    'S, lens',
    [
        (1024, [1000]),
        (1024, [1, 300, 700, 1023]),
        (8192, [5000]),
        (8192, [4097, 6000, 7400, 8191]),
        (32768, [32767]),
    ],
    ids=['b1-1k', 'b4-1k', 'b1-8k', 'b4-8k', 'b1-32k'],
)
@pytest.mark.parametrize(
    'mod', [decode_attn_v2, decode_attn_v3, decode_attn], ids=['v2', 'v3', 'v4']
)
def test_decode_attn_matches_reference(mod, S, lens, monkeypatch):
    B = len(lens)
    rng = np.random.default_rng(0)
    q = rounded(rng.standard_normal((B, KVH * GROUP, D)) * 2)
    k = rounded(rng.standard_normal((B, KVH, D)))
    v = rounded(rng.standard_normal((B, KVH, D)))
    kt_cache = rounded(rng.standard_normal((B, KVH, D, S)))
    v_cache = rounded(rng.standard_normal((B, KVH, S, D)))
    # poison the unused cache slots
    for b, n in enumerate(lens):
        kt_cache[b, :, :, n:] = 50.0
        v_cache[b, :, n:] = 1e3

    monkeypatch.setattr(
        mod, 'decode_attn', functools.partial(kernel_via_run, kernel=mod.decode_attn)
    )
    Q, K, V, KT, VC = (torch.from_numpy(a).to(torch.bfloat16) for a in (q, k, v, kt_cache, v_cache))
    out = mod.decode_attn_torch(
        Q[:, :, None], K[:, :, None], V[:, :, None], KT, VC, torch.tensor(lens)
    )
    ref = reference(q, k, v, kt_cache, v_cache, lens)
    np.testing.assert_allclose(out.float().numpy()[:, :, 0], ref, rtol=RTOL, atol=ATOL)
