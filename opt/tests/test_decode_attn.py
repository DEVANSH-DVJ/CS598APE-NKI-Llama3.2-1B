# Decode attention kernel against NumPy (trn1).
import os

import ml_dtypes
import numpy as np
import pytest
import torch

os.environ.setdefault('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn1')

KVH, GROUP, D = 4, 4, 64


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


def bf16(a):
    return a.astype(ml_dtypes.bfloat16).astype(np.float32)


@pytest.mark.parametrize(
    'B, S, fill',
    [(1, 1024, 0.9), (4, 1024, 0.5), (1, 8192, 0.99), (4, 8192, 0.7), (1, 32768, 0.99)],
)
def test_decode_attention(B, S, fill):
    import torch_xla

    from opt.kernels.decode_attn_torch import decode_attention

    rng = np.random.default_rng(B * S)
    q = bf16(rng.standard_normal((B, KVH * GROUP, D)) * 2)
    k = bf16(rng.standard_normal((B, KVH, D)))
    v = bf16(rng.standard_normal((B, KVH, D)))
    kt_cache = bf16(rng.standard_normal((B, KVH, D, S)))
    v_cache = bf16(rng.standard_normal((B, KVH, S, D)))
    lens = np.array([max(1, int(S * fill) - 37 * b) for b in range(B)])
    for b in range(B):
        kt_cache[b, :, :, lens[b] :] = 50.0
        v_cache[b, :, lens[b] :] = 1e3

    dev = torch_xla.device()

    def t(a):
        return torch.from_numpy(a).to(torch.bfloat16).to(dev)

    out = decode_attention(
        t(q)[:, :, None],
        t(k)[:, :, None],
        t(v)[:, :, None],
        t(kt_cache),
        t(v_cache),
        torch.from_numpy(lens).to(dev),
    )
    out = out.cpu().float().numpy()[:, :, 0]
    ref = reference(q, k, v, kt_cache, v_cache, lens)
    np.testing.assert_allclose(out, ref, rtol=2**-6, atol=2**-6)
