# Decode QKV kernel against the PyTorch RMSNorm, projection, and RoPE.
import numpy as np
import pytest
import torch

from kernels.model.decode_qkv import decode_qkv, rope_tables
from tests import device, llama

H, NQ, NK = 2048, 1024, 256  # hidden, Q and K/V columns per TP rank
TOL = 2**-6  # BF16 outputs of unit scale


@pytest.mark.parametrize('B', [1, 4])
def test_decode_qkv_matches_reference(B):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(B, 1, H, generator=g).to(torch.bfloat16)
    gamma = (1 + 0.1 * torch.randn(H, generator=g)).to(torch.bfloat16)
    ws = [(torch.randn(H, n, generator=g) / H**0.5).to(torch.bfloat16) for n in (NQ, NK, NK)]
    pos = torch.tensor([0, 7, 1000, 30000])[:B]
    cos, sin = (t[pos][:, None] for t in llama.rope_tables(30001))

    h = llama.rms_norm(x, gamma).float()
    q, k, v = (h @ w.float() for w in ws)
    heads = [t.reshape(B, 1, -1, llama.HEAD_DIM) for t in (q, k)]
    q, k = (llama.rotate(t, cos[:, :, None], sin[:, :, None]).reshape(B, -1) for t in heads)
    ref = [t.reshape(B, -1).numpy() for t in (q, k, v)]

    ct, st = rope_tables(cos, sin, NQ // 128)
    args = [x.reshape(B, 128, H // 128), (x.float() * gamma.float()).reshape(B, 128, H // 128)]
    args += [w.reshape(128, H // 128, w.shape[1]) for w in ws] + [ct, st]
    out = device.run(decode_qkv, *(device.to_numpy(a.contiguous()) for a in args))
    for o, r in zip(out, ref):
        np.testing.assert_allclose(o.astype(np.float32), r, rtol=TOL, atol=TOL)
