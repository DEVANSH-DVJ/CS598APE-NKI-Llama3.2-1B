# A decoder layer and a two-layer model composed from kernels/ops, against PyTorch.
import numpy as np
import pytest
import torch

from kernels.ops import elementwise as ew
from kernels.ops import index, layout
from kernels.ops.matmul import matmul
from tests import device, llama
from tests.device import normal
from tests.test_composites import BF16, attention, check, rms_norm, rope, swiglu

D = llama.HEAD_DIM
TOL = 2**-4  # one BF16 ulp at |x| < 16


def weights(rng, H, HQ, HKV, NI):
    """Random BF16 layer weights [in, out] by llama.layer's names, norms [1, H]."""
    shapes = {'q': (H, HQ * D), 'k': (H, HKV * D), 'v': (H, HKV * D), 'o': (HQ * D, H)}
    shapes.update(gate=(H, NI), up=(H, NI), down=(NI, H))
    w = {n: normal(rng, s, s[0] ** -0.5) for n, s in shapes.items()}
    w['attn_norm'], w['mlp_norm'] = gain(rng, H), gain(rng, H)
    return w


def gain(rng, H):
    # RMSNorm weight [1, H] near 1
    return (1 + 0.1 * rng.standard_normal((1, H))).astype(BF16)


def torch_weights(w):
    # nn.Linear layout [out, in], norms [H]
    return {
        n: device.to_torch(a)[0] if n.endswith('norm') else device.to_torch(a).T
        for n, a in w.items()
    }


def layer(x, w, cos, sin, pos):
    """llama.layer on x [T, H] in BF16 at positions pos [T], causal."""
    T = x.shape[0]
    h = rms_norm(x, w['attn_norm'])
    q, k, v = (device.run(matmul, h, w[n]) for n in 'qkv')
    # rows (token, head) rotated at the token's position
    q, k = (rope(a.reshape(-1, D), cos, sin, np.repeat(pos, a.shape[1] // D)) for a in (q, k))
    o = attention(q.reshape(T, -1), k.reshape(T, -1), v)
    x = device.run(ew.add, x, device.run(matmul, o, w['o']))
    return device.run(ew.add, x, swiglu(rms_norm(x, w['mlp_norm']), w['gate'], w['up'], w['down']))


def causal_attn(q, k, v):
    return llama.attention(q, k, v, llama.causal(q.shape[2]))


def tables(T):
    return [device.to_numpy(a.to(torch.bfloat16)) for a in llama.rope_tables(T)]


@pytest.mark.parametrize('T', [5, 130])
def test_layer_matches_reference(T):
    rng = np.random.default_rng(0)
    w = weights(rng, llama.HIDDEN, llama.HEADS, llama.KV_HEADS, llama.INTER)
    x = normal(rng, (T, llama.HIDDEN))
    out = layer(x, w, *tables(T), np.arange(T, dtype=np.int32))
    cos, sin = (a.to(torch.bfloat16)[None, None] for a in llama.rope_tables(T))
    check(
        out, llama.layer(device.to_torch(x)[None], torch_weights(w), cos, sin, causal_attn)[0], TOL
    )


def test_two_layer_model_matches_reference():
    # toy dimensions: NI and V not multiples of a tile
    H, HQ, HKV, NI, V, T = 256, 4, 2, 640, 1000, 7
    rng = np.random.default_rng(0)
    ws = [weights(rng, H, HQ, HKV, NI) for _ in range(2)]
    embed, norm = normal(rng, (V, H), H**-0.5), gain(rng, H)
    tokens = rng.integers(0, V, T).astype(np.int32)

    pos = np.arange(T, dtype=np.int32)
    x = device.run(index.gather, embed, tokens)
    for w in ws:
        x = layer(x, w, *tables(T), pos)
    logits = device.run(matmul, rms_norm(x, norm), device.run(layout.transpose, embed))

    W = {
        'embed': device.to_torch(embed),
        'norm': device.to_torch(norm)[0],
        'layers': [torch_weights(w) for w in ws],
    }
    ids = torch.from_numpy(tokens).long()[None]
    ref = llama.model(W, ids, torch.arange(T)[None], lambda i, q, k, v: causal_attn(q, k, v))
    check(logits, ref[0], TOL)
