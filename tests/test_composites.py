# RMSNorm, RoPE, SwiGLU, and attention composed from kernels/ops, against PyTorch.
import ml_dtypes
import nki.language as nl
import numpy as np
import pytest
import torch

from kernels.ops import elementwise as ew
from kernels.ops import index, layout, reduce
from kernels.ops.matmul import matmul
from tests import device, llama
from tests.device import normal

BF16 = ml_dtypes.bfloat16
H, HQ, HKV, D, NI = llama.HIDDEN, llama.HEADS, llama.KV_HEADS, llama.HEAD_DIM, llama.INTER
RMS_TOL = 2**-4  # one BF16 ulp at |y| < 16
SWIGLU_TOL = 2**-5  # one BF16 ulp at |y| < 8
ATTN_TOL = 2**-9  # FP32 softmax, one BF16 rounding of p
# inverse frequencies by transformers 4.57.6's llama3 rotary init: high, middle, low bands
HF_INV_FREQ = {0: 1.0, 15: 1.290548e-03, 16: 4.295567e-04, 31: 9.418306e-08}


def rms_norm(x, w):
    """x [T, H], w [1, H] in BF16, as llama.rms_norm."""
    T, N = x.shape
    x32 = device.run(ew.convert, x, nl.float32)
    ss = device.run(reduce.reduce_sum, device.run(ew.multiply, x32, x32))
    # 1 / sqrt(mean square + eps) per row
    ms = device.run(ew.divide, ss, np.full((T, 1), N, np.float32))
    r = device.run(ew.rsqrt, device.run(ew.add, ms, np.full((T, 1), llama.EPS, np.float32)))
    y = device.run(
        ew.convert,
        device.run(ew.multiply, x32, device.run(layout.broadcast_col, r, N)),
        nl.bfloat16,
    )
    return device.run(ew.multiply, device.run(layout.broadcast_row, w, T), y)


def rope(x, cos, sin, ids):
    """Rows x [R, D] rotated at positions ids [R], tables cos/sin [n, D]."""
    R, N = x.shape
    c, s = device.run(index.gather, cos, ids), device.run(index.gather, sin, ids)
    x1 = device.run(layout.static_slice, x, 0, R, 0, N // 2)
    x2 = device.run(layout.static_slice, x, 0, R, N // 2, N)
    rot = device.run(layout.concatenate_cols, device.run(ew.negate, x2), x1)
    return device.run(ew.add, device.run(ew.multiply, x, c), device.run(ew.multiply, rot, s))


def swiglu(x, gate, up, down):
    """down(silu(x @ gate) * (x @ up)), weights [in, out]."""
    g = device.run(matmul, x, gate)
    h = device.run(
        ew.multiply,
        device.run(ew.multiply, g, device.run(ew.sigmoid, g)),
        device.run(matmul, x, up),
    )
    return device.run(matmul, h, down)


def attention(q, k, v):
    """Causal GQA on q [T, Hq*D], k/v [T, Hkv*D] in BF16, softmax in FP32; out [T, Hq*D]."""
    T = q.shape[0]
    hq, hkv = q.shape[1] // D, k.shape[1] // D
    # key j visible to query t when j <= t
    s0 = np.zeros((T, T), BF16)
    mask = device.run(
        ew.compare, device.run(layout.iota, s0, 1), device.run(layout.iota, s0, 0), 'le'
    )
    scale = np.full((T, T), D**-0.5, BF16)
    floor = np.full((T, T), ml_dtypes.finfo(BF16).min, BF16)
    out = None
    for h in range(hq):
        g = h // (hq // hkv)
        q_h = device.run(layout.static_slice, q, 0, T, h * D, (h + 1) * D)
        kt = device.run(
            layout.transpose, device.run(layout.static_slice, k, 0, T, g * D, (g + 1) * D)
        )
        s = device.run(
            ew.select, mask, device.run(ew.multiply, device.run(matmul, q_h, kt), scale), floor
        )
        # softmax over keys in FP32
        s = device.run(ew.convert, s, nl.float32)
        mx = device.run(layout.broadcast_col, device.run(reduce.reduce_max, s), T)
        e = device.run(ew.exp, device.run(ew.subtract, s, mx))
        p = device.run(
            ew.divide, e, device.run(layout.broadcast_col, device.run(reduce.reduce_sum, e), T)
        )
        v_g = device.run(layout.static_slice, v, 0, T, g * D, (g + 1) * D)
        o = device.run(matmul, device.run(ew.convert, p, nl.bfloat16), v_g)
        out = o if out is None else device.run(layout.concatenate_cols, out, o)
    return out


def check(out, ref, tol):
    np.testing.assert_allclose(out.astype(np.float32), ref.float().numpy(), rtol=0, atol=tol)


@pytest.mark.parametrize('T', [5, 130])
def test_rms_norm_matches_reference(T):
    rng = np.random.default_rng(0)
    x, w = normal(rng, (T, H), 3), normal(rng, (1, H))
    check(rms_norm(x, w), llama.rms_norm(device.to_torch(x), device.to_torch(w)), RMS_TOL)


def test_rope_tables_match_transformers():
    cos, sin = llama.rope_tables(2)
    # the angle at position 1 is the frequency
    inv = torch.atan2(sin[1], cos[1])
    for i, f in HF_INV_FREQ.items():
        assert inv[i].item() == pytest.approx(f, rel=1e-5), i


@pytest.mark.parametrize('T', [5, 130])
def test_rope_matches_reference(T):
    rng = np.random.default_rng(0)
    x = normal(rng, (T, HQ * D))
    cos, sin = (a.to(torch.bfloat16) for a in llama.rope_tables(T + 3))
    pos = np.arange(3, T + 3)
    # rows (token, head) at the token's position
    ids = np.repeat(pos, HQ).astype(np.int32)
    out = rope(x.reshape(T * HQ, D), device.to_numpy(cos), device.to_numpy(sin), ids)
    ref = llama.rotate(device.to_torch(x).view(T, HQ, D), cos[pos][:, None], sin[pos][:, None])
    # the same BF16 roundings: exact
    check(out.reshape(T, HQ, D), ref, 0)


@pytest.mark.parametrize('T', [5, 130])
def test_swiglu_matches_reference(T):
    rng = np.random.default_rng(0)
    x = normal(rng, (T, H))
    gate, up = normal(rng, (H, NI), H**-0.5), normal(rng, (H, NI), H**-0.5)
    down = normal(rng, (NI, H), NI**-0.5)
    w = {
        'gate': device.to_torch(gate).T,
        'up': device.to_torch(up).T,
        'down': device.to_torch(down).T,
    }
    check(swiglu(x, gate, up, down), llama.mlp(device.to_torch(x), w), SWIGLU_TOL)


@pytest.mark.parametrize('T', [5, 130])
def test_attention_matches_reference(T):
    rng = np.random.default_rng(0)
    q, k, v = normal(rng, (T, HQ * D), 2), normal(rng, (T, HKV * D)), normal(rng, (T, HKV * D))
    heads = (device.to_torch(a).view(1, T, -1, D).transpose(1, 2) for a in (q, k, v))
    ref = llama.attention(*heads, llama.causal(T)).transpose(1, 2).reshape(T, HQ * D)
    check(attention(q, k, v), ref, ATTN_TOL)
