# Llama 3.2 1B in plain PyTorch, the reference for the composite and layer tests.
import torch
import torch.nn.functional as F

LAYERS, HIDDEN, HEADS, KV_HEADS, HEAD_DIM, INTER = 16, 2048, 32, 8, 64, 8192
EPS = 1e-5
# rotary base and Llama 3 frequency scaling
THETA, FACTOR, LOW, HIGH, ORIG = 500000.0, 32.0, 1.0, 4.0, 8192


def rope_tables(n):
    """cos, sin [n, HEAD_DIM] in FP32 for positions 0..n-1."""
    inv = 1.0 / THETA ** (torch.arange(0, HEAD_DIM, 2).float() / HEAD_DIM)
    # long wavelengths slowed by FACTOR, the middle band blended
    s = ((ORIG * inv / (2 * torch.pi) - LOW) / (HIGH - LOW)).clamp(0, 1)
    inv = inv * (s + (1 - s) / FACTOR)
    f = torch.outer(torch.arange(n).float(), inv)
    f = torch.cat([f, f], -1)
    return f.cos(), f.sin()


def rms_norm(x, w):
    """LlamaRMSNorm: FP32 statistics, scaled in the input dtype."""
    x32 = x.float()
    return w * (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + EPS)).to(x.dtype)


def rotate(x, cos, sin):
    """x * cos + rotate_half(x) * sin over the last axis."""
    x1, x2 = x.chunk(2, -1)
    return x * cos + torch.cat([-x2, x1], -1) * sin


def attention(q, k, v, mask):
    """q [B, Hq, T, D], k/v [B, Hkv, S, D], bool mask [B, 1, T, S]; softmax in FP32."""
    g = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1)
    s = (q @ k.transpose(-1, -2)) * HEAD_DIM**-0.5
    s = s.masked_fill(~mask, torch.finfo(s.dtype).min)
    return s.softmax(-1, dtype=torch.float32).to(q.dtype) @ v


def causal(T):
    """Prefill mask [1, 1, T, T]: query t sees keys 0..t."""
    return torch.ones(T, T, dtype=torch.bool).tril()[None, None]


def mlp(x, w):
    """SwiGLU: down(silu(gate(x)) * up(x)), weights [out, in]."""
    return F.linear(F.silu(F.linear(x, w['gate'])) * F.linear(x, w['up']), w['down'])


def layer(x, w, cos, sin, attn, ffn=mlp):
    """Decoder layer on x [B, T, H]; attn(q, k, v) gets heads [B, n, T, D] after RoPE."""
    B, T, _ = x.shape
    h = rms_norm(x, w['attn_norm'])
    q, k, v = (F.linear(h, w[n]).view(B, T, -1, HEAD_DIM).transpose(1, 2) for n in 'qkv')
    q, k = rotate(q, cos, sin), rotate(k, cos, sin)
    x = x + F.linear(attn(q, k, v).transpose(1, 2).reshape(B, T, -1), w['o'])
    return x + ffn(rms_norm(x, w['mlp_norm']), w)


def model(W, tokens, pos, attn, ffn=mlp):
    """Logits [B, T, V] of tokens [B, T] at positions pos; attn(i, q, k, v) for layer i."""
    cos, sin = (t.to(W['embed'].dtype)[pos][:, None] for t in rope_tables(int(pos.max()) + 1))
    x = W['embed'][tokens]
    for i, w in enumerate(W['layers']):
        x = layer(x, w, cos, sin, lambda q, k, v: attn(i, q, k, v), ffn)
    return F.linear(rms_norm(x, W['norm']), W['embed'])
