# Decode attention: kernel inputs from NxDI tensors, then the new token and normalization.
import torch

from opt.kernels.decode_attn import chunking, decode_attn_prior

KVH, GROUP, D = 4, 4, 64


def kernel_inputs(q, kt_cache, v_cache, lens):
    B, S = q.shape[0], kt_cache.shape[3]
    qg = q.reshape(B, 2, 2, GROUP, D)
    qbd = torch.zeros(B, 2, 2 * D, 2 * GROUP, dtype=q.dtype, device=q.device)
    for gi in range(2):
        qbd[:, :, gi * D : (gi + 1) * D, gi * GROUP : (gi + 1) * GROUP] = qg[:, :, gi].transpose(
            -1, -2
        )
    tc, nc, nbc = chunking(S)
    vb = v_cache.reshape(B, KVH, nc, nbc, 128, D)
    lens128 = lens.to(torch.float32).reshape(B, 1, 1).expand(B, 128, 1).contiguous()
    return qbd, kt_cache, vb, lens128


def unpack(o, lsum, m):
    B = o.shape[0]
    o = o.reshape(B, 2, 2, D, 2, GROUP)
    o = torch.stack([o[:, :, gi, :, gi, :] for gi in range(2)], dim=2)
    o = o.permute(0, 1, 2, 4, 3).reshape(B, 2 * 2 * GROUP, D)
    lsum = lsum.reshape(B, 2 * 2 * GROUP)
    m = m.reshape(B, 2, 1).expand(B, 2, 2 * GROUP).reshape(B, 2 * 2 * GROUP)
    return o, lsum, m


def decode_attention(Q, K, V, kt_cache, v_cache, lens):
    """Q [B, 16, 1, 64], new K/V [B, 4, 1, 64], caches [B, 4, 64, S] / [B, 4, S, 64]."""
    B = Q.shape[0]
    q = Q[:, :, 0, :] / D**0.5
    o, lsum, m = unpack(*decode_attn_prior(*kernel_inputs(q, kt_cache, v_cache, lens)))
    k_new = K[:, :, 0, :].repeat_interleave(GROUP, dim=1).to(torch.float32)
    v_new = V[:, :, 0, :].repeat_interleave(GROUP, dim=1).to(torch.float32)
    s_new = (q.to(torch.float32) * k_new).sum(-1)
    top = torch.maximum(m, s_new)
    a, c = torch.exp(m - top), torch.exp(s_new - top)
    out = (o * a[..., None] + v_new * c[..., None]) / (lsum * a + c)[..., None]
    return out.to(Q.dtype).reshape(B, 2 * 2 * GROUP, 1, D)
