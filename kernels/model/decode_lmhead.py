# Decode LM head fused with a greedy argmax, per TP rank.
import nki
import nki.isa as nisa
import nki.language as nl
import torch

C = 2048  # vocab columns per weight load


@nki.jit
def decode_lmhead(xt, w):
    """xt [H, B], w [H, V] -> [128, B, 2]: per partition p, the max logit and its vocab index.

    Partition p covers vocab entries t*128 + p, t < V/128 (see greedy_tokens).
    """
    H, B = xt.shape
    V = w.shape[1]
    assert H % 128 == 0 and V % 128 == 0, (H, V)
    KH, NT = H // 128, V // 128
    out = nl.ndarray((128, B, 2), dtype=nl.float32, buffer=nl.shared_hbm)

    xs = nl.ndarray((128, KH, B), dtype=xt.dtype, buffer=nl.sbuf)
    for k in nl.static_range(KH):
        nisa.dma_copy(dst=xs[:, k, :], src=xt[k * 128 : (k + 1) * 128, :])

    # logits (p, t, b) = vocab t*128 + p, one block of C columns per load
    lg = nl.ndarray((128, NT, B), dtype=nl.float32, buffer=nl.sbuf)
    for c in nl.static_range((V + C - 1) // C):
        n0 = c * C
        nb = (min(V, n0 + C) - n0) // 128
        ws = nl.ndarray((128, KH, C), dtype=w.dtype, buffer=nl.sbuf)
        for k in nl.static_range(KH):
            nisa.dma_copy(
                dst=ws[:, k, 0 : nb * 128],
                src=w[k * 128 : (k + 1) * 128, n0 : n0 + nb * 128],
                dge_mode=nisa.dge_mode.none,
            )
        ps = nl.ndarray((128, C // 128, B), dtype=nl.float32, buffer=nl.psum)
        for k in nl.static_range(KH):
            for j in nl.static_range(nb):
                nisa.nc_matmul(
                    dst=ps[:, j, :],
                    stationary=ws[:, k, j * 128 : (j + 1) * 128],
                    moving=xs[:, k, :],
                )
        nisa.tensor_copy(dst=lg[:, n0 // 128 : n0 // 128 + nb, :], src=ps[:, 0:nb, :])

    # partition index p as FP32
    pid = nl.ndarray((128, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=pid, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    pidf = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pidf, src=pid)

    # per-partition max and its vocab index t*128 + p
    res = nl.ndarray((128, B, 2), dtype=nl.float32, buffer=nl.sbuf)
    for b in nl.static_range(B):
        v8 = nl.ndarray((128, 8), dtype=nl.float32, buffer=nl.sbuf)
        nisa.max8(dst=v8, src=lg[:, :, b])
        i8 = nl.ndarray((128, 8), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.nc_find_index8(dst=i8, data=lg[:, :, b], vals=v8)
        tf = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=tf, src=i8[:, 0:1])
        nisa.tensor_copy(dst=res[:, b, 0:1], src=v8[:, 0:1])
        nisa.tensor_scalar(
            dst=res[:, b, 1:2], data=tf, op0=nl.multiply, operand0=128.0, op1=nl.add, operand1=pidf
        )
    nisa.dma_copy(dst=out, src=res)
    return out


def greedy_tokens(parts, vocab_per_rank):
    """parts [B, R*256], each rank's kernel output as (p, value, index) rows -> token ids [B]."""
    B = parts.shape[0]
    g = parts.reshape(B, -1, 2)
    # rank r's indices start at r * vocab_per_rank
    rank = torch.arange(g.shape[1], device=parts.device) // 128
    idx = g[:, :, 1] + (rank * vocab_per_rank).to(parts.dtype)
    best = torch.argmax(g[:, :, 0], dim=1, keepdim=True)
    return torch.gather(idx, 1, best).squeeze(1).to(torch.int32)


def decode_lmhead_torch(h, w):
    """h [B, H], w [H, V] -> this rank's [B, 256] of (value, index) per partition."""
    out = decode_lmhead(h.t().contiguous(), w)
    return out.permute(1, 0, 2).reshape(h.shape[0], 256)
