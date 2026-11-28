# Decode QKV projection with the input RMSNorm and RoPE fused.
import nki
import nki.isa as nisa
import nki.language as nl
import torch

EPS = 1e-5
D = 64


@nki.jit
def decode_qkv(x, xg, wq, wk, wv, cos, sin):
    """x [B, 128, KH], xg = x * gamma in FP32, w* [128, KH, N] -> q, k, v as [B, N] BF16.

    Hidden index h is p*KH + k. cos/sin [128, NQ/128*B]: column t*B + b, row j*64 + d.
    """
    B, KH = x.shape[0], x.shape[2]
    H = 128 * KH
    NQ, NK = wq.shape[2], wk.shape[2]
    TQ, TK = NQ // 128, NK // 128
    q_out = nl.ndarray((B, NQ), dtype=x.dtype, buffer=nl.shared_hbm)
    k_out = nl.ndarray((B, NK), dtype=x.dtype, buffer=nl.shared_hbm)
    v_out = nl.ndarray((B, NK), dtype=x.dtype, buffer=nl.shared_hbm)

    # weights first: no dependency on the input
    srcs, tiles, outs = [wq, wk, wv], [TQ, TK, TK], [q_out, k_out, v_out]
    ws = []
    for i in nl.static_range(3):
        w = nl.ndarray((128, KH, tiles[i] * 128), dtype=wq.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=w, src=srcs[i], dge_mode=nisa.dge_mode.none)
        ws.append(w)

    # identity, and the RoPE partner matrix: row n' ^ 32 of column n'
    eid = nl.ndarray((128, 128), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=eid, pattern=[[1, 128]], offset=0, channel_multiplier=-1)
    eye = nl.ndarray((128, 128), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eye, data=eid, op0=nl.equal, operand0=0)
    rid = nl.ndarray((128, 128), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=rid, pattern=[[64, 2], [-32, 2], [1, 32]], offset=32, channel_multiplier=-1)
    rot = nl.ndarray((128, 128), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rot, data=rid, op0=nl.equal, operand0=0)
    ones = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    eps = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=eps, value=EPS)

    # input, and input times gamma, FP32
    xb = nl.ndarray((128, B, KH), dtype=x.dtype, buffer=nl.sbuf)
    gx = nl.ndarray((128, B, KH), dtype=nl.float32, buffer=nl.sbuf)
    for b in nl.static_range(B):
        nisa.dma_copy(dst=xb[:, b, :], src=x[b])
        nisa.dma_copy(dst=gx[:, b, :], src=xg[b])
    xf = nl.ndarray((128, B, KH), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=xf, src=xb)
    cs = nl.ndarray((128, TQ * B), dtype=cos.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=cs, src=cos)
    sn = nl.ndarray((128, TQ * B), dtype=sin.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=sn, src=sin)

    # RMSNorm: per-partition sums of squares, then a ones matmul sums and broadcasts
    sq = nl.ndarray((128, B, KH), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=sq, data1=xf, data2=xf, op=nl.multiply)
    ss = nl.ndarray((128, B), dtype=nl.float32, buffer=nl.sbuf)
    for b in nl.static_range(B):
        nisa.tensor_reduce(dst=ss[:, b : b + 1], op=nl.add, data=sq[:, b, :], axis=1)
    tot = nl.ndarray((128, B), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=tot, stationary=ones, moving=ss)
    rstd = nl.ndarray((128, B), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=rstd, op=nl.rsqrt, data=tot, scale=1.0 / H, bias=eps)
    xn = nl.ndarray((128, KH, B), dtype=x.dtype, buffer=nl.sbuf)
    for b in nl.static_range(B):
        nisa.tensor_scalar(
            dst=xn[:, :, b], data=gx[:, b, :], op0=nl.multiply, operand0=rstd[:, b : b + 1]
        )

    # projections: output column n on partition n % 128, column t*B + b of tile t
    rs = []
    for i in nl.static_range(3):
        T = tiles[i]
        ps = nl.ndarray((128, T * B), dtype=nl.float32, buffer=nl.psum)
        for k in nl.sequential_range(KH):
            for t in nl.static_range(T):
                nisa.nc_matmul(
                    dst=ps[:, t * B : (t + 1) * B],
                    stationary=ws[i][:, k, t * 128 : (t + 1) * 128],
                    moving=xn[:, k, :],
                )
        r = nl.ndarray((128, T * B), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=r, src=ps)
        rs.append(r)

    # RoPE on q and k: r * cos + partner(r) * sin, the sign folded into sin
    for i in nl.static_range(2):
        T, r = tiles[i], rs[i]
        pp = nl.ndarray((128, T * B), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=pp, stationary=rot, moving=r)
        a = nl.ndarray((128, T * B), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=a, data1=r, data2=cs[:, 0 : T * B], op=nl.multiply)
        c = nl.ndarray((128, T * B), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=c, data1=pp, data2=sn[:, 0 : T * B], op=nl.multiply)
        e = nl.ndarray((128, T * B), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=e, data1=a, data2=c, op=nl.add)
        rs[i] = e

    # transpose each tile to rows [B, 128], four per PSUM bank, then one store per output
    for i in nl.static_range(3):
        T, r = tiles[i], rs[i]
        o = nl.ndarray((B, T * 128), dtype=x.dtype, buffer=nl.sbuf)
        for c in nl.static_range((T + 3) // 4):
            t0 = c * 4
            n = min(4, T - t0)
            tp = nl.ndarray((B, 512), dtype=nl.float32, buffer=nl.psum)
            for t in nl.static_range(n):
                nisa.nc_matmul(
                    dst=tp[:, t * 128 : (t + 1) * 128],
                    stationary=r[:, (t0 + t) * B : (t0 + t + 1) * B],
                    moving=eye,
                )
            nisa.tensor_copy(dst=o[:, t0 * 128 : (t0 + n) * 128], src=tp[:, 0 : n * 128])
        nisa.dma_copy(dst=outs[i], src=o)
    return q_out, k_out, v_out


def rope_tables(cos, sin, tiles):
    """cos/sin [B, 1, 64] -> the kernel's [128, tiles*B] tables, sin negated for d < 32."""
    B = cos.shape[0]
    sign = torch.ones(D, dtype=torch.float32, device=cos.device)
    sign[: D // 2] = -1.0
    cs = torch.stack([cos.reshape(B, D).float(), sin.reshape(B, D).float() * sign])
    # row j*64 + d, column t*B + b
    cs = cs.permute(0, 2, 1).repeat(1, 2, 1)[:, :, None, :].expand(2, 128, tiles, B)
    cs = cs.reshape(2, 128, tiles * B).contiguous()
    return cs[0], cs[1]


def decode_qkv_torch(h, gamma, wq, wk, wv, cos, sin):
    """h [B, 1, H], weights [H, N] -> Q [B, NQ/64, 1, 64], K and V [B, NK/64, 1, 64]."""
    B, H = h.shape[0], h.shape[2]
    KH = H // 128
    ct, st = rope_tables(cos, sin, wq.shape[1] // 128)
    q, k, v = decode_qkv(
        h.reshape(B, 128, KH),
        (h.float() * gamma.float()).reshape(B, 128, KH),
        *(w.reshape(128, KH, w.shape[1]) for w in (wq, wk, wv)),
        ct,
        st,
    )
    return tuple(t.reshape(B, -1, 1, D) for t in (q, k, v))
