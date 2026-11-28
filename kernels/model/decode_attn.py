# Decode attention over a transposed K cache, per KV-head pair.
import nki
import nki.isa as nisa
import nki.language as nl
import torch

NEG = -30000.0
CHUNK = 8192  # tokens per K/V load, at most 8192 (scores fill one PSUM bank)
KVH, GROUP, D = 4, 4, 64


@nki.jit
def decode_attn(q, kt, vr, lens):
    """Unnormalized output o, row sums l and shift m per KV-head pair (see decode_attn_torch)."""
    # TC tokens per chunk, L per partition run, W score columns per chunk
    B, NP, NC, L = kt.shape[0], kt.shape[1], kt.shape[3], kt.shape[5]
    TC = 128 * L
    W = L * 8

    o_out = nl.ndarray((B, NP, D, 8), dtype=nl.float32, buffer=nl.shared_hbm)
    l_out = nl.ndarray((B, NP, 8), dtype=nl.float32, buffer=nl.shared_hbm)
    m_out = nl.ndarray((B, NP, 1, 1), dtype=nl.float32, buffer=nl.shared_hbm)

    ones_bf = nl.ndarray((128, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=ones_bf, value=1.0)
    ones_row = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones_row, value=1.0)
    # sel[k, p*8 + gi*4 + h] = 1 at k = gi*16 + p*8 + gi*4 + h
    sidx = nl.ndarray((32, NP * 8), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=sidx, pattern=[[-8, NP], [-20, 2], [-1, 4]], offset=0, channel_multiplier=1)
    sel = nl.ndarray((32, NP * 8), dtype=q.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=sel, data=sidx, op0=nl.equal, operand0=0)
    # score (f, (c*L + j)*8 + gi*4 + h) is token c*TC + f*L + j
    idx = nl.ndarray((128, NC * W), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=idx, pattern=[[TC, NC], [1, L], [0, 8]], offset=0, channel_multiplier=L)

    for b in nl.static_range(B):
        # mask bias: NEG at tokens past the sequence length
        lv = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=lv, src=lens[b], dge_mode=nisa.dge_mode.none)
        bias = nl.ndarray((128, NC * W), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=bias, data=idx, op0=nl.greater_equal, operand0=lv, op1=nl.multiply, operand1=NEG
        )

        # qs[gi*16 + n, gi*64 + d] = q[b, n, d] for query head n, else 0
        qs = nl.ndarray((32, 2 * D), dtype=q.dtype, buffer=nl.sbuf)
        nisa.memset(dst=qs, value=0.0)
        for gi in nl.static_range(2):
            nisa.dma_copy(
                dst=qs[gi * 16 : (gi + 1) * 16, gi * D : (gi + 1) * D],
                src=q[b],
                dge_mode=nisa.dge_mode.none,
            )

        for p in nl.static_range(NP):
            # block-diagonal scaled q: row (gi, d), column gi*4 + h
            qp = nl.ndarray((128, 8), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=qp, stationary=qs, moving=sel[:, p * 8 : (p + 1) * 8])
            qt = nl.ndarray((128, 8), dtype=q.dtype, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=qt, data=qp, op0=nl.multiply, operand0=D**-0.5)

            # pass 1: masked scores, one K chunk per load
            s = nl.ndarray((128, NC * W), dtype=nl.float32, buffer=nl.sbuf)
            for c in nl.static_range(NC):
                # row (gi, d), column (f, j) is token c*TC + f*L + j
                kc = nl.ndarray((128, 128, L), dtype=kt.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=kc, src=kt[b, p, :, c], dge_mode=nisa.dge_mode.none)
                sc = nl.ndarray((128, W), dtype=nl.float32, buffer=nl.psum)
                for j in nl.static_range(L):
                    nisa.nc_matmul(
                        dst=sc[:, j * 8 : (j + 1) * 8],
                        stationary=kc.ap(pattern=[[128 * L, 128], [L, 128]], offset=j),
                        moving=qt,
                    )
                nisa.tensor_tensor(
                    dst=s[:, c * W : (c + 1) * W],
                    data1=sc,
                    data2=bias[:, c * W : (c + 1) * W],
                    op=nl.add,
                )

            # shift by the pair's max, broadcast to all partitions
            mx = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=mx, op=nl.maximum, data=s, axis=1)
            gm = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_partition_reduce(dst=gm, op=nl.maximum, data=mx)
            bc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=bc, stationary=ones_row, moving=gm)
            negm = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=negm, data=bc, op0=nl.multiply, operand0=-1.0)
            pr = nl.ndarray((128, NC * W), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.activation(dst=pr, op=nl.exp, data=s, bias=negm)

            # row sums per head, over all runs
            lp = nl.ndarray((1, 8), dtype=nl.float32, buffer=nl.psum)
            for t in nl.static_range(NC * L):
                nisa.nc_matmul(dst=lp, stationary=ones_bf, moving=pr[:, t * 8 : (t + 1) * 8])

            # pass 2: o per head of the pair, one V chunk per load
            acc = nl.ndarray((D, 8), dtype=nl.float32, buffer=nl.psum)
            for c in nl.static_range(NC):
                # partition f, row j is token c*TC + f*L + j
                vc = nl.ndarray((128, 2, L, D), dtype=vr.dtype, buffer=nl.sbuf)
                for gi in nl.static_range(2):
                    nisa.dma_copy(
                        dst=vc[:, gi], src=vr[b, 2 * p + gi, c], dge_mode=nisa.dge_mode.none
                    )
                for j in nl.static_range(L):
                    for gi in nl.static_range(2):
                        col = (c * L + j) * 8 + gi * 4
                        nisa.nc_matmul(
                            dst=acc[:, gi * 4 : (gi + 1) * 4],
                            stationary=vc[:, gi, j, :],
                            moving=pr[:, col : col + 4],
                        )

            # o, l, m: PSUM -> SBUF -> HBM
            o_sb = nl.ndarray((D, 8), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=o_sb, src=acc)
            nisa.dma_copy(dst=o_out[b, p], src=o_sb)
            l_sb = nl.ndarray((1, 8), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=l_sb, src=lp)
            # l stores as one row through an access pattern
            nisa.dma_copy(dst=l_out.ap(pattern=[[8, 1], [1, 8]], offset=(b * NP + p) * 8), src=l_sb)
            nisa.dma_copy(dst=m_out[b, p], src=gm)
    return o_out, l_out, m_out


def kernel_inputs(q, kt_cache, v_cache, lens):
    B, S = q.shape[0], kt_cache.shape[3]
    tc = min(S, CHUNK)
    assert S % tc == 0 and tc % 128 == 0, S
    # token c*tc + f*(tc // 128) + j: chunk c, partition f, run position j
    kt = kt_cache.reshape(B, 2, 2 * D, S // tc, 128, tc // 128)
    vr = v_cache.reshape(B, KVH, S // tc, 128, tc // 128, D)
    lens128 = lens.to(torch.float32).reshape(B, 1, 1).expand(B, 128, 1).contiguous()
    return q, kt, vr, lens128


def unpack(o, lsum, m):
    B = o.shape[0]
    o = o.transpose(-1, -2).reshape(B, 2 * 2 * GROUP, D)
    lsum = lsum.reshape(B, 2 * 2 * GROUP)
    m = m.reshape(B, 2, 1).expand(B, 2, 2 * GROUP).reshape(B, 2 * 2 * GROUP)
    return o, lsum, m


def decode_attn_torch(Q, K, V, kt_cache, v_cache, lens):
    """Q [B, 16, 1, 64], new K/V [B, 4, 1, 64], caches [B, 4, 64, S] / [B, 4, S, 64], lens [B].

    Returns the attention output [B, 16, 1, 64].
    """
    B = Q.shape[0]
    q = Q[:, :, 0, :]
    o, lsum, m = unpack(*decode_attn(*kernel_inputs(q, kt_cache, v_cache, lens)))
    # the new token joins under a common shift
    k_new = K[:, :, 0, :].repeat_interleave(GROUP, dim=1).to(torch.float32)
    v_new = V[:, :, 0, :].repeat_interleave(GROUP, dim=1).to(torch.float32)
    s_new = (q.to(torch.float32) * D**-0.5 * k_new).sum(-1)
    top = torch.maximum(m, s_new)
    a, c = torch.exp(m - top), torch.exp(s_new - top)
    out = (o * a[..., None] + v_new * c[..., None]) / (lsum * a + c)[..., None]
    return out.to(Q.dtype).reshape(B, 2 * 2 * GROUP, 1, D)
