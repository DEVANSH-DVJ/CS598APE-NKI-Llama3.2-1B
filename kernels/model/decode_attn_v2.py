# Decode attention v2: precomputed DMA descriptors, one V row per transfer.
import nki
import nki.isa as nisa
import nki.language as nl
import torch

NEG = -30000.0
CHUNK = 4096  # tokens per K/V load


def chunking(seq_len):
    tc = min(seq_len, CHUNK)
    assert seq_len % tc == 0 and tc % 512 == 0, seq_len
    return tc, seq_len // tc, tc // 128


@nki.jit
def decode_attn(qbd, kt, vb, lens):
    """Unnormalized output o, row sums l and shift m per KV-head pair (see decode_attn_torch)."""
    # TC tokens per chunk, NBC blocks of 128 per chunk, WT score columns
    B, NP = qbd.shape[0], qbd.shape[1]
    S = kt.shape[3]
    NC, NBC = vb.shape[2], vb.shape[3]
    TC = 128 * NBC
    NB = NC * NBC
    WT = NB * 8
    assert S == NC * TC and WT <= 4096

    o_out = nl.ndarray((B, NP, 128, 8), dtype=nl.float32, buffer=nl.shared_hbm)
    l_out = nl.ndarray((B, NP, 8, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    m_out = nl.ndarray((B, NP, 1, 1), dtype=nl.float32, buffer=nl.shared_hbm)

    ones_bf = nl.ndarray((128, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=ones_bf, value=1.0)
    ones_row = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones_row, value=1.0)

    for b in nl.static_range(B):
        # mask bias: NEG at tokens past the sequence length
        lv = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=lv, src=lens[b], dge_mode=nisa.dge_mode.none)
        idx = nl.ndarray((128, WT), dtype=nl.int32, buffer=nl.sbuf)
        nisa.iota(dst=idx, pattern=[[TC, NC], [128, NBC], [0, 8]], offset=0, channel_multiplier=1)
        bias = nl.ndarray((128, WT), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=bias, data=idx, op0=nl.greater_equal, operand0=lv, op1=nl.multiply, operand1=NEG
        )

        for p in nl.static_range(NP):
            # block-diagonal scaled q: row (gi, d), column gi*4 + h
            qt = nl.ndarray((128, 8), dtype=qbd.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=qt, src=qbd[b, p], dge_mode=nisa.dge_mode.none)

            # pass 1: scores, one K chunk per load
            sc = nl.ndarray((128, WT), dtype=nl.float32, buffer=nl.psum)
            for c in nl.static_range(NC):
                # row (gi, d), column t is token c*TC + t
                kc = nl.ndarray((128, TC), dtype=kt.dtype, buffer=nl.sbuf)
                for gi in nl.static_range(2):
                    nisa.dma_copy(
                        dst=kc[gi * 64 : (gi + 1) * 64, :],
                        src=kt[b, 2 * p + gi, :, c * TC : (c + 1) * TC],
                        dge_mode=nisa.dge_mode.none,
                    )
                for j in nl.static_range(NBC):
                    col = (c * NBC + j) * 8
                    nisa.nc_matmul(
                        dst=sc[:, col : col + 8],
                        stationary=kc[:, j * 128 : (j + 1) * 128],
                        moving=qt,
                    )

            # mask, then shift by the pair's max, broadcast to all partitions
            s = nl.ndarray((128, WT), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=s, data1=sc, data2=bias, op=nl.add)
            mx = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=mx, op=nl.maximum, data=s, axis=1)
            gm = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_partition_reduce(dst=gm, op=nl.maximum, data=mx)
            bc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=bc, stationary=ones_row, moving=gm)
            negm = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=negm, data=bc, op0=nl.multiply, operand0=-1.0)
            pr = nl.ndarray((128, WT), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.activation(dst=pr, op=nl.exp, data=s, bias=negm)

            # pass 2: o and row sums per head, one V chunk per load
            acc = nl.ndarray((128, 8), dtype=nl.float32, buffer=nl.psum)
            lp = nl.ndarray((8, 1), dtype=nl.float32, buffer=nl.psum)
            for c in nl.static_range(NC):
                # partition f of block j is token c*TC + j*128 + f
                vc = nl.ndarray((128, NBC, 128), dtype=vb.dtype, buffer=nl.sbuf)
                for j in nl.static_range(NBC):
                    for gi in nl.static_range(2):
                        nisa.dma_copy(
                            dst=vc[:, j, gi * 64 : (gi + 1) * 64],
                            src=vb[b, 2 * p + gi, c, j],
                            dge_mode=nisa.dge_mode.none,
                        )
                for j in nl.static_range(NBC):
                    col = (c * NBC + j) * 8
                    nisa.nc_matmul(dst=acc, stationary=vc[:, j, :], moving=pr[:, col : col + 8])
                    nisa.nc_matmul(dst=lp, stationary=pr[:, col : col + 8], moving=ones_bf)

            # o, l, m: PSUM -> SBUF -> HBM
            o_sb = nl.ndarray((128, 8), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=o_sb, src=acc)
            nisa.dma_copy(dst=o_out[b, p], src=o_sb)
            l_sb = nl.ndarray((8, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=l_sb, src=lp)
            nisa.dma_copy(dst=l_out[b, p], src=l_sb)
            nisa.dma_copy(dst=m_out[b, p], src=gm)
    return o_out, l_out, m_out


KVH, GROUP, D = 4, 4, 64


def kernel_inputs(q, kt_cache, v_cache, lens):
    B, S = q.shape[0], kt_cache.shape[3]
    # block-diagonal q: group gi at rows gi*64, columns gi*4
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


def decode_attn_torch(Q, K, V, kt_cache, v_cache, lens):
    """Q [B, 16, 1, 64], new K/V [B, 4, 1, 64], caches [B, 4, 64, S] / [B, 4, S, 64], lens [B].

    Returns the attention output [B, 16, 1, 64].
    """
    B = Q.shape[0]
    q = Q[:, :, 0, :] / D**0.5
    o, lsum, m = unpack(*decode_attn(*kernel_inputs(q, kt_cache, v_cache, lens)))
    # the new token joins under a common shift
    k_new = K[:, :, 0, :].repeat_interleave(GROUP, dim=1).to(torch.float32)
    v_new = V[:, :, 0, :].repeat_interleave(GROUP, dim=1).to(torch.float32)
    s_new = (q.to(torch.float32) * k_new).sum(-1)
    top = torch.maximum(m, s_new)
    a, c = torch.exp(m - top), torch.exp(s_new - top)
    out = (o * a[..., None] + v_new * c[..., None]) / (lsum * a + c)[..., None]
    return out.to(Q.dtype).reshape(B, 2 * 2 * GROUP, 1, D)
