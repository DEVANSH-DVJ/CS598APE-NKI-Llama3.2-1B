# Decode attention over the cached tokens, per (sequence, KV-head pair), K cache transposed.
# The new token and normalization are added in decode_attn_torch.py.
import os

import nki
import nki.isa as nisa
import nki.language as nl

# swdge makes GpSimd generate a descriptor per 128 B V row (3x slower at b4 8K)
DGE = getattr(nisa.dge_mode, os.environ.get('OPT_ATTN_DGE', 'none'))

NEG = -30000.0
CHUNK = 4096  # tokens per K/V load


def chunking(seq_len):
    tc = min(seq_len, CHUNK)
    assert seq_len % tc == 0 and tc % 512 == 0, seq_len
    return tc, seq_len // tc, tc // 128


@nki.jit
def decode_attn_prior(qbd, kt, vb, lens):
    """Unnormalized output o, row sums l and shift m per KV-head pair (see decode_attn_torch)."""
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
        lv = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=lv, src=lens[b], dge_mode=DGE)
        idx = nl.ndarray((128, WT), dtype=nl.int32, buffer=nl.sbuf)
        nisa.iota(dst=idx, pattern=[[TC, NC], [128, NBC], [0, 8]], offset=0, channel_multiplier=1)
        bias = nl.ndarray((128, WT), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=bias, data=idx, op0=nl.greater_equal, operand0=lv, op1=nl.multiply, operand1=NEG
        )

        for p in nl.static_range(NP):
            qt = nl.ndarray((128, 8), dtype=qbd.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=qt, src=qbd[b, p], dge_mode=DGE)

            # scores with tokens on partitions, column (block, head)
            sc = nl.ndarray((128, WT), dtype=nl.float32, buffer=nl.psum)
            for c in nl.static_range(NC):
                kc = nl.ndarray((128, TC), dtype=kt.dtype, buffer=nl.sbuf)
                for gi in nl.static_range(2):
                    nisa.dma_copy(
                        dst=kc[gi * 64 : (gi + 1) * 64, :],
                        src=kt[b, 2 * p + gi, :, c * TC : (c + 1) * TC],
                        dge_mode=DGE,
                    )
                for j in nl.static_range(NBC):
                    col = (c * NBC + j) * 8
                    nisa.nc_matmul(
                        dst=sc[:, col : col + 8],
                        stationary=kc[:, j * 128 : (j + 1) * 128],
                        moving=qt,
                    )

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

            acc = nl.ndarray((128, 8), dtype=nl.float32, buffer=nl.psum)
            lp = nl.ndarray((8, 1), dtype=nl.float32, buffer=nl.psum)
            for c in nl.static_range(NC):
                vc = nl.ndarray((128, NBC, 128), dtype=vb.dtype, buffer=nl.sbuf)
                for j in nl.static_range(NBC):
                    for gi in nl.static_range(2):
                        nisa.dma_copy(
                            dst=vc[:, j, gi * 64 : (gi + 1) * 64],
                            src=vb[b, 2 * p + gi, c, j],
                            dge_mode=DGE,
                        )
                for j in nl.static_range(NBC):
                    col = (c * NBC + j) * 8
                    nisa.nc_matmul(dst=acc, stationary=vc[:, j, :], moving=pr[:, col : col + 8])
                    nisa.nc_matmul(dst=lp, stationary=pr[:, col : col + 8], moving=ones_bf)

            o_sb = nl.ndarray((128, 8), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=o_sb, src=acc)
            nisa.dma_copy(dst=o_out[b, p], src=o_sb)
            l_sb = nl.ndarray((8, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=l_sb, src=lp)
            nisa.dma_copy(dst=l_out[b, p], src=l_sb)
            nisa.dma_copy(dst=m_out[b, p], src=gm)
    return o_out, l_out, m_out
