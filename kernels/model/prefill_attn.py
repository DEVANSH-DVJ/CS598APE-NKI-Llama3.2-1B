# Causal prefill attention, keys on partitions, per KV head.
import nki
import nki.isa as nisa
import nki.language as nl
import torch

NEG = -30000.0
MARGIN = 40.0  # shift above the self score
GROUP, D = 4, 64
DA = D + 1  # D plus a ones row or column


def shifted_queries(q, k, sel):
    """Query tile [65, 512]: Q^T over the row -(self score + margin), both unscaled."""
    qt = nl.ndarray((DA, 512), dtype=q.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=qt[0:D, :], src=q, dge_mode=nisa.dge_mode.none)
    ks = nl.ndarray((D, 512), dtype=q.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=ks, src=k, dge_mode=nisa.dge_mode.none)
    pd = nl.ndarray((D, 512), dtype=q.dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=pd, data1=qt[0:D, :], data2=ks, op=nl.multiply)
    # column sums land on partition 64
    ps = nl.ndarray((DA, 512), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=ps, stationary=sel, moving=pd)
    nisa.tensor_scalar(
        dst=qt[D:DA, :],
        data=ps[D:DA, :],
        op0=nl.multiply,
        operand0=-1.0,
        op1=nl.add,
        operand1=-MARGIN * D**0.5,
    )
    return qt


@nki.jit
def prefill_attn(qT, kT, va):
    """Causal softmax(Q K^T / 8) V as [H, 64, S] from Q^T, K^T and ones-extended V blocks."""
    H, S, G, T = qT.shape[0], qT.shape[2], kT.shape[0], va.shape[2]
    NT = S // 512
    assert S % 512 == 0 and T * 128 == S and H == G * GROUP, (S, T, H, G)

    out = nl.ndarray((H, D, S), dtype=qT.dtype, buffer=nl.shared_hbm)

    # mask[f, r, c] = NEG where key r*128 + f is after query c
    mask = nl.ndarray((128, 4, 512), dtype=nl.float32, buffer=nl.sbuf)
    for r in nl.static_range(4):
        idx = nl.ndarray((128, 512), dtype=nl.int32, buffer=nl.sbuf)
        nisa.iota(dst=idx, pattern=[[-1, 512]], offset=r * 128 - 1, channel_multiplier=1)
        nisa.tensor_scalar(
            dst=mask[:, r, :],
            data=idx,
            op0=nl.greater_equal,
            operand0=0,
            op1=nl.multiply,
            operand1=NEG,
        )

    # sel sums a tile's partitions into partition 64
    sel = nl.ndarray((D, DA), dtype=qT.dtype, buffer=nl.sbuf)
    nisa.memset(dst=sel, value=0.0)
    nisa.memset(dst=sel[:, D:DA], value=1.0)
    # ones copies partition 0 to every partition
    ones = nl.ndarray((1, DA), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)

    # each query tile is prepared one tile ahead
    qt = shifted_queries(qT[0, :, 0:512], kT[0, :, 0:512], sel)

    for g in nl.static_range(G):
        # row d, column token, ones row last
        kt = nl.ndarray((DA, S), dtype=kT.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=kt[0:D, :], src=kT[g], dge_mode=nisa.dge_mode.none)
        nisa.memset(dst=kt[D:DA, :], value=1.0)
        # partition f, block t is token t*128 + f, ones first
        vt = nl.ndarray((128, T, DA), dtype=va.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=vt, src=va[g], dge_mode=nisa.dge_mode.none)

        for hh in nl.static_range(GROUP):
            h = g * GROUP + hh
            for j in nl.static_range(NT):
                # next tile, the last wraps unused
                nxt = (h * NT + j + 1) % (H * NT)
                cn = (nxt % NT) * 512
                qn = shifted_queries(
                    qT[nxt // NT, :, cn : cn + 512], kT[nxt // NT // GROUP, :, cn : cn + 512], sel
                )
                acc = nl.ndarray((DA, 512), dtype=nl.float32, buffer=nl.psum)

                # scores run two key blocks ahead of the exponentials
                sc = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=sc, stationary=kt[:, 0:128], moving=qt)
                sn = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=sn, stationary=kt[:, 128:256], moving=qt)

                # key blocks before the query tile
                for t in nl.static_range(4 * j):
                    sa = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(
                        dst=sa, stationary=kt[:, (t + 2) * 128 : (t + 3) * 128], moving=qt
                    )
                    pr = nl.ndarray((128, 512), dtype=qT.dtype, buffer=nl.sbuf)
                    nisa.activation(dst=pr, op=nl.exp, data=sc, scale=D**-0.5)
                    nisa.nc_matmul(dst=acc, stationary=vt[:, t, :], moving=pr)
                    sc = sn
                    sn = sa

                # key blocks inside the query tile, masked
                sd = nl.ndarray((128, 4, 512), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=sd[:, 0, :], data1=sc, data2=mask[:, 0, :], op=nl.add)
                nisa.tensor_tensor(dst=sd[:, 1, :], data1=sn, data2=mask[:, 1, :], op=nl.add)
                for r in nl.static_range(2, 4):
                    t = 4 * j + r
                    sa = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=sa, stationary=kt[:, t * 128 : (t + 1) * 128], moving=qt)
                    nisa.tensor_tensor(dst=sd[:, r, :], data1=sa, data2=mask[:, r, :], op=nl.add)
                for r in nl.static_range(4):
                    pr = nl.ndarray((128, 512), dtype=qT.dtype, buffer=nl.sbuf)
                    nisa.activation(dst=pr, op=nl.exp, data=sd[:, r, :], scale=D**-0.5)
                    nisa.nc_matmul(dst=acc, stationary=vt[:, 4 * j + r, :], moving=pr)

                # divide by the row sums in partition 0
                ob = nl.ndarray((DA, 512), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=ob, src=acc, engine=nisa.vector_engine)
                rc = nl.ndarray((1, 512), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=rc, data=ob[0:1, :])
                bc = nl.ndarray((DA, 512), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=bc, stationary=ones, moving=rc)
                on = nl.ndarray((DA, 512), dtype=qT.dtype, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=on, data1=ob, data2=bc, op=nl.multiply)
                nisa.dma_copy(dst=out[h, :, j * 512 : (j + 1) * 512], src=on[1:DA, :])
                qt = qn
    return out


def prefill_attn_torch(Q, K, V):
    """Q [H, S, 64], K and V [H/4, S, 64]: causal softmax(Q K^T / 8) V as [H, 64, S]."""
    G, S = V.shape[0], V.shape[1]
    # partition f, block t is token t*128 + f, ones first
    va = torch.cat([torch.ones_like(V[:, :, :1]), V], dim=2)
    va = va.reshape(G, S // 128, 128, DA).permute(0, 2, 1, 3)
    return prefill_attn(Q.transpose(1, 2), K.transpose(1, 2), va)
