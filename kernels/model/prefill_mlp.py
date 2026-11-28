# Prefill MLP for one TP rank, input RMSNorm fused.
import nki
import nki.isa as nisa
import nki.language as nl

T = 512  # tokens per block
GC, DC = 256, 512  # gate/up and down columns per weight load


@nki.jit
def prefill_mlp(x, gamma, gate_w, up_w, down_w, eps):
    """x [N, H], FP32 gamma [128, H/128] -> pre-all-reduce y [N, H] = MLP(RMSNorm(x)) in x.dtype."""
    N, H = x.shape
    NI = gate_w.shape[1]
    KH, KI = H // 128, NI // 128
    assert N % T == 0 and H % DC == 0 and NI % GC == 0, (N, H, NI)
    out = nl.ndarray((N, H), dtype=x.dtype, buffer=nl.shared_hbm)

    # identity: column minus row compared with 0
    eid = nl.ndarray((128, 128), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=eid, pattern=[[1, 128]], offset=0, channel_multiplier=-1)
    eye = nl.ndarray((128, 128), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eye, data=eid, op0=nl.equal, operand0=0, engine=nisa.vector_engine)
    gf = nl.ndarray((128, KH), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=gf, src=gamma)
    eb = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=eb, value=eps)

    for b in nl.affine_range(N // T):
        # x * rsqrt(mean square + eps), tokens on partitions
        xn = nl.ndarray((128, T // 128, H), dtype=x.dtype, buffer=nl.sbuf)
        for r in nl.affine_range(T // 128):
            xs = nl.ndarray((128, H), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=xs, src=x[b * T + r * 128 : b * T + (r + 1) * 128, :])
            sq = nl.ndarray((128, H), dtype=x.dtype, buffer=nl.sbuf)
            ss = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation_reduce(dst=sq, op=nl.square, data=xs, reduce_op=nl.add, reduce_res=ss)
            rs = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=rs, op=nl.rsqrt, data=ss, scale=1.0 / H, bias=eb)
            nisa.tensor_scalar(dst=xn[:, r, :], data=xs, op0=nl.multiply, operand0=rs)

        # transposed to hidden on partitions, times gamma
        xt = nl.ndarray((128, KH, T), dtype=x.dtype, buffer=nl.sbuf)
        for k in nl.affine_range(KH):
            tp = nl.ndarray((128, T), dtype=nl.float32, buffer=nl.psum)
            for r in nl.affine_range(T // 128):
                nisa.nc_matmul(
                    dst=tp[:, r * 128 : (r + 1) * 128],
                    stationary=xn[:, r, k * 128 : (k + 1) * 128],
                    moving=eye,
                )
            nisa.activation(dst=xt[:, k, :], op=nl.copy, data=tp, scale=gf[:, k : k + 1])

        # silu(gate) * up, intermediate on partitions
        ht = nl.ndarray((128, KI, T), dtype=x.dtype, buffer=nl.sbuf)
        for c in nl.affine_range(NI // GC):
            wg = nl.ndarray((128, KH, GC), dtype=gate_w.dtype, buffer=nl.sbuf)
            wu = nl.ndarray((128, KH, GC), dtype=up_w.dtype, buffer=nl.sbuf)
            for k in nl.affine_range(KH):
                rows = k * 128
                nisa.dma_copy(dst=wg[:, k, :], src=gate_w[rows : rows + 128, c * GC : (c + 1) * GC])
                nisa.dma_copy(dst=wu[:, k, :], src=up_w[rows : rows + 128, c * GC : (c + 1) * GC])
            for m in nl.affine_range(GC // 128):
                g = nl.ndarray((128, T), dtype=nl.float32, buffer=nl.psum)
                u = nl.ndarray((128, T), dtype=nl.float32, buffer=nl.psum)
                for k in nl.sequential_range(KH):
                    nisa.nc_matmul(
                        dst=g, stationary=wg[:, k, m * 128 : (m + 1) * 128], moving=xt[:, k, :]
                    )
                    nisa.nc_matmul(
                        dst=u, stationary=wu[:, k, m * 128 : (m + 1) * 128], moving=xt[:, k, :]
                    )
                sg = nl.ndarray((128, T), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=sg, op=nl.silu, data=g)
                nisa.tensor_tensor(
                    dst=ht[:, c * (GC // 128) + m, :], data1=sg, data2=u, op=nl.multiply
                )

        # down projection, tokens on partitions
        for c in nl.affine_range(H // DC):
            wd = nl.ndarray((128, KI, DC), dtype=down_w.dtype, buffer=nl.sbuf)
            for k in nl.affine_range(KI):
                nisa.dma_copy(
                    dst=wd[:, k, :], src=down_w[k * 128 : (k + 1) * 128, c * DC : (c + 1) * DC]
                )
            for r in nl.affine_range(T // 128):
                acc = nl.ndarray((128, DC), dtype=nl.float32, buffer=nl.psum)
                for k in nl.sequential_range(KI):
                    nisa.nc_matmul(
                        dst=acc, stationary=ht[:, k, r * 128 : (r + 1) * 128], moving=wd[:, k, :]
                    )
                y = nl.ndarray((128, DC), dtype=x.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=y, src=acc)
                nisa.dma_copy(
                    dst=out[b * T + r * 128 : b * T + (r + 1) * 128, c * DC : (c + 1) * DC], src=y
                )
    return out
