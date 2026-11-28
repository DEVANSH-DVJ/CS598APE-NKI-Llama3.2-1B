# Decode MLP for one TP rank, in NxDI's weight layout.
import nki
import nki.isa as nisa
import nki.language as nl

# weight loads, descriptors built on GpSimd
DGE = nisa.dge_mode.swdge
# matmul output columns, one FP32 PSUM bank
N = 512


@nki.jit
def decode_mlp(xt, gate_w, up_w, down_w):
    """xt [H, B] -> pre-all-reduce output y [B, H], in xt's dtype."""
    H, B = xt.shape
    NI = gate_w.shape[1]
    KH, KI = H // 128, NI // 128
    out = nl.ndarray((B, H), dtype=xt.dtype, buffer=nl.shared_hbm)

    xs = nl.ndarray((128, KH, B), dtype=xt.dtype, buffer=nl.sbuf)
    for k in nl.static_range(KH):
        nisa.dma_copy(dst=xs[:, k, :], src=xt[k * 128 : (k + 1) * 128, :])

    g = nl.ndarray((128, KI, B), dtype=nl.float32, buffer=nl.psum)
    u = nl.ndarray((128, KI, B), dtype=nl.float32, buffer=nl.psum)
    for k in nl.sequential_range(KH):
        wg = nl.ndarray((128, NI), dtype=gate_w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=wg, src=gate_w[k * 128 : (k + 1) * 128, :], dge_mode=DGE)
        wu = nl.ndarray((128, NI), dtype=up_w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=wu, src=up_w[k * 128 : (k + 1) * 128, :], dge_mode=DGE)
        for m in nl.static_range(KI):
            nisa.nc_matmul(
                dst=g[:, m, :], stationary=wg[:, m * 128 : (m + 1) * 128], moving=xs[:, k, :]
            )
            nisa.nc_matmul(
                dst=u[:, m, :], stationary=wu[:, m * 128 : (m + 1) * 128], moving=xs[:, k, :]
            )
    sg = nl.ndarray((128, KI, B), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=sg, op=nl.silu, data=g)
    h = nl.ndarray((128, KI, B), dtype=xt.dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=h, data1=sg, data2=u, op=nl.multiply)

    # h stationary: output rows land on B partitions, already [B, H]
    acc = nl.ndarray((B, H), dtype=nl.float32, buffer=nl.psum)
    for k in nl.sequential_range(KI):
        wd = nl.ndarray((128, H), dtype=down_w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=wd, src=down_w[k * 128 : (k + 1) * 128, :], dge_mode=DGE)
        for n in nl.static_range(H // N):
            nisa.nc_matmul(
                dst=acc[:, n * N : (n + 1) * N],
                stationary=h[:, k, :],
                moving=wd[:, n * N : (n + 1) * N],
            )
    o = nl.ndarray((B, H), dtype=xt.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=o, src=acc)
    nisa.dma_copy(dst=out, src=o)
    return out
