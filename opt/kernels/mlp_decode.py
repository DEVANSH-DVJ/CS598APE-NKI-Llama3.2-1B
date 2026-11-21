# Decode MLP for one TP rank, weights in NxDI's kernel layout (gate/up [H, I], down [I, H]).
import os

import nki
import nki.isa as nisa
import nki.language as nl

# 'none': descriptors built by the runtime, ~1.4x faster weight loads than swdge on trn1
DGE = getattr(nisa.dge_mode, os.environ.get('OPT_MLP_DGE', 'none'))


@nki.jit
def mlp_decode(xt, gate_w, up_w, down_w):
    """xt [H, B] -> pre-all-reduce output as [128, H/128, B]: (p, m, b) = y[b, m*128 + p]."""
    H, B = xt.shape
    NI = gate_w.shape[1]
    KH, KI = H // 128, NI // 128
    out = nl.ndarray((128, KH, B), dtype=nl.float32, buffer=nl.shared_hbm)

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

    acc = nl.ndarray((128, KH, B), dtype=nl.float32, buffer=nl.psum)
    for k in nl.sequential_range(KI):
        wd = nl.ndarray((128, H), dtype=down_w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=wd, src=down_w[k * 128 : (k + 1) * 128, :], dge_mode=DGE)
        for m in nl.static_range(KH):
            nisa.nc_matmul(
                dst=acc[:, m, :], stationary=wd[:, m * 128 : (m + 1) * 128], moving=h[:, k, :]
            )
    o = nl.ndarray((128, KH, B), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=o, src=acc)
    nisa.dma_copy(dst=out, src=o)
    return out
