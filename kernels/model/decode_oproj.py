# Decode O projection for one TP rank, before the all-reduce.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def decode_oproj(x, w):
    """x [B, 128, KQ], w [128, KQ, H] -> y [B, H] BF16; input index n is p*KQ + k."""
    B, KQ = x.shape[0], x.shape[2]
    H = w.shape[2]
    T = H // 128
    out = nl.ndarray((B, H), dtype=x.dtype, buffer=nl.shared_hbm)

    # weight first: no dependency on the input
    ws = nl.ndarray((128, KQ, H), dtype=w.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=ws, src=w, dge_mode=nisa.dge_mode.none)
    eid = nl.ndarray((128, 128), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=eid, pattern=[[1, 128]], offset=0, channel_multiplier=-1)
    eye = nl.ndarray((128, 128), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eye, data=eid, op0=nl.equal, operand0=0)

    xs = nl.ndarray((128, KQ, B), dtype=x.dtype, buffer=nl.sbuf)
    for b in nl.static_range(B):
        nisa.dma_copy(dst=xs[:, :, b], src=x[b])

    # output column n on partition n % 128, column t*B + b of tile t
    ps = nl.ndarray((128, T * B), dtype=nl.float32, buffer=nl.psum)
    for k in nl.sequential_range(KQ):
        for t in nl.static_range(T):
            nisa.nc_matmul(
                dst=ps[:, t * B : (t + 1) * B],
                stationary=ws[:, k, t * 128 : (t + 1) * 128],
                moving=xs[:, k, :],
            )
    r = nl.ndarray((128, T * B), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=r, src=ps)

    # transpose each tile to rows [B, 128], four per PSUM bank
    o = nl.ndarray((B, H), dtype=x.dtype, buffer=nl.sbuf)
    for c in nl.static_range(T // 4):
        tp = nl.ndarray((B, 512), dtype=nl.float32, buffer=nl.psum)
        for t in nl.static_range(4):
            j = c * 4 + t
            nisa.nc_matmul(
                dst=tp[:, t * 128 : (t + 1) * 128], stationary=r[:, j * B : (j + 1) * B], moving=eye
            )
        nisa.tensor_copy(dst=o[:, c * 512 : (c + 1) * 512], src=tp)
    nisa.dma_copy(dst=out, src=o)
    return out


def decode_oproj_torch(a, w):
    """a [B, 1, NQ], w [NQ, H] -> this rank's partial output [B, 1, H]."""
    B, NQ = a.shape[0], a.shape[2]
    KQ = NQ // 128
    y = decode_oproj(a.reshape(B, 128, KQ), w.reshape(128, KQ, w.shape[1]))
    return y[:, None, :]
