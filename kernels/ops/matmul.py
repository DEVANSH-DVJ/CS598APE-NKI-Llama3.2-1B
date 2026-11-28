# Matrix product on the tensor engine, over 128-deep K blocks.
import nki
import nki.isa as nisa
import nki.language as nl

P, F = 128, 512  # tile partitions and free-axis elements


@nki.jit
def matmul(a, b):
    """out = a @ b for a [M, K] and b [K, N]; FP32 accumulation in PSUM, out dtype a.dtype."""
    M, K = a.shape
    N = b.shape[1]
    blocks = (K + P - 1) // P
    out = nl.ndarray((M, N), dtype=a.dtype, buffer=nl.shared_hbm)
    # identity: column minus row compared with 0
    eid = nl.ndarray((P, P), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=eid, pattern=[[1, P]], offset=0, channel_multiplier=-1)
    eye = nl.ndarray((P, P), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eye, data=eid, op0=nl.equal, operand0=0, engine=nisa.vector_engine)
    for m in nl.affine_range((M + P - 1) // P):
        r0 = m * P
        rows = min(P, M - r0)
        # the row tile over all of K: K bounded by SBUF
        a_rows = nl.ndarray((rows, K), dtype=a.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=a_rows, src=a[r0 : r0 + rows, 0:K])
        # each K block transposed: the stationary operands
        a_t = nl.ndarray((P, blocks * P), dtype=a.dtype, buffer=nl.sbuf)
        for k in nl.affine_range(blocks):
            k0 = k * P
            depth = min(P, K - k0)
            # block.T @ identity lands in FP32 PSUM
            t = nl.ndarray((depth, rows), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(
                dst=t, stationary=a_rows[0:rows, k0 : k0 + depth], moving=eye[0:rows, 0:rows]
            )
            nisa.tensor_copy(dst=a_t[0:depth, k0 : k0 + rows], src=t)
        for n in nl.affine_range((N + F - 1) // F):
            c0 = n * F
            cols = min(F, N - c0)
            # accumulate the K blocks in PSUM
            acc = nl.ndarray((rows, cols), dtype=nl.float32, buffer=nl.psum)
            for k in nl.affine_range(blocks):
                k0 = k * P
                depth = min(P, K - k0)
                # HBM -> SBUF: the matching K block of b
                b_blk = nl.ndarray((depth, cols), dtype=b.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=b_blk, src=b[k0 : k0 + depth, c0 : c0 + cols])
                nisa.nc_matmul(dst=acc, stationary=a_t[0:depth, k0 : k0 + rows], moving=b_blk)
            # PSUM -> SBUF in out dtype, then HBM
            y = nl.ndarray((rows, cols), dtype=a.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=y, src=acc)
            nisa.dma_copy(dst=out[r0 : r0 + rows, c0 : c0 + cols], src=y)
    return out
