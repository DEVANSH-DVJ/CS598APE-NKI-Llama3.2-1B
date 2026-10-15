# [256, 1024] @ [1024, 1024] on the tensor engine: 128 x 512 tiles, 128-deep K chunks in FP32 PSUM.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def matmul_256x1024x1024(a, b):
    """out = a @ b for a [256, 1024] and b [1024, 1024]; out dtype a.dtype.

    FP32 accumulation in PSUM over eight 128-deep K chunks (tensor engine).
    """
    out = nl.ndarray((256, 1024), dtype=a.dtype, buffer=nl.shared_hbm)
    # 128 x 128 identity: iota of column minus row, compared with 0
    d = nl.ndarray((128, 128), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=d, pattern=[[1, 128]], offset=0, channel_multiplier=-1)
    eye = nl.ndarray((128, 128), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eye, data=d, op0=nl.equal, operand0=0, engine=nisa.vector_engine)
    for m in nl.affine_range(2):
        r0 = m * 128
        # HBM -> SBUF: the row tile over all of K
        a_rows = nl.ndarray((128, 1024), dtype=a.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=a_rows, src=a[r0 : r0 + 128, 0:1024])
        # each K chunk transposed on the PE array: the stationary operands
        a_t = nl.ndarray((128, 1024), dtype=a.dtype, buffer=nl.sbuf)
        for k in nl.affine_range(8):
            k0 = k * 128
            # chunk.T @ identity lands in FP32 PSUM
            t = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=t, stationary=a_rows[0:128, k0 : k0 + 128], moving=eye)
            nisa.tensor_copy(dst=a_t[0:128, k0 : k0 + 128], src=t)
        for n in nl.affine_range(2):
            c0 = n * 512
            # accumulate the K chunks in PSUM
            acc = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
            for k in nl.affine_range(8):
                k0 = k * 128
                # HBM -> SBUF: the matching K chunk of b
                b_blk = nl.ndarray((128, 512), dtype=b.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=b_blk, src=b[k0 : k0 + 128, c0 : c0 + 512])
                nisa.nc_matmul(dst=acc, stationary=a_t[0:128, k0 : k0 + 128], moving=b_blk)
            # PSUM -> SBUF in the output dtype, then SBUF -> HBM
            y = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=y, src=acc)
            nisa.dma_copy(dst=out[r0 : r0 + 128, c0 : c0 + 512], src=y)
    return out
