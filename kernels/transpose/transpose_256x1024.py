# Transpose of a 256 x 1024 tensor on the tensor engine: two row tiles of eight 128 x 128 blocks.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def transpose_256x1024(a):
    """out = a.T for a [256, 1024] tensor; out dtype a.dtype."""
    out = nl.ndarray((1024, 256), dtype=a.dtype, buffer=nl.shared_hbm)
    # 128 x 128 identity: iota of column minus row, compared with 0
    d = nl.ndarray((128, 128), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=d, pattern=[[1, 128]], offset=0, channel_multiplier=-1)
    eye = nl.ndarray((128, 128), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eye, data=d, op0=nl.equal, operand0=0, engine=nisa.vector_engine)
    for m in nl.affine_range(2):
        r0 = m * 128
        # HBM -> SBUF: the row tile over all 1024 columns
        x = nl.ndarray((128, 1024), dtype=a.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=x, src=a[r0 : r0 + 128, 0:1024])
        for j in nl.affine_range(8):
            j0 = j * 128
            # block.T @ identity lands in FP32 PSUM
            t = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=t, stationary=x[0:128, j0 : j0 + 128], moving=eye)
            # PSUM -> SBUF in the output dtype
            y = nl.ndarray((128, 128), dtype=a.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=y, src=t)
            # block j of row tile m lands at out row j0, column r0
            nisa.dma_copy(dst=out[j0 : j0 + 128, r0 : r0 + 128], src=y)
    return out
