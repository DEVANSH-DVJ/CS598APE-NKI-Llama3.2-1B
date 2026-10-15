# Transpose of a 129 x 513 tensor on the tensor engine: blocks times an identity into FP32 PSUM.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def transpose_129x513(a):
    """out = a.T for a [129, 513] tensor; out dtype a.dtype."""
    out = nl.ndarray((513, 129), dtype=a.dtype, buffer=nl.shared_hbm)
    # 128 x 128 identity: iota of column minus row, compared with 0
    d = nl.ndarray((128, 128), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=d, pattern=[[1, 128]], offset=0, channel_multiplier=-1)
    eye = nl.ndarray((128, 128), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eye, data=d, op0=nl.equal, operand0=0, engine=nisa.vector_engine)
    # the 128-row tile: HBM -> SBUF over all 513 columns
    x = nl.ndarray((128, 513), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a[0:128, 0:513])
    for j in nl.affine_range(4):
        j0 = j * 128
        # block.T @ identity lands in FP32 PSUM
        t = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=t, stationary=x[0:128, j0 : j0 + 128], moving=eye[0:128, 0:128])
        # PSUM -> SBUF in the output dtype
        y = nl.ndarray((128, 128), dtype=a.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=y, src=t)
        # the block lands at out row j0, column 0
        nisa.dma_copy(dst=out[j0 : j0 + 128, 0:128], src=y)
    # the extra column on the right lands at out row 512, column 0
    t = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=t, stationary=x[0:128, 512:513], moving=eye[0:128, 0:128])
    y = nl.ndarray((1, 128), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=t)
    nisa.dma_copy(dst=out[512:513, 0:128], src=y)
    # the extra row at the bottom: HBM -> SBUF over all 513 columns
    x = nl.ndarray((1, 513), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a[128:129, 0:513])
    for j in nl.affine_range(4):
        j0 = j * 128
        # block.T @ identity lands in FP32 PSUM
        t = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=t, stationary=x[0:1, j0 : j0 + 128], moving=eye[0:1, 0:1])
        # PSUM -> SBUF in the output dtype
        y = nl.ndarray((128, 1), dtype=a.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=y, src=t)
        # the block lands at out row j0, column 128
        nisa.dma_copy(dst=out[j0 : j0 + 128, 128:129], src=y)
    # the corner element lands at out row 512, column 128
    t = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=t, stationary=x[0:1, 512:513], moving=eye[0:1, 0:1])
    y = nl.ndarray((1, 1), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=t)
    nisa.dma_copy(dst=out[512:513, 128:129], src=y)
    return out
