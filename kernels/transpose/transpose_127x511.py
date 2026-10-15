# Transpose of a 127 x 511 tensor on the tensor engine: blocks times an identity into FP32 PSUM.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def transpose_127x511(a):
    """out = a.T for a [127, 511] tensor; out dtype a.dtype."""
    out = nl.ndarray((511, 127), dtype=a.dtype, buffer=nl.shared_hbm)
    # 128 x 128 identity: iota of column minus row, compared with 0
    d = nl.ndarray((128, 128), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=d, pattern=[[1, 128]], offset=0, channel_multiplier=-1)
    eye = nl.ndarray((128, 128), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eye, data=d, op0=nl.equal, operand0=0, engine=nisa.vector_engine)
    # HBM -> SBUF
    x = nl.ndarray((127, 511), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a)
    for j in nl.affine_range(3):
        j0 = j * 128
        # block.T @ identity lands in FP32 PSUM
        t = nl.ndarray((128, 127), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=t, stationary=x[0:127, j0 : j0 + 128], moving=eye[0:127, 0:127])
        # PSUM -> SBUF in the output dtype
        y = nl.ndarray((128, 127), dtype=a.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=y, src=t)
        # the block lands at out row j0
        nisa.dma_copy(dst=out[j0 : j0 + 128, 0:127], src=y)
    # the last 127-column block lands at out row 384
    t = nl.ndarray((127, 127), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=t, stationary=x[0:127, 384:511], moving=eye[0:127, 0:127])
    y = nl.ndarray((127, 127), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=t)
    nisa.dma_copy(dst=out[384:511, 0:127], src=y)
    return out
