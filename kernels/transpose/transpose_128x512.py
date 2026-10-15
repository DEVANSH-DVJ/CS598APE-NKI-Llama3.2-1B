# Transpose of a 128 x 512 tensor on the tensor engine: four 128 x 128 blocks against an identity.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def transpose_128x512(a):
    """out = a.T for a [128, 512] tensor; out dtype a.dtype."""
    out = nl.ndarray((512, 128), dtype=a.dtype, buffer=nl.shared_hbm)
    # 128 x 128 identity: iota of column minus row, compared with 0
    d = nl.ndarray((128, 128), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=d, pattern=[[1, 128]], offset=0, channel_multiplier=-1)
    eye = nl.ndarray((128, 128), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eye, data=d, op0=nl.equal, operand0=0, engine=nisa.vector_engine)
    # HBM -> SBUF
    x = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a)
    for j in nl.affine_range(4):
        j0 = j * 128
        # block.T @ identity lands in FP32 PSUM
        t = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=t, stationary=x[0:128, j0 : j0 + 128], moving=eye)
        # PSUM -> SBUF in the output dtype
        y = nl.ndarray((128, 128), dtype=a.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=y, src=t)
        # block j lands at out row j0
        nisa.dma_copy(dst=out[j0 : j0 + 128, 0:128], src=y)
    return out
