# [128, 128] @ [128, 512] on the tensor engine, one tile: a first transposed against an identity.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def matmul_128x128x512(a, b):
    """out = a @ b for a [128, 128] and b [128, 512]; out dtype a.dtype, FP32 in PSUM."""
    out = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.shared_hbm)
    # 128 x 128 identity: iota of column minus row, compared with 0
    d = nl.ndarray((128, 128), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=d, pattern=[[1, 128]], offset=0, channel_multiplier=-1)
    eye = nl.ndarray((128, 128), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eye, data=d, op0=nl.equal, operand0=0, engine=nisa.vector_engine)
    # HBM -> SBUF
    a_rows = nl.ndarray((128, 128), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=a_rows, src=a)
    # a.T @ identity lands in FP32 PSUM: the stationary operand
    t = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=t, stationary=a_rows, moving=eye)
    a_t = nl.ndarray((128, 128), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=a_t, src=t)
    # HBM -> SBUF: b, the moving operand
    b_blk = nl.ndarray((128, 512), dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=b_blk, src=b)
    # a_t.T @ b = a @ b in FP32 PSUM
    acc = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=acc, stationary=a_t, moving=b_blk)
    # PSUM -> SBUF in the output dtype, then SBUF -> HBM
    y = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=acc)
    nisa.dma_copy(dst=out, src=y)
    return out
