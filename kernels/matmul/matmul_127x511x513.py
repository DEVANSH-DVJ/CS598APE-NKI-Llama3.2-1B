# [127, 511] @ [511, 513] on the tensor engine, accumulating over K chunks into FP32 PSUM.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def matmul_127x511x513(a, b):
    """out = a @ b for a [127, 511] and b [511, 513]; out dtype a.dtype.

    FP32 accumulation in PSUM over three 128-deep K chunks and one of 127 (tensor engine).
    """
    out = nl.ndarray((127, 513), dtype=a.dtype, buffer=nl.shared_hbm)
    # 128 x 128 identity: iota of column minus row, compared with 0
    d = nl.ndarray((128, 128), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=d, pattern=[[1, 128]], offset=0, channel_multiplier=-1)
    eye = nl.ndarray((128, 128), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eye, data=d, op0=nl.equal, operand0=0, engine=nisa.vector_engine)
    # HBM -> SBUF: all of a
    a_rows = nl.ndarray((127, 511), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=a_rows, src=a)
    # each K chunk transposed on the PE array: the stationary operands
    a_t = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
    for k in nl.affine_range(3):
        k0 = k * 128
        # chunk.T @ identity lands in FP32 PSUM
        t = nl.ndarray((128, 127), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=t, stationary=a_rows[0:127, k0 : k0 + 128], moving=eye[0:127, 0:127])
        nisa.tensor_copy(dst=a_t[0:128, k0 : k0 + 127], src=t)
    # the last K chunk, 127 deep
    t = nl.ndarray((127, 127), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=t, stationary=a_rows[0:127, 384:511], moving=eye[0:127, 0:127])
    nisa.tensor_copy(dst=a_t[0:127, 384:511], src=t)
    # the 512-column tile of b: accumulate the K chunks in PSUM
    acc = nl.ndarray((127, 512), dtype=nl.float32, buffer=nl.psum)
    for k in nl.affine_range(3):
        k0 = k * 128
        # HBM -> SBUF: the matching K chunk of b
        b_blk = nl.ndarray((128, 512), dtype=b.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=b_blk, src=b[k0 : k0 + 128, 0:512])
        nisa.nc_matmul(dst=acc, stationary=a_t[0:128, k0 : k0 + 127], moving=b_blk)
    # the last K chunk, 127 deep
    b_blk = nl.ndarray((127, 512), dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=b_blk, src=b[384:511, 0:512])
    nisa.nc_matmul(dst=acc, stationary=a_t[0:127, 384:511], moving=b_blk)
    # PSUM -> SBUF in the output dtype, then SBUF -> HBM
    y = nl.ndarray((127, 512), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=acc)
    nisa.dma_copy(dst=out[0:127, 0:512], src=y)
    # the extra column on the right: accumulate the K chunks in PSUM
    acc = nl.ndarray((127, 1), dtype=nl.float32, buffer=nl.psum)
    for k in nl.affine_range(3):
        k0 = k * 128
        # HBM -> SBUF: the matching K chunk of b
        b_blk = nl.ndarray((128, 1), dtype=b.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=b_blk, src=b[k0 : k0 + 128, 512:513])
        nisa.nc_matmul(dst=acc, stationary=a_t[0:128, k0 : k0 + 127], moving=b_blk)
    # the last K chunk, 127 deep
    b_blk = nl.ndarray((127, 1), dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=b_blk, src=b[384:511, 512:513])
    nisa.nc_matmul(dst=acc, stationary=a_t[0:127, 384:511], moving=b_blk)
    # PSUM -> SBUF in the output dtype, then SBUF -> HBM
    y = nl.ndarray((127, 1), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=acc)
    nisa.dma_copy(dst=out[0:127, 512:513], src=y)
    return out
