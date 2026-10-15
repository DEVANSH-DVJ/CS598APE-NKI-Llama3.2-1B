# [129, 513] @ [513, 511] on the tensor engine, accumulating over K chunks into FP32 PSUM.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def matmul_129x513x511(a, b):
    """out = a @ b for a [129, 513] and b [513, 511]; out dtype a.dtype.

    FP32 accumulation in PSUM over four 128-deep K chunks and one of 1 (tensor engine).
    """
    out = nl.ndarray((129, 511), dtype=a.dtype, buffer=nl.shared_hbm)
    # 128 x 128 identity: iota of column minus row, compared with 0
    d = nl.ndarray((128, 128), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=d, pattern=[[1, 128]], offset=0, channel_multiplier=-1)
    eye = nl.ndarray((128, 128), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eye, data=d, op0=nl.equal, operand0=0, engine=nisa.vector_engine)
    # the 128-row tile: HBM -> SBUF over all of K
    a_rows = nl.ndarray((128, 513), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=a_rows, src=a[0:128, 0:513])
    # each K chunk transposed on the PE array: the stationary operands
    a_t = nl.ndarray((128, 640), dtype=a.dtype, buffer=nl.sbuf)
    for k in nl.affine_range(4):
        k0 = k * 128
        # chunk.T @ identity lands in FP32 PSUM
        t = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=t, stationary=a_rows[0:128, k0 : k0 + 128], moving=eye[0:128, 0:128])
        nisa.tensor_copy(dst=a_t[0:128, k0 : k0 + 128], src=t)
    # the last K chunk, 1 deep
    t = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=t, stationary=a_rows[0:128, 512:513], moving=eye[0:128, 0:128])
    nisa.tensor_copy(dst=a_t[0:1, 512:640], src=t)
    # accumulate the K chunks in PSUM
    acc = nl.ndarray((128, 511), dtype=nl.float32, buffer=nl.psum)
    for k in nl.affine_range(4):
        k0 = k * 128
        # HBM -> SBUF: the matching K chunk of b
        b_blk = nl.ndarray((128, 511), dtype=b.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=b_blk, src=b[k0 : k0 + 128, 0:511])
        nisa.nc_matmul(dst=acc, stationary=a_t[0:128, k0 : k0 + 128], moving=b_blk)
    # the last K chunk, 1 deep
    b_blk = nl.ndarray((1, 511), dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=b_blk, src=b[512:513, 0:511])
    nisa.nc_matmul(dst=acc, stationary=a_t[0:1, 512:640], moving=b_blk)
    # PSUM -> SBUF in the output dtype, then SBUF -> HBM
    y = nl.ndarray((128, 511), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=acc)
    nisa.dma_copy(dst=out[0:128, 0:511], src=y)
    # the extra row at the bottom: HBM -> SBUF over all of K
    a_rows = nl.ndarray((1, 513), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=a_rows, src=a[128:129, 0:513])
    # each K chunk transposed on the PE array: the stationary operands
    a_t = nl.ndarray((128, 640), dtype=a.dtype, buffer=nl.sbuf)
    for k in nl.affine_range(4):
        k0 = k * 128
        # chunk.T @ identity lands in FP32 PSUM
        t = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=t, stationary=a_rows[0:1, k0 : k0 + 128], moving=eye[0:1, 0:1])
        nisa.tensor_copy(dst=a_t[0:128, k0 : k0 + 1], src=t)
    # the last K chunk, 1 deep
    t = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=t, stationary=a_rows[0:1, 512:513], moving=eye[0:1, 0:1])
    nisa.tensor_copy(dst=a_t[0:1, 512:513], src=t)
    # accumulate the K chunks in PSUM
    acc = nl.ndarray((1, 511), dtype=nl.float32, buffer=nl.psum)
    for k in nl.affine_range(4):
        k0 = k * 128
        # HBM -> SBUF: the matching K chunk of b
        b_blk = nl.ndarray((128, 511), dtype=b.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=b_blk, src=b[k0 : k0 + 128, 0:511])
        nisa.nc_matmul(dst=acc, stationary=a_t[0:128, k0 : k0 + 1], moving=b_blk)
    # the last K chunk, 1 deep
    b_blk = nl.ndarray((1, 511), dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=b_blk, src=b[512:513, 0:511])
    nisa.nc_matmul(dst=acc, stationary=a_t[0:1, 512:513], moving=b_blk)
    # PSUM -> SBUF in the output dtype, then SBUF -> HBM
    y = nl.ndarray((1, 511), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=acc)
    nisa.dma_copy(dst=out[128:129, 0:511], src=y)
    return out
