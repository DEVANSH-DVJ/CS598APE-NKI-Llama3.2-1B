# Tiled matrix multiplication: 128 x 128 x 512 tiles, FP32 accumulation in PSUM over K.
import nki
import nki.isa as nisa
import nki.language as nl

TM, TK, TN = 128, 128, 512


@nki.jit
def matmul_tiled(lhs_t, rhs):
    """out = lhs_t.T @ rhs for lhs_t [K, M] and rhs [K, N] (tensor engine); out dtype lhs_t.dtype.

    M and K are multiples of 128, N of 512.
    """
    K, M = lhs_t.shape
    N = rhs.shape[1]
    out = nl.ndarray((M, N), dtype=lhs_t.dtype, buffer=nl.shared_hbm)
    for m in nl.affine_range(M // TM):
        for n in nl.affine_range(N // TN):
            # accumulate the K chunks in PSUM
            acc = nl.ndarray((TM, TN), dtype=nl.float32, buffer=nl.psum)
            for k in nl.affine_range(K // TK):
                lhs_tile = nl.ndarray((TK, TM), dtype=lhs_t.dtype, buffer=nl.sbuf)
                rhs_tile = nl.ndarray((TK, TN), dtype=rhs.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=lhs_tile, src=lhs_t[k * TK : (k + 1) * TK, m * TM : (m + 1) * TM])
                nisa.dma_copy(dst=rhs_tile, src=rhs[k * TK : (k + 1) * TK, n * TN : (n + 1) * TN])
                nisa.nc_matmul(dst=acc, stationary=lhs_tile, moving=rhs_tile)
            res = nl.ndarray((TM, TN), dtype=out.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=res, src=acc)
            nisa.dma_copy(dst=out[m * TM : (m + 1) * TM, n * TN : (n + 1) * TN], src=res)
    return out
