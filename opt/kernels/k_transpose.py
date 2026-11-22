# K [N, S, D] -> [N, D, S] on the tensor engine, for writing prefill K into a transposed cache.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def k_transpose(k):
    N, S, D = k.shape
    out = nl.ndarray((N, D, S), dtype=k.dtype, buffer=nl.shared_hbm)
    d = nl.ndarray((128, 128), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=d, pattern=[[1, 128]], offset=0, channel_multiplier=-1)
    eye = nl.ndarray((128, 128), dtype=k.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eye, data=d, op0=nl.equal, operand0=0, engine=nisa.vector_engine)
    for n in nl.static_range(N):
        row = nl.ndarray((D, S), dtype=k.dtype, buffer=nl.sbuf)
        for j in nl.affine_range(S // 128):
            t = nl.ndarray((128, D), dtype=k.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=t, src=k[n, j * 128 : (j + 1) * 128, :], dge_mode=nisa.dge_mode.none)
            p = nl.ndarray((D, 128), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=p, stationary=t, moving=eye)
            nisa.tensor_copy(dst=row[:, j * 128 : (j + 1) * 128], src=p)
        nisa.dma_copy(dst=out[n], src=row)
    return out
