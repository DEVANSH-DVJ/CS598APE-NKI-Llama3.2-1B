# Broadcast a 256 x 1 column to 256 x 1024: four 128 x 512 tiles, zero-stride vector-engine reads.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def broadcast_col_256x1024(x):
    """out[:, j] = x[:, 0] for x [256, 1]; out is [256, 1024] in x.dtype."""
    out = nl.ndarray((256, 1024), dtype=x.dtype, buffer=nl.shared_hbm)
    for m in nl.affine_range(2):
        for n in nl.affine_range(2):
            r0, c0 = m * 128, n * 512
            # HBM -> SBUF: the column, one element per partition
            t = nl.ndarray((128, 1), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=t, src=x[r0 : r0 + 128, 0:1])
            # the single column repeats along the free axis by a zero-stride read
            y = nl.ndarray((128, 512), dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(
                dst=y, src=t.ap(pattern=[[1, 128], [0, 512]], offset=0), engine=nisa.vector_engine
            )
            # SBUF -> HBM
            nisa.dma_copy(dst=out[r0 : r0 + 128, c0 : c0 + 512], src=y)
    return out
