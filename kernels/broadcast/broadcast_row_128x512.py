# Broadcast a 1 x 512 row to 128 x 512: one SBUF tile, each filled by a zero-stride DMA read.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def broadcast_row_128x512(x):
    """out[i, :] = x[0, :] for x [1, 512]; out is [128, 512] in x.dtype."""
    out = nl.ndarray((128, 512), dtype=x.dtype, buffer=nl.shared_hbm)
    # the single row repeats over partitions by a zero-stride DMA read
    t = nl.ndarray((128, 512), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=x.ap(pattern=[[0, 128], [1, 512]], offset=0))
    # copy, then SBUF -> HBM
    y = nl.ndarray((128, 512), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=t, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out, src=y)
    return out
