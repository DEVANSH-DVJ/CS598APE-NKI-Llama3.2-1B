# Broadcast a 1 x 513 row to 129 x 513 by zero-stride DMA: one tile plus an extra row and column.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def broadcast_row_129x513(x):
    """out[i, :] = x[0, :] for x [1, 513]; out is [129, 513] in x.dtype."""
    out = nl.ndarray((129, 513), dtype=x.dtype, buffer=nl.shared_hbm)
    # the 128 x 512 tile: a zero-stride DMA read repeats the row over partitions
    t = nl.ndarray((128, 512), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=x.ap(pattern=[[0, 128], [1, 512]], offset=0))
    # copy, then SBUF -> HBM
    y = nl.ndarray((128, 512), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=t, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[0:128, 0:512], src=y)
    # the extra column on the right
    t = nl.ndarray((128, 1), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=x.ap(pattern=[[0, 128], [1, 1]], offset=512))
    y = nl.ndarray((128, 1), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=t, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[0:128, 512:513], src=y)
    # the extra row at the bottom
    t = nl.ndarray((1, 512), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=x.ap(pattern=[[0, 1], [1, 512]], offset=0))
    y = nl.ndarray((1, 512), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=t, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[128:129, 0:512], src=y)
    # the corner element
    t = nl.ndarray((1, 1), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=x.ap(pattern=[[0, 1], [1, 1]], offset=512))
    y = nl.ndarray((1, 1), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=t, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[128:129, 512:513], src=y)
    return out
