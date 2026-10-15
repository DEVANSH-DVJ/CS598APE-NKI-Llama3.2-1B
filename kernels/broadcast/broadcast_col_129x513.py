# Broadcast a 129 x 1 column to 129 x 513 by zero-stride copy: a tile plus an extra row and column.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def broadcast_col_129x513(x):
    """out[:, j] = x[:, 0] for x [129, 1]; out is [129, 513] in x.dtype."""
    out = nl.ndarray((129, 513), dtype=x.dtype, buffer=nl.shared_hbm)
    # the 128 x 512 tile: HBM -> SBUF, the column, one element per partition
    t = nl.ndarray((128, 1), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=x[0:128, 0:1])
    # the single column repeats along the free axis by a zero-stride read
    y = nl.ndarray((128, 512), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(
        dst=y, src=t.ap(pattern=[[1, 128], [0, 512]], offset=0), engine=nisa.vector_engine
    )
    # SBUF -> HBM
    nisa.dma_copy(dst=out[0:128, 0:512], src=y)
    # the extra column on the right
    t = nl.ndarray((128, 1), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=x[0:128, 0:1])
    y = nl.ndarray((128, 1), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(
        dst=y, src=t.ap(pattern=[[1, 128], [0, 1]], offset=0), engine=nisa.vector_engine
    )
    nisa.dma_copy(dst=out[0:128, 512:513], src=y)
    # the extra row at the bottom
    t = nl.ndarray((1, 1), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=x[128:129, 0:1])
    y = nl.ndarray((1, 512), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(
        dst=y, src=t.ap(pattern=[[1, 1], [0, 512]], offset=0), engine=nisa.vector_engine
    )
    nisa.dma_copy(dst=out[128:129, 0:512], src=y)
    # the corner element
    t = nl.ndarray((1, 1), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=x[128:129, 0:1])
    y = nl.ndarray((1, 1), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=t.ap(pattern=[[1, 1], [0, 1]], offset=0), engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[128:129, 512:513], src=y)
    return out
