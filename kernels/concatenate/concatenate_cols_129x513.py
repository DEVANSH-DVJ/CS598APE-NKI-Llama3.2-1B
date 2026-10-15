# Put b [129 x 257] right of a [129 x 513]: DMA in, a vector-engine copy, DMA out, per tile.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def concatenate_cols_129x513(a, b):
    """out = a beside b for a [129, 513] and b [129, 257]: [129, 770] in a.dtype."""
    out = nl.ndarray((129, 770), dtype=a.dtype, buffer=nl.shared_hbm)
    # a fills the left
    # the 128 x 512 tile: HBM -> SBUF, copy, SBUF -> HBM
    x = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a[0:128, 0:512])
    y = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[0:128, 0:512], src=y)
    # the extra column on the right
    x = nl.ndarray((128, 1), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a[0:128, 512:513])
    y = nl.ndarray((128, 1), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[0:128, 512:513], src=y)
    # the extra row at the bottom
    x = nl.ndarray((1, 512), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a[128:129, 0:512])
    y = nl.ndarray((1, 512), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[128:129, 0:512], src=y)
    # the corner element
    x = nl.ndarray((1, 1), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a[128:129, 512:513])
    y = nl.ndarray((1, 1), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[128:129, 512:513], src=y)
    # b follows a to its right: the 128 x 257 tile of b
    x = nl.ndarray((128, 257), dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=b[0:128, 0:257])
    y = nl.ndarray((128, 257), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[0:128, 513:770], src=y)
    # the extra row of b
    x = nl.ndarray((1, 257), dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=b[128:129, 0:257])
    y = nl.ndarray((1, 257), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[128:129, 513:770], src=y)
    return out
