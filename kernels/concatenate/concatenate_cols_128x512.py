# Put b [128 x 257] right of a [128 x 512]: DMA in, a vector-engine copy, DMA out, per tile.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def concatenate_cols_128x512(a, b):
    """out = a beside b for a [128, 512] and b [128, 257]: [128, 769] in a.dtype."""
    out = nl.ndarray((128, 769), dtype=a.dtype, buffer=nl.shared_hbm)
    # a fills the left: HBM -> SBUF
    x = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a)
    # copy, then SBUF -> HBM
    y = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[0:128, 0:512], src=y)
    # b follows a, to its right: HBM -> SBUF
    x = nl.ndarray((128, 257), dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=b)
    # copy, then SBUF -> HBM
    y = nl.ndarray((128, 257), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[0:128, 512:769], src=y)
    return out
