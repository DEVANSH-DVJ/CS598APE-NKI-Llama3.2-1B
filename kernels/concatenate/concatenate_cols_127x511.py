# Put b [127 x 256] right of a [127 x 511]: DMA in, a vector-engine copy, DMA out, per tile.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def concatenate_cols_127x511(a, b):
    """out = a beside b for a [127, 511] and b [127, 256]: [127, 767] in a.dtype."""
    out = nl.ndarray((127, 767), dtype=a.dtype, buffer=nl.shared_hbm)
    # a fills the left: HBM -> SBUF
    x = nl.ndarray((127, 511), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a)
    # copy, then SBUF -> HBM
    y = nl.ndarray((127, 511), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[0:127, 0:511], src=y)
    # b follows a, to its right: HBM -> SBUF
    x = nl.ndarray((127, 256), dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=b)
    # copy, then SBUF -> HBM
    y = nl.ndarray((127, 256), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[0:127, 511:767], src=y)
    return out
