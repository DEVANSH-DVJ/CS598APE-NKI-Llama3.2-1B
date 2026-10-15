# Stack b [64 x 511] below a [127 x 511]: DMA in, a vector-engine copy, DMA out, per tile.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def concatenate_rows_127x511(a, b):
    """out = a stacked over b for a [127, 511] and b [64, 511]: [191, 511] in a.dtype."""
    out = nl.ndarray((191, 511), dtype=a.dtype, buffer=nl.shared_hbm)
    # a fills the top: HBM -> SBUF
    x = nl.ndarray((127, 511), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a)
    # copy, then SBUF -> HBM
    y = nl.ndarray((127, 511), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[0:127, 0:511], src=y)
    # b follows a, below it: HBM -> SBUF
    x = nl.ndarray((64, 511), dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=b)
    # copy, then SBUF -> HBM
    y = nl.ndarray((64, 511), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[127:191, 0:511], src=y)
    return out
