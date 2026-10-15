# Stack b [65 x 512] below a [128 x 512]: DMA in, a vector-engine copy, DMA out, per tile.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def concatenate_rows_128x512(a, b):
    """out = a stacked over b for a [128, 512] and b [65, 512]: [193, 512] in a.dtype."""
    out = nl.ndarray((193, 512), dtype=a.dtype, buffer=nl.shared_hbm)
    # a fills the top: HBM -> SBUF
    x = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a)
    # copy, then SBUF -> HBM
    y = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[0:128, 0:512], src=y)
    # b follows a, below it: HBM -> SBUF
    x = nl.ndarray((65, 512), dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=b)
    # copy, then SBUF -> HBM
    y = nl.ndarray((65, 512), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[128:193, 0:512], src=y)
    return out
