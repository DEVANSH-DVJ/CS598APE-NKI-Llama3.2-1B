# Slice a[3:125, 5:504] of a 127 x 511 tensor: one SBUF tile, DMA in, a vector-engine copy, DMA out.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def static_slice_127x511(a):
    """out = a[3:125, 5:504] for a [127, 511] tensor, a [122, 499] slice; out dtype a.dtype."""
    out = nl.ndarray((122, 499), dtype=a.dtype, buffer=nl.shared_hbm)
    # HBM -> SBUF
    x = nl.ndarray((122, 499), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a[3:125, 5:504])
    # copy, then SBUF -> HBM
    y = nl.ndarray((122, 499), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out, src=y)
    return out
