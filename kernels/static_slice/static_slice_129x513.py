# Slice a[3:127, 5:506] of a 129 x 513 tensor: one SBUF tile, DMA in, a vector-engine copy, DMA out.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def static_slice_129x513(a):
    """out = a[3:127, 5:506] for a [129, 513] tensor, a [124, 501] slice; out dtype a.dtype."""
    out = nl.ndarray((124, 501), dtype=a.dtype, buffer=nl.shared_hbm)
    # HBM -> SBUF
    x = nl.ndarray((124, 501), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a[3:127, 5:506])
    # copy, then SBUF -> HBM
    y = nl.ndarray((124, 501), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out, src=y)
    return out
