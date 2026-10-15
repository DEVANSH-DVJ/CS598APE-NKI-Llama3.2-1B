# Slice a[3:126, 5:505] of a 128 x 512 tensor: one SBUF tile, DMA in, a vector-engine copy, DMA out.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def static_slice_128x512(a):
    """out = a[3:126, 5:505] for a [128, 512] tensor, a [123, 500] slice; out dtype a.dtype."""
    out = nl.ndarray((123, 500), dtype=a.dtype, buffer=nl.shared_hbm)
    # HBM -> SBUF
    x = nl.ndarray((123, 500), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a[3:126, 5:505])
    # copy, then SBUF -> HBM
    y = nl.ndarray((123, 500), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out, src=y)
    return out
