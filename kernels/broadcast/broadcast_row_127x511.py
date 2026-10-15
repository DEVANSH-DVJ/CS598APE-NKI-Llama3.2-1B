# Broadcast a 1 x 511 row to 127 x 511: one SBUF tile short of full, a zero-stride DMA read.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def broadcast_row_127x511(x):
    """out[i, :] = x[0, :] for x [1, 511]; out is [127, 511] in x.dtype."""
    out = nl.ndarray((127, 511), dtype=x.dtype, buffer=nl.shared_hbm)
    # the single row repeats over partitions by a zero-stride DMA read
    t = nl.ndarray((127, 511), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=x.ap(pattern=[[0, 127], [1, 511]], offset=0))
    # copy, then SBUF -> HBM
    y = nl.ndarray((127, 511), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=t, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out, src=y)
    return out
