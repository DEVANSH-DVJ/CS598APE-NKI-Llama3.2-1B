# Broadcast a 127 x 1 column to 127 x 511: one tile short of full, a zero-stride vector-engine read.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def broadcast_col_127x511(x):
    """out[:, j] = x[:, 0] for x [127, 1]; out is [127, 511] in x.dtype."""
    out = nl.ndarray((127, 511), dtype=x.dtype, buffer=nl.shared_hbm)
    # HBM -> SBUF: the column, one element per partition
    t = nl.ndarray((127, 1), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=x)
    # the single column repeats along the free axis by a zero-stride read
    y = nl.ndarray((127, 511), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(
        dst=y, src=t.ap(pattern=[[1, 127], [0, 511]], offset=0), engine=nisa.vector_engine
    )
    # SBUF -> HBM
    nisa.dma_copy(dst=out, src=y)
    return out
