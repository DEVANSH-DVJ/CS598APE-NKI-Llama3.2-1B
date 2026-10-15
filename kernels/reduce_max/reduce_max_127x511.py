# Row maxima of a 127 x 511 tensor: one SBUF tile short of full, on the vector engine.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def reduce_max_127x511(a):
    """out[i, 0] = max_j a[i, j] for a [127, 511] tensor; out is [127, 1] in a.dtype."""
    out = nl.ndarray((127, 1), dtype=a.dtype, buffer=nl.shared_hbm)
    # HBM -> SBUF
    x = nl.ndarray((127, 511), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a)
    # max along the columns, then SBUF -> HBM
    total = nl.ndarray((127, 1), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=total, op=nl.maximum, data=x, axis=1, keepdims=True)
    nisa.dma_copy(dst=out, src=total)
    return out
