# Row maxima of a 128 x 512 tensor: one SBUF tile, on the vector engine.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def reduce_max_128x512(a):
    """out[i, 0] = max_j a[i, j] for a [128, 512] tensor; out is [128, 1] in a.dtype."""
    out = nl.ndarray((128, 1), dtype=a.dtype, buffer=nl.shared_hbm)
    # HBM -> SBUF
    x = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a)
    # max along the columns, then SBUF -> HBM
    total = nl.ndarray((128, 1), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=total, op=nl.maximum, data=x, axis=1, keepdims=True)
    nisa.dma_copy(dst=out, src=total)
    return out
