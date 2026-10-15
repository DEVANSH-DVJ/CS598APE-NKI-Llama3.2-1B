# Row maxima of a 129 x 513 tensor: one tile plus an extra row and column, vector engine.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def reduce_max_129x513(a):
    """out[i, 0] = max_j a[i, j] for a [129, 513] tensor; out is [129, 1] in a.dtype."""
    out = nl.ndarray((129, 1), dtype=a.dtype, buffer=nl.shared_hbm)
    # rows 0:128, one FP32 partial per row per column tile
    partials = nl.ndarray((128, 2), dtype=nl.float32, buffer=nl.sbuf)
    # HBM -> SBUF: the 128 x 512 tile and the extra column on the right
    x0 = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
    x1 = nl.ndarray((128, 1), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x0, src=a[0:128, 0:512])
    nisa.dma_copy(dst=x1, src=a[0:128, 512:513])
    # max each along its columns
    nisa.tensor_reduce(dst=partials[0:128, 0:1], op=nl.maximum, data=x0, axis=1, keepdims=True)
    nisa.tensor_reduce(dst=partials[0:128, 1:2], op=nl.maximum, data=x1, axis=1, keepdims=True)
    # max the partials, then SBUF -> HBM
    total = nl.ndarray((128, 1), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=total, op=nl.maximum, data=partials, axis=1, keepdims=True)
    nisa.dma_copy(dst=out[0:128, 0:1], src=total)
    # rows 128:129, one FP32 partial per row per column tile
    partials = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
    # HBM -> SBUF: the extra row at the bottom and the corner element
    x0 = nl.ndarray((1, 512), dtype=a.dtype, buffer=nl.sbuf)
    x1 = nl.ndarray((1, 1), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x0, src=a[128:129, 0:512])
    nisa.dma_copy(dst=x1, src=a[128:129, 512:513])
    # max each along its columns
    nisa.tensor_reduce(dst=partials[0:1, 0:1], op=nl.maximum, data=x0, axis=1, keepdims=True)
    nisa.tensor_reduce(dst=partials[0:1, 1:2], op=nl.maximum, data=x1, axis=1, keepdims=True)
    # max the partials, then SBUF -> HBM
    total = nl.ndarray((1, 1), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=total, op=nl.maximum, data=partials, axis=1, keepdims=True)
    nisa.dma_copy(dst=out[128:129, 0:1], src=total)
    return out
