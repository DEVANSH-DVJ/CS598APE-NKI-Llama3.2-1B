# Elementwise negate of a 129 x 513 tensor: one tile plus an extra row and column, vector engine.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def negate_129x513(a):
    """out = -a for a [129, 513] tensor; out dtype a.dtype."""
    out = nl.ndarray((129, 513), dtype=a.dtype, buffer=nl.shared_hbm)
    # the 128 x 512 tile: HBM -> SBUF, multiply by -1, SBUF -> HBM
    x = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a[0:128, 0:512])
    y = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=y, data=x, op0=nl.multiply, operand0=-1.0, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[0:128, 0:512], src=y)
    # the extra column on the right
    x = nl.ndarray((128, 1), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a[0:128, 512:513])
    y = nl.ndarray((128, 1), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=y, data=x, op0=nl.multiply, operand0=-1.0, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[0:128, 512:513], src=y)
    # the extra row at the bottom
    x = nl.ndarray((1, 512), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a[128:129, 0:512])
    y = nl.ndarray((1, 512), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=y, data=x, op0=nl.multiply, operand0=-1.0, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[128:129, 0:512], src=y)
    # the corner element
    x = nl.ndarray((1, 1), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a[128:129, 512:513])
    y = nl.ndarray((1, 1), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=y, data=x, op0=nl.multiply, operand0=-1.0, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[128:129, 512:513], src=y)
    return out
