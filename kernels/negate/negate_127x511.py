# Elementwise negate of a 127 x 511 tensor: one SBUF tile short of full, on the vector engine.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def negate_127x511(a):
    """out = -a for a [127, 511] tensor; out dtype a.dtype."""
    out = nl.ndarray((127, 511), dtype=a.dtype, buffer=nl.shared_hbm)
    # HBM -> SBUF
    x = nl.ndarray((127, 511), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a)
    # multiply by -1, then SBUF -> HBM
    y = nl.ndarray((127, 511), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=y, data=x, op0=nl.multiply, operand0=-1.0, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out, src=y)
    return out
