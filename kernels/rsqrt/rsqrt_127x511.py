# Elementwise rsqrt of a 127 x 511 tensor: one SBUF tile short of full, on the scalar engine.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def rsqrt_127x511(a):
    """out = 1 / sqrt(a) for a [127, 511] tensor with a > 0; out dtype a.dtype."""
    out = nl.ndarray((127, 511), dtype=a.dtype, buffer=nl.shared_hbm)
    # HBM -> SBUF
    x = nl.ndarray((127, 511), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a)
    # rsqrt, then SBUF -> HBM
    y = nl.ndarray((127, 511), dtype=a.dtype, buffer=nl.sbuf)
    nisa.activation(dst=y, op=nl.rsqrt, data=x)
    nisa.dma_copy(dst=out, src=y)
    return out
