# Elementwise cast of a 127 x 511 tensor: one SBUF tile short of full, on the vector engine.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def convert_127x511(a, dtype):
    """out = a cast to dtype (an nki.language dtype, e.g. nl.float32) for a [127, 511] tensor."""
    out = nl.ndarray((127, 511), dtype=dtype, buffer=nl.shared_hbm)
    # HBM -> SBUF
    x = nl.ndarray((127, 511), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a)
    # the copy casts, then SBUF -> HBM
    y = nl.ndarray((127, 511), dtype=dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out, src=y)
    return out
