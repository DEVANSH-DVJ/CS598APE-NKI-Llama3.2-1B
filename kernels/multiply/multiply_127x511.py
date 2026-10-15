# Elementwise multiply of two 127 x 511 tensors: one SBUF tile short of full, on the vector engine.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def multiply_127x511(a, b):
    """out = a * b for [127, 511] tensors; out dtype a.dtype."""
    out = nl.ndarray((127, 511), dtype=a.dtype, buffer=nl.shared_hbm)
    # HBM -> SBUF
    x = nl.ndarray((127, 511), dtype=a.dtype, buffer=nl.sbuf)
    y = nl.ndarray((127, 511), dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a)
    nisa.dma_copy(dst=y, src=b)
    # multiply, then SBUF -> HBM
    z = nl.ndarray((127, 511), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=z, data1=x, data2=y, op=nl.multiply, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out, src=z)
    return out
