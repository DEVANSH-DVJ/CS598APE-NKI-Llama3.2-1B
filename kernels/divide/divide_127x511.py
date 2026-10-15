# Elementwise divide of two 127 x 511 tensors: one SBUF tile short of full, on the vector engine.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def divide_127x511(a, b):
    """out = a / b for [127, 511] tensors; out dtype a.dtype."""
    out = nl.ndarray((127, 511), dtype=a.dtype, buffer=nl.shared_hbm)
    # HBM -> SBUF
    x = nl.ndarray((127, 511), dtype=a.dtype, buffer=nl.sbuf)
    y = nl.ndarray((127, 511), dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a)
    nisa.dma_copy(dst=y, src=b)
    # the vector ALU has no divide: 1 / y in FP32, then x * (1 / y)
    r = nl.ndarray((127, 511), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=r, data=y)
    z = nl.ndarray((127, 511), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=z, data1=x, data2=r, op=nl.multiply, engine=nisa.vector_engine)
    # SBUF -> HBM
    nisa.dma_copy(dst=out, src=z)
    return out
