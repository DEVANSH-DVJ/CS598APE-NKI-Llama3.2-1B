# Elementwise compare of 127 x 511 tensors to a uint8 mask: one tile short of full, vector engine.
import nki
import nki.isa as nisa
import nki.language as nl

COMPARE_OPS = {
    'eq': nl.equal,
    'ne': nl.not_equal,
    'lt': nl.less,
    'le': nl.less_equal,
    'gt': nl.greater,
    'ge': nl.greater_equal,
}


@nki.jit
def compare_127x511(a, b, op):
    """out = (a <op> b) as a uint8 0/1 mask for [127, 511] tensors.

    op is one of 'eq', 'ne', 'lt', 'le', 'gt', 'ge'.
    """
    out = nl.ndarray((127, 511), dtype=nl.uint8, buffer=nl.shared_hbm)
    # HBM -> SBUF
    x = nl.ndarray((127, 511), dtype=a.dtype, buffer=nl.sbuf)
    y = nl.ndarray((127, 511), dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a)
    nisa.dma_copy(dst=y, src=b)
    # compare, then SBUF -> HBM
    z = nl.ndarray((127, 511), dtype=nl.uint8, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=z, data1=x, data2=y, op=COMPARE_OPS[op], engine=nisa.vector_engine)
    nisa.dma_copy(dst=out, src=z)
    return out
