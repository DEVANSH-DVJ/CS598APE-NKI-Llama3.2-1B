# Elementwise compare of 129 x 513 tensors into a uint8 mask: one tile plus an extra row and column.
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
def compare_129x513(a, b, op):
    """out = (a <op> b) as a uint8 0/1 mask for [129, 513] tensors.

    op is one of 'eq', 'ne', 'lt', 'le', 'gt', 'ge'.
    """
    out = nl.ndarray((129, 513), dtype=nl.uint8, buffer=nl.shared_hbm)
    # the 128 x 512 tile: HBM -> SBUF, compare, SBUF -> HBM
    x = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
    y = nl.ndarray((128, 512), dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a[0:128, 0:512])
    nisa.dma_copy(dst=y, src=b[0:128, 0:512])
    z = nl.ndarray((128, 512), dtype=nl.uint8, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=z, data1=x, data2=y, op=COMPARE_OPS[op], engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[0:128, 0:512], src=z)
    # the extra column on the right
    x = nl.ndarray((128, 1), dtype=a.dtype, buffer=nl.sbuf)
    y = nl.ndarray((128, 1), dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a[0:128, 512:513])
    nisa.dma_copy(dst=y, src=b[0:128, 512:513])
    z = nl.ndarray((128, 1), dtype=nl.uint8, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=z, data1=x, data2=y, op=COMPARE_OPS[op], engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[0:128, 512:513], src=z)
    # the extra row at the bottom
    x = nl.ndarray((1, 512), dtype=a.dtype, buffer=nl.sbuf)
    y = nl.ndarray((1, 512), dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a[128:129, 0:512])
    nisa.dma_copy(dst=y, src=b[128:129, 0:512])
    z = nl.ndarray((1, 512), dtype=nl.uint8, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=z, data1=x, data2=y, op=COMPARE_OPS[op], engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[128:129, 0:512], src=z)
    # the corner element
    x = nl.ndarray((1, 1), dtype=a.dtype, buffer=nl.sbuf)
    y = nl.ndarray((1, 1), dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a[128:129, 512:513])
    nisa.dma_copy(dst=y, src=b[128:129, 512:513])
    z = nl.ndarray((1, 1), dtype=nl.uint8, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=z, data1=x, data2=y, op=COMPARE_OPS[op], engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[128:129, 512:513], src=z)
    return out
