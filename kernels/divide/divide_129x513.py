# Elementwise divide of two 129 x 513 tensors: one tile plus an extra row and column, vector engine.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def divide_129x513(a, b):
    """out = a / b for [129, 513] tensors; out dtype a.dtype."""
    out = nl.ndarray((129, 513), dtype=a.dtype, buffer=nl.shared_hbm)
    # the 128 x 512 tile: HBM -> SBUF, divide, SBUF -> HBM
    x = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
    y = nl.ndarray((128, 512), dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a[0:128, 0:512])
    nisa.dma_copy(dst=y, src=b[0:128, 0:512])
    # the vector ALU has no divide: 1 / y in FP32, then x * (1 / y)
    r = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=r, data=y)
    z = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=z, data1=x, data2=r, op=nl.multiply, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[0:128, 0:512], src=z)
    # the extra column on the right
    x = nl.ndarray((128, 1), dtype=a.dtype, buffer=nl.sbuf)
    y = nl.ndarray((128, 1), dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a[0:128, 512:513])
    nisa.dma_copy(dst=y, src=b[0:128, 512:513])
    r = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=r, data=y)
    z = nl.ndarray((128, 1), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=z, data1=x, data2=r, op=nl.multiply, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[0:128, 512:513], src=z)
    # the extra row at the bottom
    x = nl.ndarray((1, 512), dtype=a.dtype, buffer=nl.sbuf)
    y = nl.ndarray((1, 512), dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a[128:129, 0:512])
    nisa.dma_copy(dst=y, src=b[128:129, 0:512])
    r = nl.ndarray((1, 512), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=r, data=y)
    z = nl.ndarray((1, 512), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=z, data1=x, data2=r, op=nl.multiply, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[128:129, 0:512], src=z)
    # the corner element
    x = nl.ndarray((1, 1), dtype=a.dtype, buffer=nl.sbuf)
    y = nl.ndarray((1, 1), dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a[128:129, 512:513])
    nisa.dma_copy(dst=y, src=b[128:129, 512:513])
    r = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=r, data=y)
    z = nl.ndarray((1, 1), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=z, data1=x, data2=r, op=nl.multiply, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[128:129, 512:513], src=z)
    return out
