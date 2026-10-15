# Elementwise select of 129 x 513 tensors by a uint8 mask: one tile plus an extra row and column.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def select_129x513(pred, on_true, on_false):
    """out = on_true where pred != 0 else on_false, all [129, 513]; out dtype on_true.dtype.

    pred is a uint8 mask, as from compare.
    """
    out = nl.ndarray((129, 513), dtype=on_true.dtype, buffer=nl.shared_hbm)
    # the 128 x 512 tile: HBM -> SBUF, select, SBUF -> HBM
    mask = nl.ndarray((128, 512), dtype=pred.dtype, buffer=nl.sbuf)
    x = nl.ndarray((128, 512), dtype=on_true.dtype, buffer=nl.sbuf)
    y = nl.ndarray((128, 512), dtype=on_false.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=mask, src=pred[0:128, 0:512])
    nisa.dma_copy(dst=x, src=on_true[0:128, 0:512])
    nisa.dma_copy(dst=y, src=on_false[0:128, 0:512])
    # start from on_false, then copy on_true where pred is nonzero
    z = nl.ndarray((128, 512), dtype=on_true.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=z, src=y, engine=nisa.vector_engine)
    nisa.tensor_copy_predicated(dst=z, src=x, predicate=mask)
    nisa.dma_copy(dst=out[0:128, 0:512], src=z)
    # the extra column on the right
    mask = nl.ndarray((128, 1), dtype=pred.dtype, buffer=nl.sbuf)
    x = nl.ndarray((128, 1), dtype=on_true.dtype, buffer=nl.sbuf)
    y = nl.ndarray((128, 1), dtype=on_false.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=mask, src=pred[0:128, 512:513])
    nisa.dma_copy(dst=x, src=on_true[0:128, 512:513])
    nisa.dma_copy(dst=y, src=on_false[0:128, 512:513])
    z = nl.ndarray((128, 1), dtype=on_true.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=z, src=y, engine=nisa.vector_engine)
    nisa.tensor_copy_predicated(dst=z, src=x, predicate=mask)
    nisa.dma_copy(dst=out[0:128, 512:513], src=z)
    # the extra row at the bottom
    mask = nl.ndarray((1, 512), dtype=pred.dtype, buffer=nl.sbuf)
    x = nl.ndarray((1, 512), dtype=on_true.dtype, buffer=nl.sbuf)
    y = nl.ndarray((1, 512), dtype=on_false.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=mask, src=pred[128:129, 0:512])
    nisa.dma_copy(dst=x, src=on_true[128:129, 0:512])
    nisa.dma_copy(dst=y, src=on_false[128:129, 0:512])
    z = nl.ndarray((1, 512), dtype=on_true.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=z, src=y, engine=nisa.vector_engine)
    nisa.tensor_copy_predicated(dst=z, src=x, predicate=mask)
    nisa.dma_copy(dst=out[128:129, 0:512], src=z)
    # the corner element
    mask = nl.ndarray((1, 1), dtype=pred.dtype, buffer=nl.sbuf)
    x = nl.ndarray((1, 1), dtype=on_true.dtype, buffer=nl.sbuf)
    y = nl.ndarray((1, 1), dtype=on_false.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=mask, src=pred[128:129, 512:513])
    nisa.dma_copy(dst=x, src=on_true[128:129, 512:513])
    nisa.dma_copy(dst=y, src=on_false[128:129, 512:513])
    z = nl.ndarray((1, 1), dtype=on_true.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=z, src=y, engine=nisa.vector_engine)
    nisa.tensor_copy_predicated(dst=z, src=x, predicate=mask)
    nisa.dma_copy(dst=out[128:129, 512:513], src=z)
    return out
