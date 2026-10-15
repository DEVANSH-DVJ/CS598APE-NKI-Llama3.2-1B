# Elementwise select of 127 x 511 tensors by a uint8 mask: one tile short of full, vector engine.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def select_127x511(pred, on_true, on_false):
    """out = on_true where pred != 0 else on_false, all [127, 511]; out dtype on_true.dtype.

    pred is a uint8 mask, as from compare.
    """
    out = nl.ndarray((127, 511), dtype=on_true.dtype, buffer=nl.shared_hbm)
    # HBM -> SBUF
    mask = nl.ndarray((127, 511), dtype=pred.dtype, buffer=nl.sbuf)
    x = nl.ndarray((127, 511), dtype=on_true.dtype, buffer=nl.sbuf)
    y = nl.ndarray((127, 511), dtype=on_false.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=mask, src=pred)
    nisa.dma_copy(dst=x, src=on_true)
    nisa.dma_copy(dst=y, src=on_false)
    # start from on_false, then copy on_true where pred is nonzero
    z = nl.ndarray((127, 511), dtype=on_true.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=z, src=y, engine=nisa.vector_engine)
    nisa.tensor_copy_predicated(dst=z, src=x, predicate=mask)
    # SBUF -> HBM
    nisa.dma_copy(dst=out, src=z)
    return out
