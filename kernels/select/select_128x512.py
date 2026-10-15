# Elementwise select of 128 x 512 tensors by a uint8 mask: one SBUF tile, on the vector engine.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def select_128x512(pred, on_true, on_false):
    """out = on_true where pred != 0 else on_false, all [128, 512]; out dtype on_true.dtype.

    pred is a uint8 mask, as from compare.
    """
    out = nl.ndarray((128, 512), dtype=on_true.dtype, buffer=nl.shared_hbm)
    # HBM -> SBUF
    mask = nl.ndarray((128, 512), dtype=pred.dtype, buffer=nl.sbuf)
    x = nl.ndarray((128, 512), dtype=on_true.dtype, buffer=nl.sbuf)
    y = nl.ndarray((128, 512), dtype=on_false.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=mask, src=pred)
    nisa.dma_copy(dst=x, src=on_true)
    nisa.dma_copy(dst=y, src=on_false)
    # start from on_false, then copy on_true where pred is nonzero
    z = nl.ndarray((128, 512), dtype=on_true.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=z, src=y, engine=nisa.vector_engine)
    nisa.tensor_copy_predicated(dst=z, src=x, predicate=mask)
    # SBUF -> HBM
    nisa.dma_copy(dst=out, src=z)
    return out
