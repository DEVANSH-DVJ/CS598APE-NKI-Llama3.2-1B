# Elementwise select of 256 x 1024 tensors by a uint8 mask: 2 x 2 tiles of 128 x 512, vector engine.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def select_256x1024(pred, on_true, on_false):
    """out = on_true where pred != 0 else on_false, all [256, 1024]; out dtype on_true.dtype.

    pred is a uint8 mask, as from compare.
    """
    out = nl.ndarray((256, 1024), dtype=on_true.dtype, buffer=nl.shared_hbm)
    for m in nl.affine_range(2):
        for n in nl.affine_range(2):
            r0, c0 = m * 128, n * 512
            # HBM -> SBUF
            mask = nl.ndarray((128, 512), dtype=pred.dtype, buffer=nl.sbuf)
            x = nl.ndarray((128, 512), dtype=on_true.dtype, buffer=nl.sbuf)
            y = nl.ndarray((128, 512), dtype=on_false.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=mask, src=pred[r0 : r0 + 128, c0 : c0 + 512])
            nisa.dma_copy(dst=x, src=on_true[r0 : r0 + 128, c0 : c0 + 512])
            nisa.dma_copy(dst=y, src=on_false[r0 : r0 + 128, c0 : c0 + 512])
            # start from on_false, then copy on_true where pred is nonzero
            z = nl.ndarray((128, 512), dtype=on_true.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=z, src=y, engine=nisa.vector_engine)
            nisa.tensor_copy_predicated(dst=z, src=x, predicate=mask)
            # SBUF -> HBM
            nisa.dma_copy(dst=out[r0 : r0 + 128, c0 : c0 + 512], src=z)
    return out
