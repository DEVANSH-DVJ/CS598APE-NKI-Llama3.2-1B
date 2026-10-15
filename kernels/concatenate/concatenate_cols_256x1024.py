# Put b [256 x 513] right of a [256 x 1024]: DMA in, a vector-engine copy, DMA out, per tile.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def concatenate_cols_256x1024(a, b):
    """out = a beside b for a [256, 1024] and b [256, 513]: [256, 1537] in a.dtype."""
    out = nl.ndarray((256, 1537), dtype=a.dtype, buffer=nl.shared_hbm)
    # a fills the left
    for m in nl.affine_range(2):
        for n in nl.affine_range(2):
            r0, c0 = m * 128, n * 512
            # HBM -> SBUF
            x = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=a[r0 : r0 + 128, c0 : c0 + 512])
            # copy, then SBUF -> HBM
            y = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
            nisa.dma_copy(dst=out[r0 : r0 + 128, c0 : c0 + 512], src=y)
    # b follows a to its right: the two 128 x 512 tiles of b
    for m in nl.affine_range(2):
        r0 = m * 128
        # HBM -> SBUF
        x = nl.ndarray((128, 512), dtype=b.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=x, src=b[r0 : r0 + 128, 0:512])
        # copy, then SBUF -> HBM
        y = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
        nisa.dma_copy(dst=out[r0 : r0 + 128, 1024:1536], src=y)
    # the extra column of b, rows 0:128
    x = nl.ndarray((128, 1), dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=b[0:128, 512:513])
    y = nl.ndarray((128, 1), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[0:128, 1536:1537], src=y)
    # the extra column of b, rows 128:256
    x = nl.ndarray((128, 1), dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=b[128:256, 512:513])
    y = nl.ndarray((128, 1), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[128:256, 1536:1537], src=y)
    return out
