# Stack b [129 x 1024] below a [256 x 1024]: DMA in, a vector-engine copy, DMA out, per tile.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def concatenate_rows_256x1024(a, b):
    """out = a stacked over b for a [256, 1024] and b [129, 1024]: [385, 1024] in a.dtype."""
    out = nl.ndarray((385, 1024), dtype=a.dtype, buffer=nl.shared_hbm)
    # a fills the top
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
    # b follows a below it: the two 128 x 512 tiles of b
    for n in nl.affine_range(2):
        c0 = n * 512
        # HBM -> SBUF
        x = nl.ndarray((128, 512), dtype=b.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=x, src=b[0:128, c0 : c0 + 512])
        # copy, then SBUF -> HBM
        y = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
        nisa.dma_copy(dst=out[256:384, c0 : c0 + 512], src=y)
    # the extra row of b, columns 0:512
    x = nl.ndarray((1, 512), dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=b[128:129, 0:512])
    y = nl.ndarray((1, 512), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[384:385, 0:512], src=y)
    # the extra row of b, columns 512:1024
    x = nl.ndarray((1, 512), dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=b[128:129, 512:1024])
    y = nl.ndarray((1, 512), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[384:385, 512:1024], src=y)
    return out
