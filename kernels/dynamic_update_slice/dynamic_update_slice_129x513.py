# KV-cache append of 129 rows of 513 by indirect DMA: one tile plus an extra row and column.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def dynamic_update_slice_129x513(cache, update, offset):
    """out = cache with rows [o, o + 129) replaced by update, o = offset[0] read at runtime.

    cache is [C, 513], update [129, 513], offset int32 [1] with 0 <= o <= C - 129.
    """
    C = cache.shape[0]
    # out starts as a copy of the cache
    out = nl.ndarray((C, 513), dtype=cache.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=cache)
    # the runtime offset, one int32 in SBUF
    off = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=off, src=offset.ap(pattern=[[1, 1], [1, 1]], offset=0))
    # the 128 x 512 tile: HBM -> SBUF
    x = nl.ndarray((128, 512), dtype=update.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=update[0:128, 0:512])
    # rows o onward: the runtime offset scales by the row stride 513
    dst = out.ap(pattern=[[513, 128], [1, 512]], offset=0, scalar_offset=off, indirect_dim=0)
    nisa.dma_copy(dst=dst, src=x)
    # the extra column on the right: rows o onward, column 512
    x = nl.ndarray((128, 1), dtype=update.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=update[0:128, 512:513])
    dst = out.ap(pattern=[[513, 128], [1, 1]], offset=512, scalar_offset=off, indirect_dim=0)
    nisa.dma_copy(dst=dst, src=x)
    # the extra row at the bottom: row o + 128
    x = nl.ndarray((1, 512), dtype=update.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=update[128:129, 0:512])
    dst = out.ap(pattern=[[513, 1], [1, 512]], offset=128 * 513, scalar_offset=off, indirect_dim=0)
    nisa.dma_copy(dst=dst, src=x)
    # the corner element: row o + 128, column 512
    x = nl.ndarray((1, 1), dtype=update.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=update[128:129, 512:513])
    dst = out.ap(
        pattern=[[513, 1], [1, 1]], offset=128 * 513 + 512, scalar_offset=off, indirect_dim=0
    )
    nisa.dma_copy(dst=dst, src=x)
    return out
