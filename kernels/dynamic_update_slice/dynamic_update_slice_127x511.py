# KV-cache append of 127 rows of 511 by indirect DMA: copy the cache, write at a runtime row offset.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def dynamic_update_slice_127x511(cache, update, offset):
    """out = cache with rows [o, o + 127) replaced by update, o = offset[0] read at runtime.

    cache is [C, 511], update [127, 511], offset int32 [1] with 0 <= o <= C - 127.
    """
    C = cache.shape[0]
    # out starts as a copy of the cache
    out = nl.ndarray((C, 511), dtype=cache.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=cache)
    # the runtime offset, one int32 in SBUF
    off = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=off, src=offset.ap(pattern=[[1, 1], [1, 1]], offset=0))
    # HBM -> SBUF
    x = nl.ndarray((127, 511), dtype=update.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=update)
    # rows o onward of out: the runtime offset scales by the row stride 511
    dst = out.ap(pattern=[[511, 127], [1, 511]], offset=0, scalar_offset=off, indirect_dim=0)
    nisa.dma_copy(dst=dst, src=x)
    return out
