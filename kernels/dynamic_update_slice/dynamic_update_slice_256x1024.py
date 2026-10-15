# KV-cache append of 256 rows of 1024 by indirect DMA at a runtime row offset: four 128 x 512 tiles.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def dynamic_update_slice_256x1024(cache, update, offset):
    """out = cache with rows [o, o + 256) replaced by update, o = offset[0] read at runtime.

    cache is [C, 1024], update [256, 1024], offset int32 [1] with 0 <= o <= C - 256.
    """
    C = cache.shape[0]
    # out starts as a copy of the cache
    out = nl.ndarray((C, 1024), dtype=cache.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=cache)
    # the runtime offset, one int32 in SBUF
    off = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=off, src=offset.ap(pattern=[[1, 1], [1, 1]], offset=0))
    for m in nl.affine_range(2):
        for n in nl.affine_range(2):
            r0, c0 = m * 128, n * 512
            # HBM -> SBUF
            x = nl.ndarray((128, 512), dtype=update.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=update[r0 : r0 + 128, c0 : c0 + 512])
            # rows o + r0 onward of out: the runtime offset scales by the row stride 1024
            dst = out.ap(
                pattern=[[1024, 128], [1, 512]],
                offset=r0 * 1024 + c0,
                scalar_offset=off,
                indirect_dim=0,
            )
            nisa.dma_copy(dst=dst, src=x)
    return out
