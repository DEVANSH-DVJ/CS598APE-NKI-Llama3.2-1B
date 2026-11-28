# Indexed reads and writes by indirect DMA, tiled with cut edges.
import nki
import nki.isa as nisa
import nki.language as nl

P, F = 128, 512  # tile partitions and free-axis elements


@nki.jit
def gather(table, ids):
    """out[t, :] = table[ids[t], :] for a [V, D] table and int32 ids [T] in [0, V)."""
    T = ids.shape[0]
    D = table.shape[1]
    out = nl.ndarray((T, D), dtype=table.dtype, buffer=nl.shared_hbm)
    for m in nl.affine_range((T + P - 1) // P):
        r0 = m * P
        rows = min(P, T - r0)
        # ids[r0:r0 + rows], one per partition
        idx = nl.ndarray((rows, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=idx, src=ids.ap(pattern=[[1, rows], [1, 1]], offset=r0))
        for n in nl.affine_range((D + F - 1) // F):
            c0 = n * F
            cols = min(F, D - c0)
            # partition i reads row idx[i], columns c0:c0 + cols
            src = table.ap(
                pattern=[[D, rows], [1, cols]], offset=c0, vector_offset=idx, indirect_dim=0
            )
            x = nl.ndarray((rows, cols), dtype=table.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=src)
            # SBUF -> HBM
            nisa.dma_copy(dst=out[r0 : r0 + rows, c0 : c0 + cols], src=x)
    return out


@nki.jit
def dynamic_update_slice(cache, update, offset):
    """out = cache with rows [o, o + T) replaced by update [T, N], o = offset[0] read at runtime.

    cache is [C, N], offset int32 [1] with 0 <= o <= C - T.
    """
    C, N = cache.shape
    T = update.shape[0]
    # out starts as a copy of the cache
    out = nl.ndarray((C, N), dtype=cache.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=cache)
    # the runtime offset, one int32 in SBUF
    off = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=off, src=offset.ap(pattern=[[1, 1], [1, 1]], offset=0))
    for m in nl.affine_range((T + P - 1) // P):
        r0 = m * P
        rows = min(P, T - r0)
        for n in nl.affine_range((N + F - 1) // F):
            c0 = n * F
            cols = min(F, N - c0)
            # HBM -> SBUF
            x = nl.ndarray((rows, cols), dtype=update.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=update[r0 : r0 + rows, c0 : c0 + cols])
            # out rows o + r0 onward, o scaled by stride N
            dst = out.ap(
                pattern=[[N, rows], [1, cols]],
                offset=r0 * N + c0,
                scalar_offset=off,
                indirect_dim=0,
            )
            nisa.dma_copy(dst=dst, src=x)
    return out
