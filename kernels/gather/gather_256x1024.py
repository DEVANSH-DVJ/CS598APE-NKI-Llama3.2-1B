# Embedding gather of 256 x 1024 by indirect DMA: int32 row id per partition, four 128 x 512 tiles.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def gather_256x1024(table, ids):
    """out[t, :] = table[ids[t], :] for a [V, 1024] table and int32 ids [256] in [0, V)."""
    out = nl.ndarray((256, 1024), dtype=table.dtype, buffer=nl.shared_hbm)
    for m in nl.affine_range(2):
        r0 = m * 128
        # ids[r0:r0 + 128], one per partition
        idx = nl.ndarray((128, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=idx, src=ids.ap(pattern=[[1, 128], [1, 1]], offset=r0))
        for n in nl.affine_range(2):
            c0 = n * 512
            # partition i reads row idx[i], columns c0:c0 + 512
            src = table.ap(
                pattern=[[1024, 128], [1, 512]], offset=c0, vector_offset=idx, indirect_dim=0
            )
            x = nl.ndarray((128, 512), dtype=table.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=src)
            # SBUF -> HBM
            nisa.dma_copy(dst=out[r0 : r0 + 128, c0 : c0 + 512], src=x)
    return out
