# Embedding gather of 129 rows of 513 by indirect DMA: one tile plus an extra row and column.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def gather_129x513(table, ids):
    """out[t, :] = table[ids[t], :] for a [V, 513] table and int32 ids [129] in [0, V)."""
    out = nl.ndarray((129, 513), dtype=table.dtype, buffer=nl.shared_hbm)
    # ids[0:128], one per partition
    idx = nl.ndarray((128, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=idx, src=ids.ap(pattern=[[1, 128], [1, 1]], offset=0))
    # the 128 x 512 tile: partition i reads row idx[i], columns 0:512
    src = table.ap(pattern=[[513, 128], [1, 512]], offset=0, vector_offset=idx, indirect_dim=0)
    x = nl.ndarray((128, 512), dtype=table.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=src)
    # SBUF -> HBM
    nisa.dma_copy(dst=out[0:128, 0:512], src=x)
    # the extra column on the right: partition i reads row idx[i], column 512
    src = table.ap(pattern=[[513, 128], [1, 1]], offset=512, vector_offset=idx, indirect_dim=0)
    x = nl.ndarray((128, 1), dtype=table.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=src)
    nisa.dma_copy(dst=out[0:128, 512:513], src=x)
    # ids[128:129], one per partition
    idx = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=idx, src=ids.ap(pattern=[[1, 1], [1, 1]], offset=128))
    # the extra row at the bottom: partition i reads row idx[i], columns 0:512
    src = table.ap(pattern=[[513, 1], [1, 512]], offset=0, vector_offset=idx, indirect_dim=0)
    x = nl.ndarray((1, 512), dtype=table.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=src)
    nisa.dma_copy(dst=out[128:129, 0:512], src=x)
    # the corner element: partition i reads row idx[i], column 512
    src = table.ap(pattern=[[513, 1], [1, 1]], offset=512, vector_offset=idx, indirect_dim=0)
    x = nl.ndarray((1, 1), dtype=table.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=src)
    nisa.dma_copy(dst=out[128:129, 512:513], src=x)
    return out
