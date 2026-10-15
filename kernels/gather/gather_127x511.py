# Embedding gather of 127 rows of 511 by indirect DMA: one int32 row id per partition.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def gather_127x511(table, ids):
    """out[t, :] = table[ids[t], :] for a [V, 511] table and int32 ids [127] in [0, V)."""
    out = nl.ndarray((127, 511), dtype=table.dtype, buffer=nl.shared_hbm)
    # ids, one per partition
    idx = nl.ndarray((127, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=idx, src=ids.ap(pattern=[[1, 127], [1, 1]], offset=0))
    # partition i reads row idx[i] of the table
    src = table.ap(pattern=[[511, 127], [1, 511]], offset=0, vector_offset=idx, indirect_dim=0)
    x = nl.ndarray((127, 511), dtype=table.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=src)
    # SBUF -> HBM
    nisa.dma_copy(dst=out, src=x)
    return out
