# Broadcast a 1 x 1024 row to 256 x 1024: 2 x 2 tiles of 128 x 512, each a zero-stride DMA read.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def broadcast_row_256x1024(x):
    """out[i, :] = x[0, :] for x [1, 1024]; out is [256, 1024] in x.dtype."""
    out = nl.ndarray((256, 1024), dtype=x.dtype, buffer=nl.shared_hbm)
    for m in nl.affine_range(2):
        for n in nl.affine_range(2):
            r0, c0 = m * 128, n * 512
            # the single row repeats over partitions by a zero-stride DMA read
            t = nl.ndarray((128, 512), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=t, src=x.ap(pattern=[[0, 128], [1, 512]], offset=c0))
            # copy, then SBUF -> HBM
            y = nl.ndarray((128, 512), dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=y, src=t, engine=nisa.vector_engine)
            nisa.dma_copy(dst=out[r0 : r0 + 128, c0 : c0 + 512], src=y)
    return out
