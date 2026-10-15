# Slice a[3:254, 5:1017] of a 256 x 1024 tensor: DMA in, a vector-engine copy, DMA out, per tile.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def static_slice_256x1024(a):
    """out = a[3:254, 5:1017] for a [256, 1024] tensor, a [251, 1012] slice; out dtype a.dtype."""
    out = nl.ndarray((251, 1012), dtype=a.dtype, buffer=nl.shared_hbm)
    # the 128 x 512 tile from a[3, 5]: HBM -> SBUF, copy, SBUF -> HBM
    x = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a[3:131, 5:517])
    y = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[0:128, 0:512], src=y)
    # the last 500 columns
    x = nl.ndarray((128, 500), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a[3:131, 517:1017])
    y = nl.ndarray((128, 500), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[0:128, 512:1012], src=y)
    # the last 123 rows
    x = nl.ndarray((123, 512), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a[131:254, 5:517])
    y = nl.ndarray((123, 512), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[128:251, 0:512], src=y)
    # the 123 x 500 corner
    x = nl.ndarray((123, 500), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a[131:254, 517:1017])
    y = nl.ndarray((123, 500), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
    nisa.dma_copy(dst=out[128:251, 512:1012], src=y)
    return out
