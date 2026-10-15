# 2-D max pooling: channels on partitions, windows read by a 5-D access pattern, vector engine.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def maxpool2d(x, pool):
    """out[c, i, j] = max of the pool x pool window of x[c] at (pool * i, pool * j).

    x is [C <= 128, H, W] with H and W multiples of pool; out is [C, H / pool, W / pool].
    """
    C, H, W = x.shape
    Ho, Wo = H // pool, W // pool
    out = nl.ndarray((C, Ho, Wo), dtype=x.dtype, buffer=nl.shared_hbm)
    a = nl.ndarray((C, H, W), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=a, src=x)
    # [c, i, j, di, dj] -> a[c, pool * i + di, pool * j + dj]
    windows = a.ap(pattern=[[H * W, C], [pool * W, Ho], [pool, Wo], [W, pool], [1, pool]], offset=0)
    y = nl.ndarray((C, Ho, Wo), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=y, op=nl.maximum, data=windows, axis=(3, 4))
    nisa.dma_copy(dst=out, src=y)
    return out
