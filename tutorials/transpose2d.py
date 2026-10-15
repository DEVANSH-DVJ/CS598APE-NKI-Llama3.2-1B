# Free-axis 2-D transpose: each partition's [f1, f2] to [f2, f1] by one strided vector-engine copy.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def transpose2d(x, f1, f2):
    """out[p] = x[p].reshape(f1, f2).T.flatten() for x [C <= 128, f1 * f2]."""
    C = x.shape[0]
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    a = nl.ndarray((C, f1 * f2), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=a, src=x)
    b = nl.ndarray((C, f2 * f1), dtype=x.dtype, buffer=nl.sbuf)
    # walk b[p, j, i] in order and read a[p, i, j]: access patterns of [stride, count]
    nisa.tensor_copy(
        dst=b.ap(pattern=[[f1 * f2, C], [f1, f2], [1, f1]], offset=0),
        src=a.ap(pattern=[[f1 * f2, C], [1, f2], [f2, f1]], offset=0),
        engine=nisa.vector_engine,
    )
    nisa.dma_copy(dst=out, src=b)
    return out
