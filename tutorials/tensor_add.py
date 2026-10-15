# Tensor addition over 128 x 512 tiles; the ragged last tile on either axis is cut to size.
import nki
import nki.isa as nisa
import nki.language as nl

P, F = 128, 512


@nki.jit
def tensor_add(a, b):
    """out = a + b for [M, N] tensors of one dtype (vector engine)."""
    M, N = a.shape
    out = nl.ndarray((M, N), dtype=a.dtype, buffer=nl.shared_hbm)
    for m in nl.affine_range((M + P - 1) // P):
        r0 = m * P
        rows = min(P, M - r0)
        for n in nl.affine_range((N + F - 1) // F):
            c0 = n * F
            cols = min(F, N - c0)
            # HBM -> SBUF, add, SBUF -> HBM
            x = nl.ndarray((rows, cols), dtype=a.dtype, buffer=nl.sbuf)
            y = nl.ndarray((rows, cols), dtype=b.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=a[r0 : r0 + rows, c0 : c0 + cols])
            nisa.dma_copy(dst=y, src=b[r0 : r0 + rows, c0 : c0 + cols])
            z = nl.ndarray((rows, cols), dtype=a.dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=z, data1=x, data2=y, op=nl.add)
            nisa.dma_copy(dst=out[r0 : r0 + rows, c0 : c0 + cols], src=z)
    return out
