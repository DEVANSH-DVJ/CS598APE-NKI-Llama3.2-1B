# Tensor addition launched as an SPMD grid: program p of G owns row tiles p, p + G, ...
import nki
import nki.isa as nisa
import nki.language as nl

P, F = 128, 512


@nki.jit
def spmd_add(a, b):
    """out = a + b for [M, N] tensors; launch as spmd_add[G](a, b).

    Program p of G adds row tiles p, p + G, ... of 128 rows, in 512-column tiles.
    """
    M, N = a.shape
    out = nl.ndarray((M, N), dtype=a.dtype, buffer=nl.shared_hbm)
    pid = nl.program_id(0)
    G = nl.num_programs(0)
    row_tiles = (M + P - 1) // P
    for i in nl.affine_range((row_tiles - pid + G - 1) // G):
        r0 = (pid + i * G) * P
        rows = min(P, M - r0)
        for n in nl.affine_range((N + F - 1) // F):
            c0 = n * F
            cols = min(F, N - c0)
            x = nl.ndarray((rows, cols), dtype=a.dtype, buffer=nl.sbuf)
            y = nl.ndarray((rows, cols), dtype=b.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=a[r0 : r0 + rows, c0 : c0 + cols])
            nisa.dma_copy(dst=y, src=b[r0 : r0 + rows, c0 : c0 + cols])
            z = nl.ndarray((rows, cols), dtype=a.dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=z, data1=x, data2=y, op=nl.add)
            nisa.dma_copy(dst=out[r0 : r0 + rows, c0 : c0 + cols], src=z)
    return out
