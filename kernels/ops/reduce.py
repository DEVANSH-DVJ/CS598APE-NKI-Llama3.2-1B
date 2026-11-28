# Row reductions of [M, N] tensors, tiled with cut edges.
import nki
import nki.isa as nisa
import nki.language as nl

P, F = 128, 512  # tile partitions and free-axis elements


def reduce_rows(a, op):
    """out[i, 0] = op over a[i, :], FP32 partials per tile; out [M, 1] in a.dtype."""
    M, N = a.shape
    tiles = (N + F - 1) // F
    out = nl.ndarray((M, 1), dtype=a.dtype, buffer=nl.shared_hbm)
    for m in nl.affine_range((M + P - 1) // P):
        r0 = m * P
        rows = min(P, M - r0)
        # one FP32 partial per row per column tile
        partials = nl.ndarray((rows, tiles), dtype=nl.float32, buffer=nl.sbuf)
        for n in nl.affine_range(tiles):
            c0 = n * F
            cols = min(F, N - c0)
            # HBM -> SBUF
            x = nl.ndarray((rows, cols), dtype=a.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=a[r0 : r0 + rows, c0 : c0 + cols])
            # reduce the tile along its columns
            nisa.tensor_reduce(
                dst=partials[0:rows, n : n + 1], op=op, data=x, axis=1, keepdims=True
            )
        # reduce the partials, then SBUF -> HBM
        total = nl.ndarray((rows, 1), dtype=a.dtype, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=total, op=op, data=partials, axis=1, keepdims=True)
        nisa.dma_copy(dst=out[r0 : r0 + rows, 0:1], src=total)
    return out


@nki.jit
def reduce_sum(a):
    """out[i, 0] = sum_j a[i, j]; out [M, 1] in a.dtype."""
    return reduce_rows(a, nl.add)


@nki.jit
def reduce_max(a):
    """out[i, 0] = max_j a[i, j]; out [M, 1] in a.dtype."""
    return reduce_rows(a, nl.maximum)
