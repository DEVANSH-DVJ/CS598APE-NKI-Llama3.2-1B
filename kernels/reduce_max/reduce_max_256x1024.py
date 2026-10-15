# Row maxima of a 256 x 1024 tensor: 2 x 2 tiles of 128 x 512, on the vector engine.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def reduce_max_256x1024(a):
    """out[i, 0] = max_j a[i, j] for a [256, 1024] tensor; out is [256, 1] in a.dtype."""
    out = nl.ndarray((256, 1), dtype=a.dtype, buffer=nl.shared_hbm)
    for m in nl.affine_range(2):
        r0 = m * 128
        # one FP32 partial per row per column tile
        partials = nl.ndarray((128, 2), dtype=nl.float32, buffer=nl.sbuf)
        for n in nl.affine_range(2):
            c0 = n * 512
            # HBM -> SBUF
            x = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=a[r0 : r0 + 128, c0 : c0 + 512])
            # max the tile along its columns
            nisa.tensor_reduce(
                dst=partials[0:128, n : n + 1], op=nl.maximum, data=x, axis=1, keepdims=True
            )
        # max the partials, then SBUF -> HBM
        total = nl.ndarray((128, 1), dtype=a.dtype, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=total, op=nl.maximum, data=partials, axis=1, keepdims=True)
        nisa.dma_copy(dst=out[r0 : r0 + 128, 0:1], src=total)
    return out
