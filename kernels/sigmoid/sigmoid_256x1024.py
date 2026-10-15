# Elementwise sigmoid of a 256 x 1024 tensor: 2 x 2 tiles of 128 x 512, on the scalar engine.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def sigmoid_256x1024(a):
    """out = 1 / (1 + exp(-a)) for a [256, 1024] tensor; out dtype a.dtype."""
    out = nl.ndarray((256, 1024), dtype=a.dtype, buffer=nl.shared_hbm)
    for m in nl.affine_range(2):
        for n in nl.affine_range(2):
            r0, c0 = m * 128, n * 512
            # HBM -> SBUF
            x = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=a[r0 : r0 + 128, c0 : c0 + 512])
            # sigmoid, then SBUF -> HBM
            y = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
            nisa.activation(dst=y, op=nl.sigmoid, data=x)
            nisa.dma_copy(dst=out[r0 : r0 + 128, c0 : c0 + 512], src=y)
    return out
