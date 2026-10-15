# Elementwise sigmoid of a 128 x 512 tensor: one SBUF tile, on the scalar engine.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def sigmoid_128x512(a):
    """out = 1 / (1 + exp(-a)) for a [128, 512] tensor; out dtype a.dtype."""
    out = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.shared_hbm)
    # HBM -> SBUF
    x = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a)
    # sigmoid, then SBUF -> HBM
    y = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
    nisa.activation(dst=y, op=nl.sigmoid, data=x)
    nisa.dma_copy(dst=out, src=y)
    return out
