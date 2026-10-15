# Elementwise negate of a 256 x 1024 tensor: 2 x 2 tiles of 128 x 512, on the vector engine.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def negate_256x1024(a):
    """out = -a for a [256, 1024] tensor; out dtype a.dtype."""
    out = nl.ndarray((256, 1024), dtype=a.dtype, buffer=nl.shared_hbm)
    for m in nl.affine_range(2):
        for n in nl.affine_range(2):
            r0, c0 = m * 128, n * 512
            # HBM -> SBUF
            x = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=a[r0 : r0 + 128, c0 : c0 + 512])
            # multiply by -1, then SBUF -> HBM
            y = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=y, data=x, op0=nl.multiply, operand0=-1.0, engine=nisa.vector_engine
            )
            nisa.dma_copy(dst=out[r0 : r0 + 128, c0 : c0 + 512], src=y)
    return out
