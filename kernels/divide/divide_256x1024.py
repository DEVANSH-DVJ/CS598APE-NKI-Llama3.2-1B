# Elementwise divide of two 256 x 1024 tensors: 2 x 2 tiles of 128 x 512, on the vector engine.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def divide_256x1024(a, b):
    """out = a / b for [256, 1024] tensors; out dtype a.dtype."""
    out = nl.ndarray((256, 1024), dtype=a.dtype, buffer=nl.shared_hbm)
    for m in nl.affine_range(2):
        for n in nl.affine_range(2):
            r0, c0 = m * 128, n * 512
            # HBM -> SBUF
            x = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
            y = nl.ndarray((128, 512), dtype=b.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=a[r0 : r0 + 128, c0 : c0 + 512])
            nisa.dma_copy(dst=y, src=b[r0 : r0 + 128, c0 : c0 + 512])
            # the vector ALU has no divide: 1 / y in FP32, then x * (1 / y)
            r = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=r, data=y)
            z = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=z, data1=x, data2=r, op=nl.multiply, engine=nisa.vector_engine)
            # SBUF -> HBM
            nisa.dma_copy(dst=out[r0 : r0 + 128, c0 : c0 + 512], src=z)
    return out
