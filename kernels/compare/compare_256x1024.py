# Elementwise compare of 256 x 1024 tensors to a uint8 mask: four 128 x 512 tiles, vector engine.
import nki
import nki.isa as nisa
import nki.language as nl

COMPARE_OPS = {
    'eq': nl.equal,
    'ne': nl.not_equal,
    'lt': nl.less,
    'le': nl.less_equal,
    'gt': nl.greater,
    'ge': nl.greater_equal,
}


@nki.jit
def compare_256x1024(a, b, op):
    """out = (a <op> b) as a uint8 0/1 mask for [256, 1024] tensors.

    op is one of 'eq', 'ne', 'lt', 'le', 'gt', 'ge'.
    """
    out = nl.ndarray((256, 1024), dtype=nl.uint8, buffer=nl.shared_hbm)
    for m in nl.affine_range(2):
        for n in nl.affine_range(2):
            r0, c0 = m * 128, n * 512
            # HBM -> SBUF
            x = nl.ndarray((128, 512), dtype=a.dtype, buffer=nl.sbuf)
            y = nl.ndarray((128, 512), dtype=b.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=a[r0 : r0 + 128, c0 : c0 + 512])
            nisa.dma_copy(dst=y, src=b[r0 : r0 + 128, c0 : c0 + 512])
            # compare, then SBUF -> HBM
            z = nl.ndarray((128, 512), dtype=nl.uint8, buffer=nl.sbuf)
            nisa.tensor_tensor(
                dst=z, data1=x, data2=y, op=COMPARE_OPS[op], engine=nisa.vector_engine
            )
            nisa.dma_copy(dst=out[r0 : r0 + 128, c0 : c0 + 512], src=z)
    return out
