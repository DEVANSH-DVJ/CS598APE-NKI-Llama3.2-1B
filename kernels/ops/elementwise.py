# Elementwise operators on [M, N] tensors, tiled with cut edges.
import nki
import nki.isa as nisa
import nki.language as nl

P, F = 128, 512  # tile partitions and free-axis elements

COMPARE_OPS = {
    'eq': nl.equal,
    'ne': nl.not_equal,
    'lt': nl.less,
    'le': nl.less_equal,
    'gt': nl.greater,
    'ge': nl.greater_equal,
}


def binary(a, b, op, dtype):
    """out = op(a, b) per element in dtype, on the vector engine."""
    M, N = a.shape
    out = nl.ndarray((M, N), dtype=dtype, buffer=nl.shared_hbm)
    for m in nl.affine_range((M + P - 1) // P):
        r0 = m * P
        rows = min(P, M - r0)
        for n in nl.affine_range((N + F - 1) // F):
            c0 = n * F
            cols = min(F, N - c0)
            # HBM -> SBUF
            x = nl.ndarray((rows, cols), dtype=a.dtype, buffer=nl.sbuf)
            y = nl.ndarray((rows, cols), dtype=b.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=a[r0 : r0 + rows, c0 : c0 + cols])
            nisa.dma_copy(dst=y, src=b[r0 : r0 + rows, c0 : c0 + cols])
            # op, then SBUF -> HBM
            z = nl.ndarray((rows, cols), dtype=dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=z, data1=x, data2=y, op=op, engine=nisa.vector_engine)
            nisa.dma_copy(dst=out[r0 : r0 + rows, c0 : c0 + cols], src=z)
    return out


def activation(a, op):
    """out = op(a) per element in a.dtype, on the scalar engine."""
    M, N = a.shape
    out = nl.ndarray((M, N), dtype=a.dtype, buffer=nl.shared_hbm)
    for m in nl.affine_range((M + P - 1) // P):
        r0 = m * P
        rows = min(P, M - r0)
        for n in nl.affine_range((N + F - 1) // F):
            c0 = n * F
            cols = min(F, N - c0)
            # HBM -> SBUF
            x = nl.ndarray((rows, cols), dtype=a.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=a[r0 : r0 + rows, c0 : c0 + cols])
            # op, then SBUF -> HBM
            y = nl.ndarray((rows, cols), dtype=a.dtype, buffer=nl.sbuf)
            nisa.activation(dst=y, op=op, data=x)
            nisa.dma_copy(dst=out[r0 : r0 + rows, c0 : c0 + cols], src=y)
    return out


@nki.jit
def add(a, b):
    """out = a + b; out dtype a.dtype."""
    return binary(a, b, nl.add, a.dtype)


@nki.jit
def subtract(a, b):
    """out = a - b; out dtype a.dtype."""
    return binary(a, b, nl.subtract, a.dtype)


@nki.jit
def multiply(a, b):
    """out = a * b; out dtype a.dtype."""
    return binary(a, b, nl.multiply, a.dtype)


@nki.jit
def divide(a, b):
    """out = a / b; out dtype a.dtype."""
    M, N = a.shape
    out = nl.ndarray((M, N), dtype=a.dtype, buffer=nl.shared_hbm)
    for m in nl.affine_range((M + P - 1) // P):
        r0 = m * P
        rows = min(P, M - r0)
        for n in nl.affine_range((N + F - 1) // F):
            c0 = n * F
            cols = min(F, N - c0)
            # HBM -> SBUF
            x = nl.ndarray((rows, cols), dtype=a.dtype, buffer=nl.sbuf)
            y = nl.ndarray((rows, cols), dtype=b.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=a[r0 : r0 + rows, c0 : c0 + cols])
            nisa.dma_copy(dst=y, src=b[r0 : r0 + rows, c0 : c0 + cols])
            # 1 / y in FP32, then x * (1 / y)
            r = nl.ndarray((rows, cols), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=r, data=y)
            z = nl.ndarray((rows, cols), dtype=a.dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=z, data1=x, data2=r, op=nl.multiply, engine=nisa.vector_engine)
            # SBUF -> HBM
            nisa.dma_copy(dst=out[r0 : r0 + rows, c0 : c0 + cols], src=z)
    return out


@nki.jit
def negate(a):
    """out = -a; out dtype a.dtype."""
    M, N = a.shape
    out = nl.ndarray((M, N), dtype=a.dtype, buffer=nl.shared_hbm)
    for m in nl.affine_range((M + P - 1) // P):
        r0 = m * P
        rows = min(P, M - r0)
        for n in nl.affine_range((N + F - 1) // F):
            c0 = n * F
            cols = min(F, N - c0)
            # HBM -> SBUF
            x = nl.ndarray((rows, cols), dtype=a.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=a[r0 : r0 + rows, c0 : c0 + cols])
            # multiply by -1, then SBUF -> HBM
            y = nl.ndarray((rows, cols), dtype=a.dtype, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=y, data=x, op0=nl.multiply, operand0=-1.0, engine=nisa.vector_engine
            )
            nisa.dma_copy(dst=out[r0 : r0 + rows, c0 : c0 + cols], src=y)
    return out


@nki.jit
def exp(a):
    """out = exp(a); out dtype a.dtype."""
    return activation(a, nl.exp)


@nki.jit
def sigmoid(a):
    """out = 1 / (1 + exp(-a)); out dtype a.dtype."""
    return activation(a, nl.sigmoid)


@nki.jit
def rsqrt(a):
    """out = 1 / sqrt(a) for a > 0; out dtype a.dtype."""
    return activation(a, nl.rsqrt)


@nki.jit
def compare(a, b, op):
    """out = (a <op> b) as a uint8 0/1 mask; op is a key of COMPARE_OPS."""
    return binary(a, b, COMPARE_OPS[op], nl.uint8)


@nki.jit
def select(pred, on_true, on_false):
    """out = on_true where the uint8 mask pred != 0, else on_false; out dtype on_true.dtype."""
    M, N = pred.shape
    out = nl.ndarray((M, N), dtype=on_true.dtype, buffer=nl.shared_hbm)
    for m in nl.affine_range((M + P - 1) // P):
        r0 = m * P
        rows = min(P, M - r0)
        for n in nl.affine_range((N + F - 1) // F):
            c0 = n * F
            cols = min(F, N - c0)
            # HBM -> SBUF
            mask = nl.ndarray((rows, cols), dtype=pred.dtype, buffer=nl.sbuf)
            x = nl.ndarray((rows, cols), dtype=on_true.dtype, buffer=nl.sbuf)
            y = nl.ndarray((rows, cols), dtype=on_false.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=mask, src=pred[r0 : r0 + rows, c0 : c0 + cols])
            nisa.dma_copy(dst=x, src=on_true[r0 : r0 + rows, c0 : c0 + cols])
            nisa.dma_copy(dst=y, src=on_false[r0 : r0 + rows, c0 : c0 + cols])
            # on_false, then on_true where pred
            z = nl.ndarray((rows, cols), dtype=on_true.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=z, src=y, engine=nisa.vector_engine)
            nisa.tensor_copy_predicated(dst=z, src=x, predicate=mask)
            # SBUF -> HBM
            nisa.dma_copy(dst=out[r0 : r0 + rows, c0 : c0 + cols], src=z)
    return out


@nki.jit
def convert(a, dtype):
    """out = a cast to dtype, an nki.language dtype such as nl.float32."""
    M, N = a.shape
    out = nl.ndarray((M, N), dtype=dtype, buffer=nl.shared_hbm)
    for m in nl.affine_range((M + P - 1) // P):
        r0 = m * P
        rows = min(P, M - r0)
        for n in nl.affine_range((N + F - 1) // F):
            c0 = n * F
            cols = min(F, N - c0)
            # HBM -> SBUF
            x = nl.ndarray((rows, cols), dtype=a.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=a[r0 : r0 + rows, c0 : c0 + cols])
            # the copy casts, then SBUF -> HBM
            y = nl.ndarray((rows, cols), dtype=dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
            nisa.dma_copy(dst=out[r0 : r0 + rows, c0 : c0 + cols], src=y)
    return out
