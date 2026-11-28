# Layout operators on [M, N] tensors, tiled with cut edges.
import nki
import nki.isa as nisa
import nki.language as nl

P, F = 128, 512  # tile partitions and free-axis elements


def copy_tiles(out, a, M, N, out_r=0, out_c=0, a_r=0, a_c=0):
    """out[out_r:, out_c:] = a[a_r:, a_c:] over M x N, through SBUF on the vector engine."""
    for m in nl.affine_range((M + P - 1) // P):
        r0 = m * P
        rows = min(P, M - r0)
        for n in nl.affine_range((N + F - 1) // F):
            c0 = n * F
            cols = min(F, N - c0)
            # HBM -> SBUF
            x = nl.ndarray((rows, cols), dtype=a.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=a[a_r + r0 : a_r + r0 + rows, a_c + c0 : a_c + c0 + cols])
            # copy, then SBUF -> HBM
            y = nl.ndarray((rows, cols), dtype=out.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
            nisa.dma_copy(
                dst=out[out_r + r0 : out_r + r0 + rows, out_c + c0 : out_c + c0 + cols], src=y
            )


@nki.jit
def transpose(a):
    """out = a.T; out dtype a.dtype."""
    M, N = a.shape
    out = nl.ndarray((N, M), dtype=a.dtype, buffer=nl.shared_hbm)
    # identity: column minus row compared with 0
    eid = nl.ndarray((P, P), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=eid, pattern=[[1, P]], offset=0, channel_multiplier=-1)
    eye = nl.ndarray((P, P), dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eye, data=eid, op0=nl.equal, operand0=0, engine=nisa.vector_engine)
    for m in nl.affine_range((M + P - 1) // P):
        r0 = m * P
        rows = min(P, M - r0)
        # the row tile over all columns: N bounded by SBUF
        x = nl.ndarray((rows, N), dtype=a.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=x, src=a[r0 : r0 + rows, 0:N])
        for j in nl.affine_range((N + P - 1) // P):
            j0 = j * P
            cols = min(P, N - j0)
            # block.T @ identity lands in FP32 PSUM
            t = nl.ndarray((cols, rows), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=t, stationary=x[0:rows, j0 : j0 + cols], moving=eye[0:rows, 0:rows])
            # PSUM -> SBUF in the output dtype
            y = nl.ndarray((cols, rows), dtype=a.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=y, src=t)
            # block j lands at out row j0, column r0
            nisa.dma_copy(dst=out[j0 : j0 + cols, r0 : r0 + rows], src=y)
    return out


@nki.jit
def static_slice(a, row_start, row_stop, col_start, col_stop):
    """out = a[row_start:row_stop, col_start:col_stop]; out dtype a.dtype."""
    M, N = row_stop - row_start, col_stop - col_start
    out = nl.ndarray((M, N), dtype=a.dtype, buffer=nl.shared_hbm)
    copy_tiles(out, a, M, N, a_r=row_start, a_c=col_start)
    return out


@nki.jit
def concatenate_rows(a, b):
    """out = a stacked over b, for a [Ma, N] and b [Mb, N]; out dtype a.dtype."""
    Ma, N = a.shape
    Mb = b.shape[0]
    out = nl.ndarray((Ma + Mb, N), dtype=a.dtype, buffer=nl.shared_hbm)
    # a fills the top, b follows below
    copy_tiles(out, a, Ma, N)
    copy_tiles(out, b, Mb, N, out_r=Ma)
    return out


@nki.jit
def concatenate_cols(a, b):
    """out = a beside b, for a [M, Na] and b [M, Nb]; out dtype a.dtype."""
    M, Na = a.shape
    Nb = b.shape[1]
    out = nl.ndarray((M, Na + Nb), dtype=a.dtype, buffer=nl.shared_hbm)
    # a fills the left, b follows right
    copy_tiles(out, a, M, Na)
    copy_tiles(out, b, M, Nb, out_c=Na)
    return out


@nki.jit
def broadcast_row(a, height):
    """out[i, :] = a[0, :] for a [1, N]; out [height, N] in a.dtype."""
    N = a.shape[1]
    out = nl.ndarray((height, N), dtype=a.dtype, buffer=nl.shared_hbm)
    for m in nl.affine_range((height + P - 1) // P):
        r0 = m * P
        rows = min(P, height - r0)
        for n in nl.affine_range((N + F - 1) // F):
            c0 = n * F
            cols = min(F, N - c0)
            # the row repeats over partitions: zero-stride DMA
            x = nl.ndarray((rows, cols), dtype=a.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=a.ap(pattern=[[0, rows], [1, cols]], offset=c0))
            # copy, then SBUF -> HBM
            y = nl.ndarray((rows, cols), dtype=a.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=y, src=x, engine=nisa.vector_engine)
            nisa.dma_copy(dst=out[r0 : r0 + rows, c0 : c0 + cols], src=y)
    return out


@nki.jit
def broadcast_col(a, width):
    """out[:, j] = a[:, 0] for a [M, 1]; out [M, width] in a.dtype."""
    M = a.shape[0]
    out = nl.ndarray((M, width), dtype=a.dtype, buffer=nl.shared_hbm)
    for m in nl.affine_range((M + P - 1) // P):
        r0 = m * P
        rows = min(P, M - r0)
        # HBM -> SBUF: one element per partition
        x = nl.ndarray((rows, 1), dtype=a.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=x, src=a[r0 : r0 + rows, 0:1])
        for n in nl.affine_range((width + F - 1) // F):
            c0 = n * F
            cols = min(F, width - c0)
            # the column repeats along the free axis: zero-stride read
            y = nl.ndarray((rows, cols), dtype=a.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(
                dst=y, src=x.ap(pattern=[[1, rows], [0, cols]], offset=0), engine=nisa.vector_engine
            )
            # SBUF -> HBM
            nisa.dma_copy(dst=out[r0 : r0 + rows, c0 : c0 + cols], src=y)
    return out


@nki.jit
def iota(like, dim):
    """out[i, j] = i if dim == 0 else j, int32 in the shape of like."""
    M, N = like.shape
    out = nl.ndarray((M, N), dtype=nl.int32, buffer=nl.shared_hbm)
    for m in nl.affine_range((M + P - 1) // P):
        r0 = m * P
        rows = min(P, M - r0)
        for n in nl.affine_range((N + F - 1) // F):
            c0 = n * F
            cols = min(F, N - c0)
            t = nl.ndarray((rows, cols), dtype=nl.int32, buffer=nl.sbuf)
            if dim == 0:
                # row index: r0 plus the partition number
                nisa.iota(dst=t, pattern=[[0, cols]], offset=r0, channel_multiplier=1)
            else:
                # column index: c0 plus the free-axis position
                nisa.iota(dst=t, pattern=[[1, cols]], offset=c0, channel_multiplier=0)
            # SBUF -> HBM
            nisa.dma_copy(dst=out[r0 : r0 + rows, c0 : c0 + cols], src=t)
    return out
