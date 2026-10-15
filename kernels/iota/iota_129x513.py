# Row or column indices of a 129 x 513 tensor: one tile plus an extra row and column, GpSimd engine.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def iota_129x513(like, dim):
    """out[i, j] = i if dim == 0 else j, an int32 [129, 513] tensor; like only picks the device."""
    out = nl.ndarray((129, 513), dtype=nl.int32, buffer=nl.shared_hbm)
    # the 128 x 512 tile: iota, SBUF -> HBM
    t = nl.ndarray((128, 512), dtype=nl.int32, buffer=nl.sbuf)
    if dim == 0:
        # row index: the partition number
        nisa.iota(dst=t, pattern=[[0, 512]], offset=0, channel_multiplier=1)
    else:
        # column index: the free-axis position
        nisa.iota(dst=t, pattern=[[1, 512]], offset=0, channel_multiplier=0)
    nisa.dma_copy(dst=out[0:128, 0:512], src=t)
    # the extra column on the right
    t = nl.ndarray((128, 1), dtype=nl.int32, buffer=nl.sbuf)
    if dim == 0:
        # row index: the partition number
        nisa.iota(dst=t, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    else:
        # column index: 512 plus the free-axis position
        nisa.iota(dst=t, pattern=[[1, 1]], offset=512, channel_multiplier=0)
    nisa.dma_copy(dst=out[0:128, 512:513], src=t)
    # the extra row at the bottom
    t = nl.ndarray((1, 512), dtype=nl.int32, buffer=nl.sbuf)
    if dim == 0:
        # row index: 128 plus the partition number
        nisa.iota(dst=t, pattern=[[0, 512]], offset=128, channel_multiplier=1)
    else:
        # column index: the free-axis position
        nisa.iota(dst=t, pattern=[[1, 512]], offset=0, channel_multiplier=0)
    nisa.dma_copy(dst=out[128:129, 0:512], src=t)
    # the corner element
    t = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    if dim == 0:
        # row index: 128 plus the partition number
        nisa.iota(dst=t, pattern=[[0, 1]], offset=128, channel_multiplier=1)
    else:
        # column index: 512 plus the free-axis position
        nisa.iota(dst=t, pattern=[[1, 1]], offset=512, channel_multiplier=0)
    nisa.dma_copy(dst=out[128:129, 512:513], src=t)
    return out
