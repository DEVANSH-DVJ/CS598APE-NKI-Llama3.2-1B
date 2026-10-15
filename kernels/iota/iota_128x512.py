# Row or column indices of a 128 x 512 tensor: one SBUF tile, on the GpSimd engine.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def iota_128x512(like, dim):
    """out[i, j] = i if dim == 0 else j, an int32 [128, 512] tensor; like only picks the device."""
    out = nl.ndarray((128, 512), dtype=nl.int32, buffer=nl.shared_hbm)
    t = nl.ndarray((128, 512), dtype=nl.int32, buffer=nl.sbuf)
    if dim == 0:
        # row index: the partition number
        nisa.iota(dst=t, pattern=[[0, 512]], offset=0, channel_multiplier=1)
    else:
        # column index: the free-axis position
        nisa.iota(dst=t, pattern=[[1, 512]], offset=0, channel_multiplier=0)
    # SBUF -> HBM
    nisa.dma_copy(dst=out, src=t)
    return out
