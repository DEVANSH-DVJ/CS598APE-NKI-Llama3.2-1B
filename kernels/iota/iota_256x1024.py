# Row or column indices of a 256 x 1024 tensor: 2 x 2 tiles of 128 x 512, on the GpSimd engine.
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def iota_256x1024(like, dim):
    """out[i, j] = i if dim == 0 else j, an int32 [256, 1024] tensor; like only picks the device."""
    out = nl.ndarray((256, 1024), dtype=nl.int32, buffer=nl.shared_hbm)
    for m in nl.affine_range(2):
        for n in nl.affine_range(2):
            r0, c0 = m * 128, n * 512
            t = nl.ndarray((128, 512), dtype=nl.int32, buffer=nl.sbuf)
            if dim == 0:
                # row index: r0 plus the partition number
                nisa.iota(dst=t, pattern=[[0, 512]], offset=r0, channel_multiplier=1)
            else:
                # column index: c0 plus the free-axis position
                nisa.iota(dst=t, pattern=[[1, 512]], offset=c0, channel_multiplier=0)
            # SBUF -> HBM
            nisa.dma_copy(dst=out[r0 : r0 + 128, c0 : c0 + 512], src=t)
    return out
