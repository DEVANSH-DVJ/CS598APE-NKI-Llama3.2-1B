# Kernel dispatcher: a NeuronCore when the host has a Neuron device, else the CPU simulator.
import contextlib
import glob
import os
import tempfile

import ml_dtypes
import nki
import numpy as np
import torch

ON_DEVICE = bool(glob.glob('/dev/neuron*'))

if ON_DEVICE:
    # nki 0.2.0 cannot identify the platform without it
    os.environ.setdefault('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn1')
    import torch_xla

    # the XLA compile writes logs into the working directory
    _WORKDIR = tempfile.TemporaryDirectory(prefix='nki-run-')


def run(kernel, *args, grid=None):
    """Run the nki.jit kernel on args and return its output as a NumPy array.

    Arrays go to the device as torch-xla tensors or to nki.simulate as NumPy; other args pass
    through as compile-time constants. grid, if set, launches kernel[grid].
    """
    if grid is not None:
        kernel = kernel[grid]
    if not ON_DEVICE:
        return np.asarray(nki.simulate(kernel)(*args))
    dev = torch_xla.device()
    args = [_to_torch(a).to(dev) if isinstance(a, np.ndarray) else a for a in args]
    with contextlib.chdir(_WORKDIR.name):
        out = kernel(*args).cpu()
    if out.dtype == torch.bfloat16:
        return out.float().numpy().astype(ml_dtypes.bfloat16)
    return out.numpy()


def _to_torch(a):
    # NumPy has no BF16, the tests use ml_dtypes BF16, torch knows neither: cast via FP32 (exact)
    if a.dtype == ml_dtypes.bfloat16:
        return torch.from_numpy(a.astype(np.float32)).to(torch.bfloat16)
    return torch.from_numpy(a)
