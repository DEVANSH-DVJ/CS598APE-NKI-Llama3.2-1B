# Kernel launcher on a NeuronCore or the CPU simulator, and shared test inputs.
import contextlib
import glob
import os
import tempfile

import ml_dtypes
import nki
import numpy as np
import pytest
import torch

ON_DEVICE = bool(glob.glob('/dev/neuron*'))

# marks a test the simulator cannot run
needs_device = pytest.mark.skipif(not ON_DEVICE, reason='needs a Neuron device')

# one tile, two per axis, short, past, two plus an edge
SHAPES = [(128, 512), (256, 1024), (127, 511), (129, 513), (257, 1025)]

if ON_DEVICE:
    # nki 0.2.0 cannot identify the platform without it
    os.environ.setdefault('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn1')
    import torch_xla

    # the XLA compile writes logs into the current directory
    RUN_DIR = tempfile.TemporaryDirectory(prefix='nki-run-')


def run(kernel, *args):
    """Run the kernel on args and return its output, or tuple of outputs, as NumPy arrays.

    Arrays go to the device as torch-xla tensors or to nki.simulate as NumPy; other args pass
    through as compile-time constants.
    """
    if not ON_DEVICE:
        return outputs(nki.simulate(kernel)(*args), np.asarray)
    dev = torch_xla.device()
    args = [to_torch(a).to(dev) if isinstance(a, np.ndarray) else a for a in args]
    with contextlib.chdir(RUN_DIR.name):
        return outputs(kernel(*args), to_numpy)


def outputs(out, convert):
    # one array, or a tuple of arrays for several outputs
    if isinstance(out, (tuple, list)):
        return tuple(map(convert, out))
    return convert(out)


def to_torch(a):
    # host NumPy to torch tensor, BF16 via FP32 (exact)
    if a.dtype == ml_dtypes.bfloat16:
        return torch.from_numpy(a.astype(np.float32)).to(torch.bfloat16)
    return torch.from_numpy(a)


def to_numpy(t):
    # torch tensor to host NumPy, BF16 via FP32 (exact)
    t = t.cpu()
    if t.dtype == torch.bfloat16:
        return t.float().numpy().astype(ml_dtypes.bfloat16)
    return t.numpy()


def f32(x):
    return x.astype(np.float32)


def normal(rng, shape, scale=1.0):
    # scaled standard normal in BF16
    return (rng.standard_normal(shape) * scale).astype(ml_dtypes.bfloat16)


def rounded(a):
    # FP32 rounded through BF16
    return f32(a.astype(ml_dtypes.bfloat16))
