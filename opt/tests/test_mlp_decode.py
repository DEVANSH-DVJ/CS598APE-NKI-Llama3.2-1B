# Decode MLP kernel against NumPy (trn1).
import contextlib
import os
import statistics
import tempfile
import time

import ml_dtypes
import numpy as np
import pytest
import torch

os.environ.setdefault('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn1')
H, NI = 2048, 4096


def bf16(a):
    return a.astype(ml_dtypes.bfloat16).astype(np.float32)


@pytest.mark.parametrize('B', [1, 4])
def test_mlp_decode(B):
    import torch_xla

    from opt.kernels.mlp_decode import mlp_decode

    rng = np.random.default_rng(B)
    x = bf16(rng.standard_normal((B, H)))
    gw, uw = (bf16(rng.standard_normal((H, NI)) / np.sqrt(H)) for _ in range(2))
    dw = bf16(rng.standard_normal((NI, H)) / np.sqrt(NI))
    g, u = x @ gw, x @ uw
    hh = bf16(g / (1 + np.exp(-g)) * u)
    ref = hh @ dw

    dev = torch_xla.device()

    def t(a):
        return torch.from_numpy(np.ascontiguousarray(a)).to(torch.bfloat16).to(dev)

    args = (t(x.T), t(gw), t(uw), t(dw))
    with contextlib.chdir(tempfile.mkdtemp(prefix='mlp-')):
        out = mlp_decode(*args).cpu().float().numpy().transpose(2, 1, 0).reshape(B, H)
        np.testing.assert_allclose(out, ref, rtol=2**-5, atol=2**-5)
        ts = []
        for _ in range(7):
            t0 = time.perf_counter()
            mlp_decode(*args).cpu()
            ts.append(time.perf_counter() - t0)
    mb = 3 * H * NI * 2 / 1e6
    ms = statistics.median(ts) * 1e3
    print(f'B={B}: {ms:.3f} ms per call (wall, launch included) for {mb:.0f} MB of weights')
