# K transpose kernel against NumPy (trn1).
import os

import ml_dtypes
import numpy as np
import pytest
import torch

os.environ.setdefault('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn1')


@pytest.mark.parametrize('N, S', [(4, 1024), (4, 8192)])
def test_k_transpose(N, S):
    import torch_xla

    from opt.kernels.k_transpose import k_transpose

    k = np.random.default_rng(S).standard_normal((N, S, 64)).astype(ml_dtypes.bfloat16)
    kt = torch.from_numpy(k.astype(np.float32)).to(torch.bfloat16).to(torch_xla.device())
    out = k_transpose(kt).cpu().float().numpy()
    np.testing.assert_array_equal(out, k.astype(np.float32).transpose(0, 2, 1))
