# Prefill attention kernel against an FP32 NumPy reference.
import numpy as np
import pytest
import torch

from kernels.model import prefill_attn
from kernels.model.prefill_attn import prefill_attn as kernel
from tests import device
from tests.device import rounded

GROUP, D = prefill_attn.GROUP, prefill_attn.D
RTOL = 2**-7  # BF16 output, per element
ATOL = 2**-7  # BF16 probabilities times the spread of V


def reference(q, k, v):
    """FP32 causal attention: q [H,S,64], k/v [G,S,64], output [H,64,S]."""
    H, S = q.shape[0], q.shape[1]
    out = np.zeros((H, D, S), np.float32)
    causal = np.tril(np.ones((S, S), bool))
    for h in range(H):
        s = np.where(causal, q[h] @ k[h // GROUP].T / np.sqrt(D), -np.inf)
        p = np.exp(s - s.max(1, keepdims=True))
        out[h] = (p @ v[h // GROUP] / p.sum(1, keepdims=True)).T
    return out


def kernel_via_run(*args):
    # prefill_attn launched through device.run
    out = device.run(kernel, *(device.to_numpy(a) for a in args)).astype(np.float32)
    return torch.from_numpy(out).to(torch.bfloat16)


@pytest.mark.parametrize('S, G', [(1024, 4), (2048, 1)], ids=['s1024', 's2048'])
def test_prefill_attn_matches_reference(S, G, monkeypatch):
    rng = np.random.default_rng(0)
    q = rounded(rng.standard_normal((G * GROUP, S, D)) * 2)
    k = rng.standard_normal((G, S, D))
    # one key far above every self score
    k[:, 3] *= 6
    k = rounded(k)
    v = rounded(rng.standard_normal((G, S, D)))

    monkeypatch.setattr(prefill_attn, 'prefill_attn', kernel_via_run)
    Q, K, V = (torch.from_numpy(a).to(torch.bfloat16) for a in (q, k, v))
    out = prefill_attn.prefill_attn_torch(Q, K, V)
    np.testing.assert_allclose(out.float().numpy(), reference(q, k, v), rtol=RTOL, atol=ATOL)
