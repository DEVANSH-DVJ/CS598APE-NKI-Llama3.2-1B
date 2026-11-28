# Llama 3.2 1B greedy decode with the model kernels, against PyTorch.
import json
import os

import numpy as np
import pytest
import torch

from kernels.model import decode_attn
from kernels.model.decode_mlp import decode_mlp
from kernels.model.k_transpose import k_transpose
from tests import device, llama
from tests.test_decode_attn import kernel_via_run

DATA_DIR = os.environ.get('DATA_DIR')
MODEL = os.path.join(DATA_DIR, 'models', 'Llama-3.2-1B') if DATA_DIR else None
# prompt text and Hugging Face token ids, BOS first
PROMPTS = [
    ('The capital of France is', [128000, 791, 6864, 315, 9822, 374]),
    (
        'Once upon a time, in a small village by the sea,',
        [128000, 12805, 5304, 264, 892, 11, 304, 264, 2678, 14458, 555, 279, 9581, 11],
    ),
    (
        'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n',
        [128000, 755, 76798, 1471, 997, 262, 4304, 5715, 279, 308, 7716, 80783, 1396, 14781],
    ),
    ('The three primary colors are:\n1.', [128000, 791, 2380, 6156, 8146, 527, 512, 16, 13]),
]
STEPS = 32  # tokens per prompt: 1 from the shared prefill, 31 decoded
S = 512  # cache slots: a multiple of 512, as decode_attn_torch needs
RANKS = 2  # TP ranks of 16 heads and 4 KV heads each
LOGIT_TOL = 0.5  # FP32 logits after BF16 kernel inputs in 16 layers
# top-5 next-token logits of prompt 0 by transformers 4.57.6 in FP32
HF_IDS, HF_LOGITS = [12366, 264, 279, 832, 1101], [20.8604, 19.3234, 19.1444, 18.323, 18.3116]
HF_TOL = 2**-13  # values rounded to 4 decimals


def load(path):
    """Checkpoint tensors by name, BF16 safetensors read without the package."""
    with open(path, 'rb') as f:
        n = int.from_bytes(f.read(8), 'little')
        header = json.loads(f.read(n))
    raw = np.memmap(path, dtype=np.uint8, mode='c', offset=8 + n)
    out = {}
    for name, t in header.items():
        if name == '__metadata__':
            continue
        assert t['dtype'] == 'BF16', (name, t['dtype'])
        a, b = t['data_offsets']
        out[name] = torch.from_numpy(raw[a:b].view(np.int16)).view(torch.bfloat16).view(t['shape'])
    return out


def weights(ckpt):
    # the reference's FP32 weights, short names per layer
    names = {
        'attn_norm': 'input_layernorm',
        'q': 'self_attn.q_proj',
        'k': 'self_attn.k_proj',
        'v': 'self_attn.v_proj',
        'o': 'self_attn.o_proj',
        'mlp_norm': 'post_attention_layernorm',
        'gate': 'mlp.gate_proj',
        'up': 'mlp.up_proj',
        'down': 'mlp.down_proj',
    }
    layers = []
    for i in range(llama.LAYERS):
        layers.append({k: ckpt[f'model.layers.{i}.{n}.weight'].float() for k, n in names.items()})
    embed, norm = ckpt['model.embed_tokens.weight'].float(), ckpt['model.norm.weight'].float()
    return {'embed': embed, 'norm': norm, 'layers': layers}


def detokenize(path, ids):
    """Text of token ids by the byte-level vocabulary, special tokens dropped."""
    with open(path) as f:
        vocab = {i: s for s, i in json.load(f)['model']['vocab'].items()}
    # GPT-2 byte-to-character map, inverted
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in keep]
    chars = keep + [256 + i for i in range(len(rest))]
    byte = {chr(c): b for c, b in zip(chars, keep + rest)}
    data = bytes(byte[c] for i in ids if i in vocab for c in vocab[i])
    return data.decode('utf-8', errors='replace')


def to_np(t):
    return device.to_numpy(t.contiguous())


def reference_attn(K, V, pos):
    """FP32 attention that writes k/v into caches [L, B, 8, S, 64] at positions pos [B, T]."""
    b = torch.arange(pos.shape[0])[:, None]
    mask = (torch.arange(S) <= pos[..., None])[:, None]

    def attn(i, q, k, v):
        K[i][b, :, pos], V[i][b, :, pos] = k.transpose(1, 2), v.transpose(1, 2)
        return llama.attention(q, K[i], V[i], mask)

    return attn


def kernel_attn(KT, VC, pos):
    """decode_attn_torch per TP rank, ranks on the batch axis; K^T and V caches in BF16."""
    B, D = pos.shape[0], llama.HEAD_DIM
    b, p = torch.arange(B), pos[:, 0]

    def attn(i, q, k, v):
        Q, Kn, Vn = (t.to(torch.bfloat16).reshape(RANKS * B, -1, 1, D) for t in (q, k, v))
        kt, vc = KT[i].view(RANKS * B, -1, D, S), VC[i].view(RANKS * B, -1, S, D)
        out = decode_attn.decode_attn_torch(Q, Kn, Vn, kt, vc, p.repeat_interleave(RANKS))
        # the new token's K/V written after attention
        KT[i][b, :, :, p], VC[i][b, :, p] = Kn.view(B, -1, D), Vn.view(B, -1, D)
        return out.reshape(B, llama.HEADS, 1, D).float()

    return attn


def kernel_ffn(x, w):
    """decode_mlp per TP rank on the layer's 'ranks' weights, rank outputs summed."""
    xt = to_np(x[:, 0].to(torch.bfloat16).T)
    y = sum(device.run(decode_mlp, xt, *r).astype(np.float32) for r in w['ranks'])
    return torch.from_numpy(y).reshape(x.shape[0], 1, llama.HIDDEN)


def decode(W, first, lens, attn, ffn, context=None):
    """Greedy tokens [B, STEPS] from first and step logits [B, STEPS - 1, V].

    With context [B, STEPS], step n reads context[:, n] in place of its own last token.
    """
    tokens, logits = [first], []
    for n in range(STEPS - 1):
        pos = (lens + n)[:, None]
        x = tokens[-1] if context is None else context[:, n]
        lg = llama.model(W, x[:, None], pos, attn(pos), ffn)[:, 0]
        logits.append(lg)
        tokens.append(lg.argmax(-1))
    return torch.stack(tokens, 1), torch.stack(logits, 1)


@pytest.mark.slow
@pytest.mark.skipif(
    not (MODEL and os.path.isdir(MODEL)), reason='needs $DATA_DIR/models/Llama-3.2-1B'
)
@torch.no_grad()
def test_decode_with_model_kernels_matches_reference(monkeypatch):
    monkeypatch.setattr(decode_attn, 'decode_attn', kernel_via_run)
    vocab = os.path.join(MODEL, 'tokenizer.json')
    for text, ids in PROMPTS:
        assert detokenize(vocab, ids) == text
    W = weights(load(os.path.join(MODEL, 'model.safetensors')))
    B, L, KVH, D = len(PROMPTS), llama.LAYERS, llama.KV_HEADS, llama.HEAD_DIM

    # shared FP32 prefill of the right-padded prompts
    lens = torch.tensor([len(ids) for _, ids in PROMPTS])
    T = int(lens.max())
    prompt = torch.tensor([ids + [0] * (T - len(ids)) for _, ids in PROMPTS])
    K, V = torch.zeros(L, B, KVH, S, D), torch.zeros(L, B, KVH, S, D)
    pos = torch.arange(T).expand(B, T)
    logits = llama.model(W, prompt, pos, reference_attn(K, V, pos))
    first = logits[torch.arange(B), lens - 1].argmax(-1)
    hf = logits[0, lens[0] - 1, HF_IDS]
    torch.testing.assert_close(hf, torch.tensor(HF_LOGITS), rtol=0, atol=HF_TOL)

    # kernel caches in BF16, K transposed by k_transpose
    kt = [
        device.run(k_transpose, to_np(K[i].to(torch.bfloat16).view(B * KVH, S, D)))
        for i in range(L)
    ]
    KT = torch.stack([device.to_torch(a).view(B, KVH, D, S) for a in kt])
    VC = V.to(torch.bfloat16)
    # decode_mlp weights per rank: gate/up [H, I/2], down [I/2, H]
    half = llama.INTER // 2
    for w in W['layers']:
        g, u, d = (w[n].to(torch.bfloat16) for n in ('gate', 'up', 'down'))
        w['ranks'] = [
            (to_np(g[r].T), to_np(u[r].T), to_np(d[:, r].T))
            for r in (slice(0, half), slice(half, None))
        ]

    # norms, projections, RoPE, and LM head stay PyTorch in both paths
    ker_tok, ker_lg = decode(W, first, lens, lambda p: kernel_attn(KT, VC, p), kernel_ffn)
    # the reference on the kernel path's context, and free-running
    Kc, Vc = K.clone(), V.clone()
    _, ref_lg = decode(W, first, lens, lambda p: reference_attn(Kc, Vc, p), llama.mlp, ker_tok)
    free_tok, _ = decode(W, first, lens, lambda p: reference_attn(K, V, p), llama.mlp)

    err = (ker_lg - ref_lg).abs().amax(-1)
    top = ref_lg.topk(2)
    gap = top.values[..., 0] - top.values[..., 1]
    tok = ker_tok[:, 1:]
    # the reference's top token, or its second where the top-two gap is within 2 * err
    tie = (gap <= 2 * err) & (tok == top.indices[..., 1])
    for b, (text, _) in enumerate(PROMPTS):
        print(f'--- prompt {b}, max logit error {err[b].max():.4f}\n{text}')
        print(f'--- kernels\n{detokenize(vocab, ker_tok[b].tolist())}')
        print(f'--- reference\n{detokenize(vocab, free_tok[b].tolist())}')
    print(f'near-tie steps: {int(tie.sum())}, gaps {gap[tie].tolist()}')
    assert (err <= LOGIT_TOL).all(), err.amax(1)
    assert ((tok == top.indices[..., 0]) | tie).all()
