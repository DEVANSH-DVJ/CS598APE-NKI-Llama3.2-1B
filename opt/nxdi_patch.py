# NxDI patches selected by OPT_KERNELS (comma-separated): attn, rope, mlp, mlpcte, cpusampler, cc.
import os
import sys

ENABLED = set(filter(None, os.environ.get('OPT_KERNELS', '').split(',')))


def _log(msg):
    print(f'[opt] {msg}', file=sys.stderr, flush=True)


def apply(name, module):
    if name.endswith('attention.attention_base') and 'attn' in ENABLED:
        _patch_decode_attention(module.NeuronAttentionBase)
    if name.endswith('models.model_wrapper') and 'cc' in ENABLED:
        _patch_tkg_compiler_args(module)
    if name.endswith('llama.modeling_llama') and 'rope' in ENABLED:
        _patch_rope_table(module.Llama3RotaryEmbedding)
    if name.endswith('llama.modeling_llama') and ('mlpcte' in ENABLED or 'mlp' in ENABLED):
        _patch_mlp_prefill(module.NeuronLlamaMLP, decode_kernel='mlp' in ENABLED)
    if name.endswith('neuronx_distributed_model_loader') and 'cpusampler' in ENABLED:
        from vllm.v1.sample.sampler import Sampler

        module.Sampler = Sampler
        _log('host sampler class restored')


def _patch_mlp_prefill(cls, decode_kernel=False):
    import torch
    from neuronx_distributed.parallel_layers.mappings import (
        reduce_from_tensor_model_parallel_region,
    )

    original = cls.forward

    def forward(self, x, rmsnorm=None, residual=None, adapter_ids=None):
        small = x.shape[0] * x.shape[1] <= 128
        if not self.mlp_kernel_enabled or (small and not decode_kernel):
            return original(self, x, rmsnorm, residual, adapter_ids)
        assert not self.sequence_parallel_enabled and residual is None
        h = rmsnorm(x) if rmsnorm is not None else x
        if small:
            from opt.kernels.mlp_decode import mlp_decode

            B, S, H = h.shape
            yt = mlp_decode(
                h.reshape(B * S, H).t().contiguous(),
                self.gate_proj.weight.data,
                self.up_proj.weight.data,
                self.down_proj.weight.data,
            )
            y = yt.permute(2, 1, 0).reshape(B, S, H).to(x.dtype)
            y = reduce_from_tensor_model_parallel_region(
                y, process_group=self.tensor_model_parallel_group
            )
            return (y, None)
        gate = torch.matmul(h, self.gate_proj.weight)
        up = torch.matmul(h, self.up_proj.weight)
        y = torch.matmul(self.act_fn(gate) * up, self.down_proj.weight)
        y = reduce_from_tensor_model_parallel_region(
            y, process_group=self.tensor_model_parallel_group
        )
        return (y, None)

    cls.forward = forward
    _log('MLP patch installed')


def _patch_rope_table(cls):
    import torch

    original = cls.forward

    @torch.no_grad()
    def forward(self, x, position_ids):
        n = position_ids.shape[-1]
        if n == 1:
            return original(self, x, position_ids)
        inv = self.get_inv_freqs(torch.device('cpu')).float()
        freqs = torch.arange(n, dtype=torch.float32)[:, None] * inv[None, :]
        emb = torch.cat((freqs, freqs), dim=-1).double()
        cos_t = emb.cos().float().to(x.dtype).to(x.device)
        sin_t = emb.sin().float().to(x.dtype).to(x.device)
        idx = position_ids.clamp(0, n - 1).to(torch.int64)
        return cos_t[idx], sin_t[idx]

    cls.forward = forward
    _log('prefill rotary table installed')


def _patch_tkg_compiler_args(mod):
    rules = [r for r in os.environ.get('OPT_TKG_CC', '').split(';') if r.strip()]
    init = mod.ModelWrapper.__init__

    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if self.tag != mod.TOKEN_GENERATION_MODEL_TAG:
            return
        for r in rules:
            if r.startswith('+'):
                self.compiler_args += ' ' + r[1:] + ' '
            else:
                old, new = r.split('=>')
                assert old in self.compiler_args, f'{old!r} not in {self.compiler_args!r}'
                self.compiler_args = self.compiler_args.replace(old, new)
        _log(f'decode graph compiler args: {self.compiler_args}')

    mod.ModelWrapper.__init__ = __init__


def _patch_decode_attention(cls):
    original = cls.compute_for_token_gen

    def compute_for_token_gen(
        self,
        Q,
        K,
        V,
        position_ids,
        past_key_value,
        attention_mask,
        active_mask,
        is_prefix_caching=False,
    ):
        is_speculation = position_ids is not None and position_ids.shape[-1] > 1
        usable = (
            self.k_cache_transposed
            and not is_speculation
            and not is_prefix_caching
            and self.get_learned_sinks() is None
            and Q.shape[1] == 16
            and Q.shape[2] == 1
            and self.head_dim == 64
        )
        if not usable:
            return original(
                self,
                Q,
                K,
                V,
                position_ids,
                past_key_value,
                attention_mask,
                active_mask,
                is_prefix_caching,
            )
        from opt.kernels.decode_attn_torch import decode_attention

        lens = attention_mask.reshape(Q.shape[0], -1, attention_mask.shape[-1])[:, 0].sum(-1)
        return decode_attention(Q, K, V, past_key_value[0], past_key_value[1], lens)

    cls.compute_for_token_gen = compute_for_token_gen
    _log('decode attention kernel installed')
