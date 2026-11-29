# Patches NxDI with the kernels named in NKI_KERNELS.
import importlib
import os

KNOWN = {
    'decode_attn',
    'decode_attn_v2',
    'decode_attn_v3',
    'prefill_attn',
    'decode_qkv',
    'decode_oproj',
    'prefill_mlp',
    'decode_lmhead',
    'kvwrite',
}


def apply(name, module):
    kernels = os.environ.get('NKI_KERNELS', '').split(',')
    assert set(kernels) <= KNOWN | {''}, kernels
    patched = PATCHES[name](module, kernels)
    print('[nxdi] patched:', name.rsplit('.', 1)[1], patched, flush=True)


def patch_attention_base(module, kernels):
    cls = module.NeuronAttentionBase
    patched = []
    for k in kernels:
        if k.startswith('decode_attn'):
            patch_decode_attn(cls, importlib.import_module(f'kernels.model.{k}'))
        elif k == 'prefill_attn':
            patch_prefill_attn(cls, module.FlashAttentionStrategy)
        elif k == 'decode_qkv':
            patch_qkv(cls)
        elif k == 'decode_oproj':
            patch_oproj(cls)
        elif k == 'kvwrite':
            patch_prefill_k_layout(cls)
        else:
            continue
        patched.append(k)
    return patched


def patch_modeling_llama(module, kernels):
    patched = []
    for k in kernels:
        if k == 'decode_qkv':
            patch_qkv_rmsnorm(module.NeuronLlamaDecoderLayer)
        elif k == 'prefill_mlp':
            patch_prefill_mlp(module.NeuronLlamaMLP)
        elif k == 'decode_lmhead':
            patch_lmhead(module.NeuronLlamaModel)
        else:
            continue
        patched.append(k)
    return patched


def patch_kv_cache_manager(module, kernels):
    if 'kvwrite' not in kernels:
        return []
    patch_prefill_kv_write(module.KVCacheManager)
    return ['kvwrite']


PATCHES = {
    'neuronx_distributed_inference.modules.attention.attention_base': patch_attention_base,
    'neuronx_distributed_inference.models.llama.modeling_llama': patch_modeling_llama,
    'neuronx_distributed_inference.modules.kvcache.kv_cache_manager': patch_kv_cache_manager,
}


def patch_decode_attn(cls, module):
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
        assert self.k_cache_transposed
        # sequence lengths from the mask
        lens = attention_mask.reshape(Q.shape[0], -1, attention_mask.shape[-1])[:, 0].sum(-1)
        return module.decode_attn_torch(Q, K, V, past_key_value[0], past_key_value[1], lens)

    cls.compute_for_token_gen = compute_for_token_gen


def patch_prefill_attn(cls, strategies):
    original = cls.perform_prefill

    def perform_prefill(self, Q, K, V, q_len, bsz, attention_mask):
        strategy = self.get_flash_attention_strategy(q_len, attention_mask is not None)
        # short prompts stay with the compiler
        if strategy == strategies.NONE:
            return original(self, Q, K, V, q_len, bsz, attention_mask)
        from kernels.model.prefill_attn import prefill_attn_torch

        return prefill_attn_torch(Q[0], K[0], V[0])[None], strategy

    cls.perform_prefill = perform_prefill


def patch_qkv(cls):
    import torch
    from neuronx_distributed_inference.modules.attention.utils import (
        transpose_parallel_linear_layer,
    )

    init_gqa_properties = cls.init_gqa_properties
    original = cls.prep_qkv_tensors

    def init(self):
        init_gqa_properties(self)
        proj = self.qkv_proj
        linears = (proj.q_proj, proj.k_proj, proj.v_proj)
        # weights [H, N], the kernel's layout
        for linear in linears:
            linear.weight = transpose_parallel_linear_layer(linear.weight)

        # prefill: plain matmuls on the [H, N] weights
        def forward(hidden_states, rmsnorm=None, adapter_ids=None, residual=None, **kwargs):
            return (*(torch.matmul(hidden_states, w.weight) for w in linears), residual)

        proj.forward = forward

    def prep_qkv_tensors(
        self,
        position_ids,
        hidden_states,
        past_key_value,
        adapter_ids=None,
        cos_cache=None,
        sin_cache=None,
        rmsnorm=None,
        skip_rope=False,
        residual=None,
        use_polar_compatible_rope=False,
    ):
        # prefill stays with NxDI
        if hidden_states.shape[1] != 1:
            return original(
                self,
                position_ids,
                hidden_states,
                past_key_value,
                adapter_ids,
                cos_cache,
                sin_cache,
                rmsnorm,
                skip_rope,
                residual,
                use_polar_compatible_rope,
            )
        from kernels.model.decode_qkv import EPS, decode_qkv_torch

        assert rmsnorm.variance_epsilon == EPS
        if cos_cache is None:
            cos_cache, sin_cache = self.rotary_emb(hidden_states, position_ids)
        proj = self.qkv_proj
        Q, K, V = decode_qkv_torch(
            hidden_states,
            rmsnorm.weight.data,
            proj.q_proj.weight.data,
            proj.k_proj.weight.data,
            proj.v_proj.weight.data,
            cos_cache,
            sin_cache,
        )
        return Q, K, V, cos_cache, sin_cache, residual

    cls.init_gqa_properties = init
    cls.prep_qkv_tensors = prep_qkv_tensors


def patch_qkv_rmsnorm(cls):
    original = cls.forward

    def forward(self, hidden_states, *args, **kwargs):
        if hidden_states.shape[1] != 1:
            return original(self, hidden_states, *args, **kwargs)
        # decode: the layer hands input_layernorm to the QKV kernel
        enabled = self.qkv_kernel_enabled
        self.qkv_kernel_enabled = True
        try:
            return original(self, hidden_states, *args, **kwargs)
        finally:
            self.qkv_kernel_enabled = enabled

    cls.forward = forward


def patch_oproj(cls):
    import torch
    from neuronx_distributed.parallel_layers.mappings import (
        reduce_from_tensor_model_parallel_region,
    )
    from neuronx_distributed_inference.modules.attention.utils import (
        transpose_parallel_linear_layer,
    )

    init_gqa_properties = cls.init_gqa_properties

    def init(self):
        init_gqa_properties(self)
        proj = self.o_proj
        linear = proj.o_proj
        # weight [NQ, H], the kernel's layout
        linear.weight = transpose_parallel_linear_layer(linear.weight)

        def forward(attention_output, adapter_ids=None):
            from kernels.model.decode_oproj import decode_oproj_torch

            # decode: our kernel, prefill: a plain matmul
            if attention_output.shape[1] == 1:
                y = decode_oproj_torch(attention_output, linear.weight.data)
            else:
                y = torch.matmul(attention_output, linear.weight)
            y = y.to(proj.rpl_reduce_dtype or y.dtype)
            y = reduce_from_tensor_model_parallel_region(
                y, process_group=proj.tensor_model_parallel_group
            )
            return y.to(attention_output.dtype)

        proj.forward = forward

    cls.init_gqa_properties = init


def patch_prefill_mlp(cls):
    from neuronx_distributed.parallel_layers.mappings import (
        reduce_from_tensor_model_parallel_region,
    )

    original = cls.forward

    def forward(self, x, rmsnorm=None, residual=None, adapter_ids=None):
        B, S, H = x.shape
        # decode stays with NxDI's MLP kernel
        if B * S <= 128:
            return original(self, x, rmsnorm, residual, adapter_ids)
        from kernels.model.prefill_mlp import prefill_mlp

        # gamma[p, k] = weight[k*128 + p]
        gamma = rmsnorm.weight.float().reshape(H // 128, 128).t().contiguous()
        y = prefill_mlp(
            x.reshape(B * S, H),
            gamma,
            self.gate_proj.weight.data,
            self.up_proj.weight.data,
            self.down_proj.weight.data,
            rmsnorm.variance_epsilon,
        ).reshape(B, S, H)
        y = reduce_from_tensor_model_parallel_region(
            y, process_group=self.tensor_model_parallel_group
        )
        return (y, None)

    cls.forward = forward


def patch_lmhead(cls):
    from neuronx_distributed.parallel_layers.mappings import _gather_along_dim
    from neuronx_distributed_inference.modules.attention.utils import (
        transpose_parallel_linear_layer,
    )

    init_model = cls.init_model

    def init(self, config):
        init_model(self, config)
        lm_head, norm = self.lm_head, self.norm
        # weight [H, V/tp], the kernel's layout
        lm_head.weight = transpose_parallel_linear_layer(lm_head.weight)
        # norm folds into lm_head, argmax ignores the RMS scale
        norm.forward = lambda h: h

        def forward(h):
            from kernels.model.decode_lmhead import decode_lmhead_torch

            B, _, H = h.shape
            x = (h.reshape(B, H) * norm.weight.data).to(h.dtype)
            return decode_lmhead_torch(x, lm_head.weight.data)[:, None, :]

        lm_head.forward = forward

    def _sample_on_device(
        self, logits, sampling_params, is_for_speculation, is_for_context_encoding
    ):
        from kernels.model.decode_lmhead import greedy_tokens

        # every rank's (value, index) rows, then the greedy token
        parts = _gather_along_dim(
            logits[:, -1, :], partition_dim=1, process_group=self.lm_head.tensor_parallel_group
        )
        tokens = greedy_tokens(parts, self.lm_head.weight.shape[1])
        # keeps sampling_params a graph input
        return tokens + (sampling_params[0, 0] * 0).to(tokens.dtype)

    cls.init_model = init
    cls._sample_on_device = _sample_on_device


def patch_prefill_k_layout(cls):
    original = cls.forward

    def forward(self, hidden_states, *args, **kwargs):
        assert self.k_cache_transposed
        if hidden_states.shape[1] == 1:
            return original(self, hidden_states, *args, **kwargs)
        # prefill: K left untransposed for k_transpose
        self.k_cache_transposed = False
        try:
            return original(self, hidden_states, *args, **kwargs)
        finally:
            self.k_cache_transposed = True

    cls.forward = forward


def patch_prefill_kv_write(cls):
    original = cls.update_kv_by_layer_id

    def update_kv_by_layer_id(self, idx, is_for_context_encoding, *args, **kwargs):
        nc = self.neuron_config
        assert nc.k_cache_transposed
        if not is_for_context_encoding:
            return original(self, idx, is_for_context_encoding, *args, **kwargs)
        k_cache = self._fetch_cache(idx, kwargs.get('kvcache_buffer'))[0]
        kv = args[2] if len(args) > 2 else kwargs['kv_per_layer']
        latest_k = kv[0]
        # prefill K [B, H, S, D]: transpose it with our kernel
        if latest_k.shape[-1] == k_cache.shape[2]:
            assert latest_k.shape[2] == k_cache.shape[3], 'needs a max-length prefill'
            from kernels.model.k_transpose import k_transpose

            B, H, S, D = latest_k.shape
            latest_k = k_transpose(latest_k.reshape(B * H, S, D)).reshape(B, H, D, S)
            kv = (latest_k, kv[1])
            if len(args) > 2:
                args = args[:2] + (kv,) + args[3:]
            else:
                kwargs['kv_per_layer'] = kv
        if latest_k.shape[-1] != k_cache.shape[-1]:
            return original(self, idx, is_for_context_encoding, *args, **kwargs)
        # full-length write: constant index, layout-agnostic
        nc.k_cache_transposed = False
        try:
            return original(self, idx, is_for_context_encoding, *args, **kwargs)
        finally:
            nc.k_cache_transposed = True

    cls.update_kv_by_layer_id = update_kv_by_layer_id
