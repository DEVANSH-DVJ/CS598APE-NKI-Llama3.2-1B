# NxDI patches by the OPT_KERNELS atoms of bench/variants.txt.
import os
import sys

ENABLED = set(filter(None, os.environ.get('OPT_KERNELS', '').split(',')))


def log(msg):
    print(f'[hook] {msg}', file=sys.stderr, flush=True)


def apply(name, module):
    if name.endswith('attention.attention_base'):
        cls = module.NeuronAttentionBase
        if 'attn' in ENABLED:
            patch_decode_attention(cls)
        if 'attncte' in ENABLED:
            patch_prefill_attention(cls, module.FlashAttentionStrategy)
        if ENABLED & {'qkv', 'oproj'}:
            patch_attention_projections(cls)
        if 'kvwrite' in ENABLED:
            patch_prefill_k_layout(cls)

    if name.endswith('llama.modeling_llama'):
        if 'qkv' in ENABLED:
            patch_qkv_rmsnorm(module.NeuronLlamaDecoderLayer)
        if ENABLED & {'mlp', 'mlpcte'}:
            patch_mlp(module.NeuronLlamaMLP, 'mlp' in ENABLED, 'mlpcte' in ENABLED)
        if 'lmhead' in ENABLED:
            patch_lm_head(module.NeuronLlamaModel)

    if name.endswith('kvcache.kv_cache_manager') and 'kvwrite' in ENABLED:
        patch_prefill_kv_write(module.KVCacheManager)
    if name.endswith('models.model_wrapper') and 'cc' in ENABLED:
        patch_compiler_args(module)
    if name.endswith('neuronx_distributed_model_loader') and 'cpusampler' in ENABLED:
        from vllm.v1.sample.sampler import Sampler

        module.Sampler = Sampler
        log('host sampler class restored')


def patch_mlp(cls, decode, prefill):
    from neuronx_distributed.parallel_layers.mappings import (
        reduce_from_tensor_model_parallel_region,
    )

    original = cls.forward

    def forward(self, x, rmsnorm=None, residual=None, adapter_ids=None):
        if not self.mlp_kernel_enabled:
            raise RuntimeError('mlp and mlpcte patches need mlp_kernel_enabled')
        B, S, H = x.shape
        small = B * S <= 128
        if not (decode if small else prefill):
            return original(self, x, rmsnorm, residual, adapter_ids)
        assert not self.sequence_parallel_enabled and residual is None

        # decode: our decode MLP
        if small:
            from kernels.model.decode_mlp import decode_mlp

            h = rmsnorm(x) if rmsnorm is not None else x
            y = decode_mlp(
                h.reshape(B * S, H).t().contiguous(),
                self.gate_proj.weight.data,
                self.up_proj.weight.data,
                self.down_proj.weight.data,
            ).reshape(B, S, H)
        # prefill: our prefill MLP, RMSNorm fused
        else:
            if rmsnorm is None or B * S % 512:
                raise RuntimeError('mlpcte patch needs the fused RMSNorm and 512n tokens')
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
    log('MLP kernels installed')


def patch_lm_head(cls):
    from neuronx_distributed.parallel_layers.mappings import _gather_along_dim
    from neuronx_distributed_inference.modules.attention.utils import (
        transpose_parallel_linear_layer,
    )

    init_model = cls.init_model

    def init(self, config):
        init_model(self, config)
        lm_head = self.lm_head
        if not self.on_device_sampling or lm_head.gather_output or getattr(lm_head, 'pad_size', 0):
            raise RuntimeError('lmhead patch needs on-device sampling and an unpadded vocab split')
        if config.neuron_config.on_device_sampling_config.do_sample:
            raise RuntimeError('lmhead patch samples greedily only, set do_sample to false')
        # weight [H, V/tp], the kernel's layout
        lm_head.weight = transpose_parallel_linear_layer(lm_head.weight)
        # final norm as its weight only: the argmax ignores the positive RMS scale
        norm = self.norm
        norm.forward = lambda h: h

        def forward(h):
            from kernels.model.decode_lmhead import decode_lmhead_torch

            B, S, H = h.shape
            assert S == 1, h.shape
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
    log('LM head greedy kernel installed')


def patch_attention_projections(cls):
    import torch
    from neuronx_distributed.parallel_layers.mappings import (
        reduce_from_tensor_model_parallel_region,
    )
    from neuronx_distributed_inference.modules.attention.utils import (
        transpose_parallel_linear_layer,
    )

    init_gqa_properties = cls.init_gqa_properties
    original = cls.prep_qkv_tensors

    def init(self):
        init_gqa_properties(self)
        if self.cp_degree > 1 or self.sequence_parallel_enabled:
            raise RuntimeError('qkv and oproj patches need no context or sequence parallelism')
        if 'qkv' in ENABLED:
            transpose_qkv(self.qkv_proj)
        if 'oproj' in ENABLED:
            transpose_oproj(self.o_proj)

    def transpose_qkv(proj):
        if proj.fused_qkv or proj.qkv_kernel_enabled or proj.bias:
            raise RuntimeError('qkv patch needs separate, unbiased q, k, v projections')
        linears = (proj.q_proj, proj.k_proj, proj.v_proj)
        # weights [H, N], the kernel's layout
        for linear in linears:
            linear.weight = transpose_parallel_linear_layer(linear.weight)

        def forward(hidden_states, rmsnorm=None, adapter_ids=None, residual=None, **kwargs):
            # prefill: plain matmuls on the [H, N] weights
            assert rmsnorm is None, 'prefill takes the normed input'
            return (*(torch.matmul(hidden_states, w.weight) for w in linears), residual)

        proj.forward = forward

    def transpose_oproj(proj):
        if proj.out_proj_kernel_enabled or proj.bias:
            raise RuntimeError('oproj patch needs an unbiased O projection without its kernel')
        linear = proj.o_proj
        # weight [NQ, H], the kernel's layout
        linear.weight = transpose_parallel_linear_layer(linear.weight)

        def forward(attention_output, adapter_ids=None):
            from kernels.model.decode_oproj import decode_oproj_torch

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
        if 'qkv' not in ENABLED or hidden_states.shape[1] != 1:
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

        usable = (
            rmsnorm is not None
            and rmsnorm.variance_epsilon == EPS
            and residual is None
            and not skip_rope
            and not use_polar_compatible_rope
            and not self.use_qk_norm
            and self.q_layernorm is None
            and self.k_layernorm is None
            and self.head_dim == 64
        )
        if not usable:
            raise RuntimeError('qkv patch needs one Llama 3.2 1B token with the fused RMSNorm')
        if cos_cache is None or sin_cache is None:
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
    log('attention projection kernels installed')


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
    log('decode input RMSNorm moved into the QKV kernel')


def patch_compiler_args(mod):
    # graph tag -> its ';'-separated rules
    rules = {
        mod.TOKEN_GENERATION_MODEL_TAG: os.environ.get('OPT_TKG_CC', ''),
        mod.CONTEXT_ENCODING_MODEL_TAG: os.environ.get('OPT_CTE_CC', ''),
    }
    init = mod.ModelWrapper.__init__

    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if self.tag not in rules:
            return
        for r in filter(str.strip, rules[self.tag].split(';')):
            if r.startswith('+'):
                self.compiler_args += ' ' + r[1:] + ' '
            else:
                old, new = r.split('=>')
                assert old in self.compiler_args, f'{old!r} not in {self.compiler_args!r}'
                self.compiler_args = self.compiler_args.replace(old, new)
        log(f'{self.tag} compiler args: {self.compiler_args}')

    mod.ModelWrapper.__init__ = __init__


def patch_decode_attention(cls):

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
            raise RuntimeError('attn patch needs k_cache_transposed and one Llama 3.2 1B token')
        from kernels.model.decode_attn import decode_attn_torch

        lens = attention_mask.reshape(Q.shape[0], -1, attention_mask.shape[-1])[:, 0].sum(-1)
        return decode_attn_torch(Q, K, V, past_key_value[0], past_key_value[1], lens)

    cls.compute_for_token_gen = compute_for_token_gen
    log('decode attention kernel installed')


def patch_prefill_attention(cls, strategies):
    original = cls.perform_prefill

    def perform_prefill(self, Q, K, V, q_len, bsz, attention_mask):
        strategy = self.get_flash_attention_strategy(q_len, attention_mask is not None)
        # contexts the stack leaves to the compiler
        if strategy == strategies.NONE:
            return original(self, Q, K, V, q_len, bsz, attention_mask)
        usable = (
            strategy == strategies.UNSHARDED_KERNEL
            and attention_mask is not None
            and bsz == 1
            and q_len % 512 == 0
            and self.head_dim == 64
            and self.cp_degree == 1
            and self.get_learned_sinks() is None
            and not self.sliding_window
        )
        if not usable:
            raise RuntimeError(
                'attncte patch needs one causal Llama 3.2 1B sequence of 512n tokens'
            )
        from kernels.model.prefill_attn import prefill_attn_torch

        return prefill_attn_torch(Q[0], K[0], V[0])[None], strategy

    cls.perform_prefill = perform_prefill
    log('prefill attention kernel installed')


def patch_prefill_kv_write(cls):
    original = cls.update_kv_by_layer_id

    def update_kv_by_layer_id(self, idx, is_for_context_encoding, *args, **kwargs):
        nc = self.neuron_config
        if not nc.k_cache_transposed:
            raise RuntimeError('kvwrite patch needs k_cache_transposed')
        if not is_for_context_encoding:
            return original(self, idx, is_for_context_encoding, *args, **kwargs)
        k_cache = self._fetch_cache(idx, kwargs.get('kvcache_buffer'))[0]
        kv = args[2] if len(args) > 2 else kwargs['kv_per_layer']
        latest_k = kv[0]
        if latest_k.shape[-1] == k_cache.shape[2]:
            # prefill K left in [B, H, S, D] by patch_prefill_k_layout: transpose it here
            if latest_k.shape[2] != k_cache.shape[3]:
                raise RuntimeError('kvwrite patch needs a prefill of the max sequence length')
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
        # full-length prefill: the constant-index write is layout-agnostic, avoid the dynamic one
        nc.k_cache_transposed = False
        try:
            return original(self, idx, is_for_context_encoding, *args, **kwargs)
        finally:
            nc.k_cache_transposed = True

    cls.update_kv_by_layer_id = update_kv_by_layer_id
    log('prefill KV write patch installed')


def patch_prefill_k_layout(cls):
    original = cls.forward

    def forward(self, hidden_states, *args, **kwargs):
        if not self.k_cache_transposed:
            raise RuntimeError('kvwrite patch needs k_cache_transposed')
        if hidden_states.shape[1] == 1:
            return original(self, hidden_states, *args, **kwargs)
        # skip NxDI's K permute in prefill; the cache write transposes K with k_transpose
        self.k_cache_transposed = False
        try:
            return original(self, hidden_states, *args, **kwargs)
        finally:
            self.k_cache_transposed = True

    cls.forward = forward
    log('prefill K layout patch installed')
