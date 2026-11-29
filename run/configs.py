# config -> (NxDI override, our kernels patched in)

# greedy sampling on NxDI's top-k kernel
NXDI_TOPK = {
    # sample on the NeuronCores
    'on_device_sampling_config': {
        # sampling params set per request
        'dynamic': True,
        # greedy, no random sampling
        'do_sample': False,
        # top-k over 256 candidates
        'global_topk': 256,
        # use NxDI's top-k kernel
        'top_k_kernel_enabled': True,
    }
}
NXDI_TUNED = {
    **NXDI_TOPK,
    # K cache stored transposed
    'k_cache_transposed': True,
}
LMHEAD = {
    **NXDI_TUNED,
    # keep lm_head [H,V] for our kernel
    'weights_to_skip_layout_optimization': ['.*lm_head.*'],
}
OURS = {
    **NXDI_TUNED,
    # keep lm_head and attention weights for our kernels
    'weights_to_skip_layout_optimization': ['.*lm_head.*', '.*self_attn.*'],
}
MLP = {
    **NXDI_TUNED,
    # use NxDI's MLP kernel
    'mlp_kernel_enabled': True,
}

CONFIGS = {
    'nxdi-default': ({}, []),
    'nxdi-topk': (NXDI_TOPK, []),
    'nxdi-tuned': (NXDI_TUNED, []),
    'attn': (NXDI_TUNED, ['decode_attn']),
    'attn-prefill': (NXDI_TUNED, ['decode_attn', 'prefill_attn']),
    'lmhead': (LMHEAD, ['decode_attn', 'prefill_attn', 'decode_lmhead']),
    'ours': (OURS, ['decode_attn', 'prefill_attn', 'decode_lmhead', 'decode_qkv', 'decode_oproj']),
    'ours-kvwrite': (
        OURS,
        ['decode_attn', 'prefill_attn', 'decode_lmhead', 'decode_qkv', 'decode_oproj', 'kvwrite'],
    ),
    'mlp': (MLP, ['decode_attn', 'prefill_attn', 'prefill_mlp']),
    'attn-v2': (NXDI_TUNED, ['decode_attn_v2']),
    'attn-v3': (NXDI_TUNED, ['decode_attn_v3']),
}
