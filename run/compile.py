# Compile one cell into data/neffs/ without vLLM or a device; engine.build loads it.
import os
import sys
import tempfile
import time

import engine

if __name__ == '__main__':
    config = sys.argv[1]
    batch = int(sys.argv[2])
    seq_len = int(sys.argv[3])
    out = engine.build_dir(config, batch, seq_len)
    override = engine.setup(config, batch, seq_len, out)
    # load libnrt with no device
    os.environ['NEURON_INTERNAL_SKIP_LIBNRT_CHECK'] = '1'
    from neuronx_distributed_inference.models.config import OnDeviceSamplingConfig
    from neuronx_distributed_inference.models.llama.modeling_llama import NeuronLlamaForCausalLM
    from neuronx_distributed_inference.utils.hf_adapter import load_pretrained_config

    # vllm-neuron's defaults: no block KV, one block per sequence
    neuron_config = {
        'tp_degree': engine.TP,
        'ctx_batch_size': 1,
        'batch_size': batch,
        'max_context_length': seq_len,
        'seq_len': seq_len,
        'is_continuous_batching': batch > 1,
        'quantized': False,
        'torch_dtype': 'bfloat16',
        'padding_side': 'right',
        'on_device_sampling_config': OnDeviceSamplingConfig(dynamic=True, deterministic=False),
        'lora_config': None,
        'pa_num_blocks': batch,
        'pa_block_size': seq_len,
        'is_block_kv_layout': False,
        'is_prefix_caching': False,
        **override,
    }
    cls = NeuronLlamaForCausalLM
    model_config = cls.get_config_cls()(
        cls.get_neuron_config_cls()(**neuron_config),
        load_config=load_pretrained_config(engine.MODEL),
    )

    # compile as vllm-neuron does, in a private cwd
    start = time.time()
    with tempfile.TemporaryDirectory(prefix='compile_') as tmp:
        os.chdir(tmp)
        os.environ['BASE_COMPILE_WORK_DIR'] = f'{tmp}/build/'
        cls(engine.MODEL, model_config).compile(out)
    print(f'[compile] {out} done in {time.time() - start:.0f} s', flush=True)
