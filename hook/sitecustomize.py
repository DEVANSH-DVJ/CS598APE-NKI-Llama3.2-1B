# With OPT_KERNELS set, applies patches.py when NxDI modules load (also in vLLM's engine).
import os

if os.environ.get('OPT_KERNELS'):
    os.environ.setdefault('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn1')
    import importlib.abc
    import importlib.util
    import sys

    TARGETS = {
        'neuronx_distributed_inference.modules.attention.attention_base',
        'neuronx_distributed_inference.models.model_wrapper',
        'neuronx_distributed_inference.models.llama.modeling_llama',
        'vllm_neuron.worker.neuronx_distributed_model_loader',
        'neuronx_distributed_inference.modules.kvcache.kv_cache_manager',
    }

    class PatchAfterLoad(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name not in TARGETS:
                return None
            sys.meta_path.remove(self)
            try:
                spec = importlib.util.find_spec(name)
            finally:
                sys.meta_path.insert(0, self)
            exec_module = spec.loader.exec_module

            def exec_and_patch(module):
                exec_module(module)
                from hook import patches

                patches.apply(name, module)

            spec.loader.exec_module = exec_and_patch
            return spec

    sys.meta_path.insert(0, PatchAfterLoad())
