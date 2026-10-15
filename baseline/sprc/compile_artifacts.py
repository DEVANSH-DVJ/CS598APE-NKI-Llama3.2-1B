# Compile a trn1 build of Llama 3.2 1B on a CPU node from the neuron_config.json that vllm-neuron
# writes into NEURON_COMPILED_ARTIFACTS on the instance before it compiles.
#   python compile_artifacts.py CONFIG_DIR OUT_DIR --model MODEL_DIR [--debug] [--no-modular-flow]
# OUT_DIR (model.pt + neuron_config.json) is what vllm-neuron loads via NEURON_COMPILED_ARTIFACTS,
# built as its _compile_and_load_model() does: NeuronLlamaForCausalLM(model, config).compile(out).
import argparse
import os
import time

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('config_dir')
    p.add_argument('out_dir')
    p.add_argument('--model', required=True)
    p.add_argument(
        '--debug', action='store_true', help='profiling build: the debug env vars capture.py sets'
    )
    p.add_argument(
        '--no-modular-flow',
        action='store_true',
        help='compile the prefill graph with layer outlining off (same flags otherwise) so its '
        'instructions keep module labels; for attribution only, slower than the real build',
    )
    args = p.parse_args()

    os.environ['NEURON_PLATFORM_TARGET_OVERRIDE'] = 'trn1'  # no Neuron device here to detect
    if args.debug:
        os.environ.update(XLA_IR_DEBUG='1', XLA_HLO_DEBUG='1', NEURON_FRAMEWORK_DEBUG='1')

    from neuronx_distributed_inference.models.llama.modeling_llama import NeuronLlamaForCausalLM

    config = NeuronLlamaForCausalLM.get_config_cls().load(args.config_dir)
    model = NeuronLlamaForCausalLM(args.model, config)
    if args.no_modular_flow:
        for w in model.models:
            if w.tag == 'context_encoding_model':
                w.compiler_args = w.compiler_args.replace(
                    '--modular-flow-mac-threshold=10',
                    '--modular-flow-mac-threshold=1000000000000000 --recursive-layer-det=false',
                )
                print(f'[compile] prefill args: {w.compiler_args}', flush=True)
    t = time.time()
    model.compile(args.out_dir)
    print(f'[compile] {args.out_dir} done in {time.time() - t:.0f}s', flush=True)
