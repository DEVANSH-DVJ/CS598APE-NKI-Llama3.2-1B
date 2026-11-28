# Compile a build from its neuron_config.json, on any x86 host with enough memory.
import argparse
import os
import re
import tempfile
import time

from bench.common import COMPILED, COMPILED_BY, DEBUG_ENV, MODEL, TP, variant_override

if __name__ == '__main__':
    # parse the arguments
    parser = argparse.ArgumentParser()
    parser.add_argument(
        'tag', help='build dir under $DATA_DIR/cache/compiled holding neuron_config.json'
    )
    args = parser.parse_args()
    out = f'{COMPILED}/{args.tag}'

    # parse the build tag
    tag_match = re.fullmatch(rf'(prof_)?b\d+_s\d+(_g\d+)?_tp{TP}(_(?P<variant>.+))?', args.tag)
    if not tag_match:
        raise SystemExit(f'[compile] {args.tag}: not a build tag')

    # the runtime library must load, even with no device
    lib_dirs = [*os.environ['LD_LIBRARY_PATH'].split(':'), '/opt/aws/neuron/lib']
    if not any(lib_dir and os.path.exists(f'{lib_dir}/libnrt.so.1') for lib_dir in lib_dirs):
        raise SystemExit(
            '[compile] libnrt.so.1 not found: copy it from a Neuron host to $DATA_DIR/lib'
        )
    os.environ['NEURON_INTERNAL_SKIP_LIBNRT_CHECK'] = '1'

    # set the profiling and variant environment
    if tag_match[1]:
        os.environ.update(DEBUG_ENV)
    variant_override(tag_match['variant'] or 'baseline')

    # load the model with the build's config
    from neuronx_distributed_inference.models.llama.modeling_llama import NeuronLlamaForCausalLM

    config = NeuronLlamaForCausalLM.get_config_cls().load(out)
    model = NeuronLlamaForCausalLM(MODEL, config)

    # compile with a temp build dir and cwd per build
    with tempfile.TemporaryDirectory(prefix=f'compile_{args.tag}_') as tmp:
        os.environ['BASE_COMPILE_WORK_DIR'] = f'{tmp}/build/'
        os.chdir(tmp)
        start = time.time()
        model.compile(out)

    # mark the build as made by compile.py
    with open(f'{out}/{COMPILED_BY}', 'w') as f:
        f.write('compile.py\n')
    print(f'[compile] {out} done in {time.time() - start:.0f} s', flush=True)
