# System and device profile (NTFF) of one configuration: one prefill and a few decode steps.
#   python capture.py --batch B --seq-len S [--sampler greedy] [--suffix _noflow]
#                     [--buf INSTRUCTION=512]
# Runs its own build, $WORK/cache/compiled/prof_<tag>, with debug metadata on; times come from
# bench.py only. Writes $WORK/profiles/<tag>[_<type><MB>]/.
import os

from common import WORK, build_llm, config_args, config_tag, neuron_override, random_prompts

if __name__ == '__main__':
    p = config_args(8, ['dynamic', 'greedy'])
    p.add_argument(
        '--suffix', default='', help='variant tag, e.g. _noflow for a build compiled on sprc'
    )
    p.add_argument(
        '--buf',
        action='append',
        default=[],
        metavar='TYPE=MB',
        help='runtime profile buffer size (NEURON_RT_PROFILE_BUF_<TYPE>_MB); '
        'the profile dir gets a _<type><MB> suffix',
    )
    args = p.parse_args()

    tag = (
        config_tag(args.batch, args.seq_len, args.tp, args.sampler, variant=args.variant)
        + args.suffix
    )
    out_tag = tag
    for b in args.buf:
        kind, mb = b.split('=')
        os.environ[f'NEURON_RT_PROFILE_BUF_{kind.upper()}_MB'] = mb
        out_tag += f'_{kind.lower()}{mb}'
    override = neuron_override(args.sampler) | args.override
    out = f'{WORK}/profiles/{out_tag}'
    os.environ.update(
        VLLM_NEURON_FRAMEWORK='neuronx-distributed-inference',
        NEURON_COMPILED_ARTIFACTS=f'{WORK}/cache/compiled/prof_{tag}',
        XLA_IR_DEBUG='1',
        XLA_HLO_DEBUG='1',
        NEURON_FRAMEWORK_DEBUG='1',
        NEURON_RT_INSPECT_ENABLE='1',
        NEURON_RT_INSPECT_SYSTEM_PROFILE='1',
        NEURON_RT_INSPECT_DEVICE_PROFILE='1',
        NEURON_RT_INSPECT_OUTPUT_DIR=out,
    )

    llm = build_llm(args, override)

    from vllm import SamplingParams

    prompts = random_prompts(llm, args.batch, args.seq_len - args.gen)
    sp = SamplingParams(max_tokens=args.gen, temperature=0.0, ignore_eos=True)
    llm.generate(prompts, sp, use_tqdm=False)
    print(f'[profile] wrote {out}', flush=True)
