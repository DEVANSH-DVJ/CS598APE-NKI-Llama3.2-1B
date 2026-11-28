# System and device profile of one configuration: one prefill and a few decode steps.
import os

from bench.common import (
    COMPILED,
    DATA_DIR,
    DEBUG_ENV,
    build_llm,
    config_args,
    config_tag,
    random_prompts,
    variant_override,
)

# generated tokens of a profiled run
GEN_PROFILE = 8

if __name__ == '__main__':
    # parse the config
    args = config_args().parse_args()
    tag = config_tag(args.batch, args.seq_len, args.variant)
    override = variant_override(args.variant)

    # profile into the profiles dir
    out = f'{DATA_DIR}/profiles/{tag}'
    os.environ.update(
        DEBUG_ENV,
        NEURON_COMPILED_ARTIFACTS=f'{COMPILED}/prof_{tag}',
        NEURON_RT_INSPECT_ENABLE='1',
        NEURON_RT_INSPECT_SYSTEM_PROFILE='1',
        NEURON_RT_INSPECT_DEVICE_PROFILE='1',
        NEURON_RT_INSPECT_OUTPUT_DIR=out,
        # room for a full prefill trace
        NEURON_RT_PROFILE_BUF_INSTRUCTION_MB='512',
    )

    # build the engine for this config
    llm = build_llm(args.batch, args.seq_len, override)

    from vllm import SamplingParams

    # generate greedily from random prompts
    prompts = random_prompts(llm, args.batch, args.seq_len - GEN_PROFILE)
    params = SamplingParams(max_tokens=GEN_PROFILE, temperature=0.0, ignore_eos=True)
    llm.generate(prompts, params, use_tqdm=False)
    print(f'[capture] wrote {out}', flush=True)
