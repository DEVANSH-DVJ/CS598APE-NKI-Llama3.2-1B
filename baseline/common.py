# Shared by bench.py, capture.py and analyze.py: state dir, config args and tags, engine, prompts.
# vllm is imported only inside build_llm and random_prompts, after the caller has set the Neuron
# environment variables.
import argparse
import json
import os
import random

# State dir on the instance: models, caches, profiles, analysis, results.
WORK = os.environ.get('WORK') or os.path.expanduser('~')


def config_args(gen, samplers, sampler_help=None):
    """Parser with the arguments that pick one configuration."""
    p = argparse.ArgumentParser()
    p.add_argument('--model', default=f'{WORK}/models/Llama-3.2-1B')
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--seq-len', type=int, default=1024, help='max_model_len = prompt + generated')
    p.add_argument('--gen', type=int, default=gen, help='generated tokens per request')
    p.add_argument('--tp', type=int, default=2)
    p.add_argument('--sampler', choices=samplers, default='dynamic', help=sampler_help)
    p.add_argument(
        '--override',
        type=json.loads,
        default={},
        help='JSON merged into override_neuron_config, e.g. \'{"top_k_kernel_enabled": true}\'',
    )
    p.add_argument(
        '--variant', default='', help='suffix for the tag (and build dir) of an override'
    )
    return p


def config_tag(batch, seq_len, tp, sampler, gen=None, bucketing=False, variant=''):
    """b<batch>_s<context>[_g<gen>]_tp<tp>[_bkt][_<sampler>][_<variant>]; gen marks a bench run."""
    tag = f'b{batch}_s{seq_len}' + (f'_g{gen}' if gen else '') + f'_tp{tp}'
    tag += '_bkt' if bucketing else ''
    tag += '' if sampler == 'dynamic' else f'_{sampler}'
    return tag + (f'_{variant}' if variant else '')


def neuron_override(sampler, bucketing=False):
    """override_neuron_config for a sampler; 'cpu' also turns on-device sampling off."""
    override = dict(enable_bucketing=bucketing)
    if sampler == 'greedy':
        override['on_device_sampling_config'] = dict(dynamic=False, do_sample=False)
    if sampler == 'cpu':
        os.environ['NEURON_ON_DEVICE_SAMPLING_DISABLED'] = '1'
        override['on_device_sampling_config'] = None
    return override


def build_llm(args, override):
    """vLLM engine for the configuration in args (from config_args)."""
    from vllm import LLM

    return LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        max_num_seqs=args.batch,
        max_model_len=args.seq_len,
        enable_prefix_caching=False,
        additional_config=dict(override_neuron_config=override),
    )


def random_prompts(llm, batch, prompt_len):
    """batch prompts of prompt_len random token ids, seeded."""
    from vllm.inputs import TokensPrompt

    rng = random.Random(0)
    vocab = llm.get_tokenizer().vocab_size
    return [
        TokensPrompt(
            prompt_token_ids=[rng.randrange(1000, vocab - 1000) for _ in range(prompt_len)]
        )
        for _ in range(batch)
    ]
