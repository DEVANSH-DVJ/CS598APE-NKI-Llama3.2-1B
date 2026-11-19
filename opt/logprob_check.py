# Greedy decode with host sampling, top-2 logprobs per step (compare with logprob_compare.py).
#   OPT_KERNELS=cpusampler python opt/logprob_check.py --batch 4 --seq-len 8192 --out X.json
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'baseline'))

from common import (  # noqa: E402
    WORK,
    build_llm,
    config_args,
    config_tag,
    neuron_override,
    random_prompts,
)

if __name__ == '__main__':
    p = config_args(64, ['cpu'])
    p.add_argument('--out', required=True)
    args = p.parse_args()
    args.sampler = 'cpu'
    tag = config_tag(args.batch, args.seq_len, args.tp, 'cpu', args.gen, variant=args.variant)
    os.environ.setdefault('NEURON_COMPILED_ARTIFACTS', f'{WORK}/cache/compiled/{tag}')
    override = {k: v for k, v in args.override.items() if k != 'on_device_sampling_config'}
    llm = build_llm(args, neuron_override('cpu') | override)

    from vllm import SamplingParams

    prompts = random_prompts(llm, args.batch, args.seq_len - args.gen)
    sp = SamplingParams(max_tokens=args.gen, temperature=0.0, ignore_eos=True, logprobs=2)
    res = []
    for o in llm.generate(prompts, sp, use_tqdm=False):
        out = o.outputs[0]
        steps = []
        for t, lp in zip(out.token_ids, out.logprobs):
            top = sorted(lp.items(), key=lambda kv: -kv[1].logprob)[:2]
            steps.append([t, [[i, v.logprob] for i, v in top]])
        res.append(steps)
    with open(args.out, 'w') as f:
        json.dump(dict(tag=tag, override=args.override, seqs=res), f)
    print(f'[logprob] wrote {args.out}', flush=True)
