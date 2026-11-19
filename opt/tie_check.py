# Top-2 logprobs at one step of one benchmark sequence, with host sampling.
#   python opt/tie_check.py --batch 4 --seq-len 8192 --seq 2 --step 3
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
    p = config_args(128, ['cpu'])
    p.add_argument('--seq', type=int, default=0)
    p.add_argument('--natural', action='store_true', help='use the bench check prompt')
    p.add_argument('--step', type=int, required=True)
    args = p.parse_args()
    args.sampler = 'cpu'
    tag = config_tag(args.batch, args.seq_len, args.tp, 'cpu', args.gen)
    os.environ.setdefault('NEURON_COMPILED_ARTIFACTS', f'{WORK}/cache/compiled/{tag}')
    llm = build_llm(args, neuron_override('cpu'))

    from vllm import SamplingParams

    if args.natural:
        prompts = ['The capital of France is']
    else:
        prompts = random_prompts(llm, args.batch, args.seq_len - args.gen)
    sp = SamplingParams(max_tokens=args.step + 2, temperature=0.0, ignore_eos=True, logprobs=3)
    out = llm.generate(prompts, sp, use_tqdm=False)[args.seq].outputs[0]
    for i in range(min(len(out.logprobs), args.step + 2)):
        top = sorted(out.logprobs[i].items(), key=lambda kv: -kv[1].logprob)[:2]
        gap = top[0][1].logprob - top[1][1].logprob
        print(
            f'[tie] step {i}: chosen {out.token_ids[i]} top2 '
            f'{[(t, round(lp.logprob, 5)) for t, lp in top]} gap {gap:.6f}',
            flush=True,
        )
