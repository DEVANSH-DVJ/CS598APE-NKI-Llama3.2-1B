# TTFT and TPOT of one configuration through vLLM + vllm-neuron (NxD Inference backend).
#   python bench.py --batch B --seq-len S [--sampler greedy] [--out X.json]
# Checks the output on a natural prompt, then times one-token (TTFT) and full requests (TPOT)
# on random-token prompts. Writes $WORK/results/<tag>.json; the build lives in
# $WORK/cache/compiled/<tag> unless NEURON_COMPILED_ARTIFACTS names another.
import json
import os
import statistics
import time

from common import WORK, build_llm, config_args, config_tag, neuron_override, random_prompts

if __name__ == '__main__':
    p = config_args(
        128,
        ['dynamic', 'greedy', 'cpu'],
        'dynamic: plugin default on-device top-k sampler; greedy: on-device argmax; '
        'cpu: host sampling',
    )
    p.add_argument('--reps', type=int, default=5)
    p.add_argument('--bucketing', action='store_true', help='keep NxDI default bucketing')
    p.add_argument('--out', default=None)
    args = p.parse_args()

    prompt_len = args.seq_len - args.gen
    tag = config_tag(
        args.batch, args.seq_len, args.tp, args.sampler, args.gen, args.bucketing, args.variant
    )
    override = neuron_override(args.sampler, args.bucketing) | args.override
    # NxDI loads whatever build is in this dir, whatever its config: one dir per tag.
    os.environ.setdefault('NEURON_COMPILED_ARTIFACTS', f'{WORK}/cache/compiled/{tag}')
    os.environ.setdefault('VLLM_NEURON_FRAMEWORK', 'neuronx-distributed-inference')

    t0 = time.time()
    llm = build_llm(args, override)
    init_s = time.time() - t0

    from vllm import SamplingParams

    # Correctness check before timing anything.
    check = llm.generate(
        ['The capital of France is'], SamplingParams(max_tokens=16, temperature=0.0)
    )
    check_text = check[0].outputs[0].text

    prompts = random_prompts(llm, args.batch, prompt_len)
    sp_first = SamplingParams(max_tokens=1, temperature=0.0, ignore_eos=True)
    sp_full = SamplingParams(max_tokens=args.gen, temperature=0.0, ignore_eos=True)

    tokens = []

    def timed(sp):
        t = time.perf_counter()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        dt = time.perf_counter() - t
        assert all(len(o.outputs[0].token_ids) == sp.max_tokens for o in outs)
        tokens[:] = [list(o.outputs[0].token_ids) for o in outs]
        return dt

    timed(sp_first), timed(sp_full)  # warmup
    first = [timed(sp_first) for _ in range(args.reps)]
    full = [timed(sp_full) for _ in range(args.reps)]
    ttft = statistics.median(first)
    e2e = statistics.median(full)
    tpot = (e2e - ttft) / (args.gen - 1)

    res = dict(
        tag=tag,
        batch=args.batch,
        seq_len=args.seq_len,
        prompt_len=prompt_len,
        gen=args.gen,
        tp=args.tp,
        bucketing=args.bucketing,
        sampler=args.sampler,
        variant=args.variant,
        override=args.override,
        init_s=round(init_s, 1),
        check_text=check_text,
        ttft_s=ttft,
        e2e_s=e2e,
        tpot_ms=tpot * 1e3,
        decode_tok_s=args.batch / tpot,
        output_tok_s=args.batch * args.gen / e2e,
        first_s=first,
        full_s=full,
        tokens=tokens,
    )
    summary = {k: v for k, v in res.items() if k not in ('first_s', 'full_s', 'tokens')}
    print('[bench]', json.dumps(summary), flush=True)
    out = args.out or f'{WORK}/results/{tag}.json'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        json.dump(res, f, indent=1)
