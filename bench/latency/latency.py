# TTFT and TPOT of one configuration through vLLM on NxDI, as a latency.csv row.
import hashlib
import json
import os
import statistics
import time

from bench.common import (
    COMPILED,
    COMPILED_BY,
    GEN,
    ROOT,
    build_llm,
    config_args,
    config_tag,
    random_prompts,
    variant_override,
    write_rows,
)

# timed calls of each kind, after one warm-up call each
REPS = 5

# Unicode punctuation to its ASCII spelling
ASCII = str.maketrans(
    {
        '\u2018': "'",
        '\u2019': "'",
        '\u201c': '"',
        '\u201d': '"',
        '\u2013': '-',
        '\u2014': '--',
        '\u2026': '...',
    }
)

if __name__ == '__main__':
    # parse the arguments
    parser = config_args()
    parser.add_argument('--out', default=f'{ROOT}/results', help='directory of latency.csv')
    args = parser.parse_args()

    # build the engine for this config
    tag = config_tag(args.batch, args.seq_len, args.variant, GEN)
    override = variant_override(args.variant)
    build = f'{COMPILED}/{tag}'
    os.environ['NEURON_COMPILED_ARTIFACTS'] = build
    llm = build_llm(args.batch, args.seq_len, override)

    # vllm-neuron compiles a build that compile.py did not
    marker = f'{build}/{COMPILED_BY}'
    compiled_by = 'compile.py' if os.path.exists(marker) else 'vllm-neuron'

    from vllm import SamplingParams

    # greedy continuation of a known prompt, before any timing
    check = llm.generate(
        ['The capital of France is'], SamplingParams(max_tokens=16, temperature=0.0)
    )
    france = ' '.join(check[0].outputs[0].text.translate(ASCII).split())

    # random prompts, sampled for 1 or GEN tokens
    prompts = random_prompts(llm, args.batch, args.seq_len - GEN)
    first_params = SamplingParams(max_tokens=1, temperature=0.0, ignore_eos=True)
    full_params = SamplingParams(max_tokens=GEN, temperature=0.0, ignore_eos=True)
    tokens = []

    def timed(params):
        """Milliseconds of one generate call; keeps its tokens."""
        # time one generate call
        start = time.perf_counter()
        outs = llm.generate(prompts, params, use_tqdm=False)
        elapsed = time.perf_counter() - start

        # check and keep the generated tokens
        assert all(len(out.outputs[0].token_ids) == params.max_tokens for out in outs)
        tokens[:] = [list(out.outputs[0].token_ids) for out in outs]
        return elapsed * 1e3

    # warm up each kind once, then time REPS calls
    timed(first_params)
    timed(full_params)
    first = [timed(first_params) for _ in range(REPS)]
    full = [timed(full_params) for _ in range(REPS)]

    # TTFT is a 1-token call, TPOT the rest per token
    ttft = statistics.median(first)
    tpot = (statistics.median(full) - ttft) / (GEN - 1)

    # one latency.csv row
    ttft_calls = ' '.join(f'{ms:.2f}' for ms in first)
    tokens_json = json.dumps(tokens).encode()
    row = dict(
        tag=tag,
        batch=args.batch,
        seq_len=args.seq_len,
        variant=args.variant,
        compiled_by=compiled_by,
        ttft_median_ms=round(ttft, 2),
        tpot_ms=round(tpot, 3),
        ttft_calls_ms=ttft_calls,
        france_continuation=france,
        tokens_sha1=hashlib.sha1(tokens_json).hexdigest()[:12],
    )

    # print the row and write it to latency.csv
    print('[latency]', json.dumps(row), flush=True)
    write_rows(f'{args.out}/latency.csv', [row], ['tag', 'compiled_by'])
