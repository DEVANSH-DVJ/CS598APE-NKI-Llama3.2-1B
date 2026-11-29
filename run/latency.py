# TTFT and TPOT of one config, appended as a CSV row.
import csv
import os
import random
import statistics
import sys
import time

import engine

# generated tokens per request
GEN = 128
# timed calls per kind
REPS = 5

if __name__ == '__main__':
    config = sys.argv[1]
    batch = int(sys.argv[2])
    seq_len = int(sys.argv[3])
    out = sys.argv[4]
    llm = engine.build(config, batch, seq_len)
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    # seeded random prompts, GEN tokens short of seq_len
    rng = random.Random(0)
    vocab = llm.get_tokenizer().vocab_size
    prompts = [
        TokensPrompt(
            prompt_token_ids=[rng.randrange(1000, vocab - 1000) for _ in range(seq_len - GEN)]
        )
        for _ in range(batch)
    ]

    # ms of one greedy call of n tokens
    def timed(n):
        params = SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True)
        start = time.perf_counter()
        outs = llm.generate(prompts, params, use_tqdm=False)
        assert all(len(o.outputs[0].token_ids) == n for o in outs)
        return (time.perf_counter() - start) * 1e3

    # one warm-up call per kind, then REPS timed
    timed(1)
    timed(GEN)
    ttft = statistics.median(timed(1) for _ in range(REPS))
    tpot = (statistics.median(timed(GEN) for _ in range(REPS)) - ttft) / (GEN - 1)
    # shut the engine down for a clean exit
    llm.llm_engine.engine_core.shutdown()

    # append the row, header if new
    new = not os.path.exists(out)
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    with open(out, 'a', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        if new:
            writer.writerow(['config', 'batch', 'seq_len', 'ttft_ms', 'tpot_ms'])
        writer.writerow([config, batch, seq_len, round(ttft, 2), round(tpot, 3)])
