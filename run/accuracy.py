# Greedy replies of one config to text prompts, appended to a text file.
import os
import sys

import engine

# prompts.txt: one prompt per paragraph, France first
with open(os.path.join(os.path.dirname(__file__), 'prompts.txt')) as f:
    FRANCE, *PASSAGES = [' '.join(p.split('\n')) for p in f.read().strip().split('\n\n')]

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
    config = sys.argv[1]
    batch = int(sys.argv[2])
    seq_len = int(sys.argv[3])
    out = sys.argv[4]
    llm = engine.build(config, batch, seq_len)
    from vllm import SamplingParams

    # greedy replies: 16 tokens for France, 128 per passage
    france_params = SamplingParams(max_tokens=16, temperature=0.0)
    passage_params = SamplingParams(max_tokens=128, temperature=0.0, ignore_eos=True)
    outs = llm.generate([FRANCE], france_params) + llm.generate(PASSAGES, passage_params)
    replies = [' '.join(o.outputs[0].text.translate(ASCII).split()) for o in outs]
    # shut the engine down for a clean exit
    llm.llm_engine.engine_core.shutdown()

    # one block per run: label, then prompt and reply pairs
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    with open(out, 'a') as f:
        f.write(f'== {config} batch {batch} context {seq_len}\n')
        for prompt, reply in zip([FRANCE] + PASSAGES, replies):
            f.write(f'> {prompt}\n{reply}\n\n')
