# Median device decode step of one attention version, appended as a CSV row.
import csv
import json
import os
import random
import shutil
import statistics
import subprocess
import sys

import engine

# attention version of each config
VERSIONS = {'nxdi-tuned': 'tuned', 'attn-v2': 'v2', 'attn-v3': 'v3', 'attn': 'v4'}
# generated tokens, one decode step each after the first
GEN = 32

if __name__ == '__main__':
    config = sys.argv[1]
    batch = int(sys.argv[2])
    seq_len = int(sys.argv[3])
    out = sys.argv[4]
    version = VERSIONS[config]

    # system profile only, every execution timed
    prof = f'{engine.DATA}/profiles/step_{config}_b{batch}_s{seq_len}'
    shutil.rmtree(prof, ignore_errors=True)
    os.environ.update(
        NEURON_RT_INSPECT_ENABLE='1',
        NEURON_RT_INSPECT_SYSTEM_PROFILE='1',
        NEURON_RT_INSPECT_DEVICE_PROFILE='0',
        NEURON_RT_INSPECT_OUTPUT_DIR=prof,
    )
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
    params = SamplingParams(max_tokens=GEN, temperature=0.0, ignore_eos=True)
    llm.generate(prompts, params, use_tqdm=False)
    # shut the engine down to flush the profile
    llm.llm_engine.engine_core.shutdown()

    # rank-0 decode executions from the system trace
    trace = f'{prof}/system.json'
    subprocess.run(
        ['neuron-explorer', 'view', '-d', prof, '--ignore-device-profile']
        + ['--output-format', 'json', '--output-file', trace],
        check=True,
    )
    with open(trace) as f:
        events = json.load(f)['trace_event']
    runs = sorted(
        (e['timestamp'], e['duration'])
        for e in events
        if e.get('name') == 'nc_exec_running'
        and e.get('nc_idx') == 0
        and 'token_generation' in e['model_name']
    )
    # median of all but the first, in ms
    step = statistics.median(d for _, d in runs[1:]) / 1e6
    print(f'[step] {config} b{batch} s{seq_len}: {step:.3f} ms over {len(runs) - 1}', flush=True)

    # append the row, header if new
    new = not os.path.exists(out)
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    with open(out, 'a', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        if new:
            writer.writerow(['version', 'batch', 'seq_len', 'step_ms'])
        writer.writerow([version, batch, seq_len, round(step, 3)])
