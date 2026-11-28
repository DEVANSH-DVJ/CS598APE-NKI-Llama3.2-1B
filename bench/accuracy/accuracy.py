# Per-step greedy tokens and top-2 logprobs of a variant, and a pass check between two.
import json
import os

from bench.common import (
    COMPILED,
    DATA_DIR,
    GEN,
    ROOT,
    build_llm,
    config_args,
    config_tag,
    random_prompts,
    variant_override,
    write_rows,
)

# recordings dir, one json per tag
RECORDINGS = f'{DATA_DIR}/accuracy'
# chosen-token logprob drift allowed while the tokens agree
DRIFT_TOL = 0.25
# a top-2 gap moves by up to twice the drift
NEAR_TIE = 2 * DRIFT_TOL
# fewer steps compared make a sequence short
MIN_STEPS = 8

# text prompts, four passages each cut mid-sentence
TEXT_PROMPTS = [
    # prompt 1: a story about a lighthouse
    (
        'The lighthouse stood at the end of a narrow spit of rock, and for forty years the same '
        'family had kept its lamp burning. Every evening the keeper climbed the spiral stairs, '
        'trimmed the wick, and wound the clockwork that turned the lens. One stormy night in '
        'November,'
    ),
    # prompt 2: a recipe for bread
    (
        'To make bread at home, mix flour, water, salt, and a little yeast into a rough dough. '
        'Let it rest for half an hour, then knead it until it feels smooth and springs back when '
        'pressed. After the dough has doubled in size,'
    ),
    # prompt 3: an explanation of binary search
    (
        'A binary search finds an item in a sorted list by repeatedly halving the range that could '
        'contain it. It compares the target with the middle element and discards the half that '
        'cannot hold the target. Because the range shrinks by half at every step,'
    ),
    # prompt 4: a news report on a council meeting
    (
        'The city council met on Tuesday to discuss the new bus routes. Residents of the northern '
        'districts complained that the changes would double their travel time to the hospital. '
        'After two hours of debate, the council'
    ),
]


def record(args):
    """Greedy tokens and top-2 logprobs of every prompt, written as one recording."""
    # build the engine for this config
    tag = config_tag(args.batch, args.seq_len, args.variant, GEN)
    override = variant_override(args.variant)
    os.environ['NEURON_COMPILED_ARTIFACTS'] = f'{COMPILED}/{tag}'

    # logprobs need the host sampler, on-device sampling returns tokens only
    host_sampling = override.get('on_device_sampling_config', {}) is None
    llm = build_llm(args.batch, args.seq_len, override)

    from vllm import SamplingParams

    # generate greedily from text and random prompts
    prompts = TEXT_PROMPTS + random_prompts(llm, args.batch, args.seq_len - GEN)
    params = SamplingParams(
        max_tokens=GEN, temperature=0.0, ignore_eos=True, logprobs=2 if host_sampling else None
    )
    results = llm.generate(prompts, params, use_tqdm=False)

    # keep the text, tokens, and top-2 logprobs per step
    seqs = []
    for result in results:
        completion = result.outputs[0]
        top2 = None
        if host_sampling:
            top2 = []
            for step_logprobs in completion.logprobs:
                pairs = [[token, entry.logprob] for token, entry in step_logprobs.items()]
                ranked = sorted(pairs, key=lambda pair: -pair[1])
                top2.append(ranked[:2])
        seqs.append(dict(text=completion.text, tokens=list(completion.token_ids), top2=top2))

    # print the completion of each text prompt
    for prompt, seq in zip(TEXT_PROMPTS, seqs):
        words = ' '.join(seq['text'].split())
        print(f'[accuracy] ...{prompt[-40:]!r} -> {words!r}', flush=True)

    # write the recording as json
    os.makedirs(RECORDINGS, exist_ok=True)
    with open(f'{RECORDINGS}/{tag}.json', 'w') as f:
        json.dump(dict(tag=tag, batch=args.batch, seq_len=args.seq_len, seqs=seqs), f)
    print(f'[accuracy] wrote {RECORDINGS}/{tag}.json', flush=True)


def compare(ref_tag, new_tag):
    """Verdict of new against ref: pass, short (too few steps compared), or fail."""
    # load both recordings
    with open(f'{RECORDINGS}/{ref_tag}.json') as f:
        ref = json.load(f)
    with open(f'{RECORDINGS}/{new_tag}.json') as f:
        new = json.load(f)

    # check that the recordings are comparable
    if (ref['batch'], ref['seq_len']) != (new['batch'], new['seq_len']):
        raise SystemExit('[accuracy] recordings differ in batch or seq-len')
    if ref['seqs'][0]['top2'] is None:
        raise SystemExit(f'[accuracy] {ref_tag} has no logprobs: record it with the cpu atom')
    logprobs = new['seqs'][0]['top2'] is not None

    # compare sequence by sequence
    statuses, steps, drift, ties = set(), 0, 0.0, 0
    for i, (ref_seq, new_seq) in enumerate(zip(ref['seqs'], new['seqs'])):
        # find the first step where the tokens differ
        token_pairs = enumerate(zip(ref_seq['tokens'], new_seq['tokens']))
        mismatches = (k for k, (ref_token, new_token) in token_pairs if ref_token != new_token)
        diverge = next(mismatches, None)
        compared = len(ref_seq['tokens']) if diverge is None else diverge
        steps += compared
        passed, line = True, f'seq {i}: {compared} steps compared'

        # drift of the chosen-token logprob and of the top-2 gap while the tokens agree
        if logprobs:
            seq_drift = 0.0
            agreed_tokens = ref_seq['tokens'][:compared]
            for token, ref_top2, new_top2 in zip(agreed_tokens, ref_seq['top2'], new_seq['top2']):
                ref_gap = ref_top2[0][1] - ref_top2[1][1]
                new_gap = new_top2[0][1] - new_top2[1][1]
                token_drift = abs(dict(ref_top2)[token] - dict(new_top2)[token])
                seq_drift = max(seq_drift, token_drift, abs(ref_gap - new_gap) / 2)
            drift = max(drift, seq_drift)
            passed = seq_drift <= DRIFT_TOL
            line += f', drift {seq_drift:.4f}'

        # both tokens in the reference top-2, within a near-tie
        if diverge is not None:
            ref_logprobs = dict(ref_seq['top2'][diverge])
            ref_token, new_token = ref_seq['tokens'][diverge], new_seq['tokens'][diverge]
            if new_token in ref_logprobs:
                gap = ref_logprobs[ref_token] - ref_logprobs[new_token]
            else:
                gap = float('inf')
            ties += gap == 0
            passed &= gap <= NEAR_TIE
            line += f', divergence at step {diverge}, reference gap {gap:.4f}'

            # label the gap as a tie or not
            if gap == 0:
                note = ' (exact tie)'
            elif gap <= NEAR_TIE:
                note = ''
            else:
                note = ' (not a near-tie)'
            line += note

        # status of this sequence
        if not passed:
            status = 'fail'
        elif compared < MIN_STEPS:
            status = 'short'
        else:
            status = 'pass'
        statuses.add(status)
        print(f'[accuracy] {status.upper()} {line}')

    # worst status over all sequences
    if 'fail' in statuses:
        verdict = 'fail'
    elif 'short' in statuses:
        verdict = 'short'
    else:
        verdict = 'pass'

    # print and write the verdict row
    row = dict(
        tag=new_tag,
        reference=ref_tag,
        sequences=len(ref['seqs']),
        steps_compared=steps,
        max_drift=round(drift, 4) if logprobs else '',
        exact_ties=ties,
        verdict=verdict,
    )
    print('[accuracy]', json.dumps(row), flush=True)
    write_rows(f'{ROOT}/results/accuracy.csv', [row], ['tag', 'reference'])
    return verdict


if __name__ == '__main__':
    # parse the config and the compare flag
    parser = config_args()
    parser.add_argument('--compare', nargs=2, metavar=('REF', 'NEW'), help='tags of two recordings')
    args = parser.parse_args()

    # compare two recordings, exit code by verdict
    if args.compare:
        exit_codes = {'pass': 0, 'fail': 1, 'short': 2}
        raise SystemExit(exit_codes[compare(*args.compare)])

    # otherwise record this config
    record(args)
