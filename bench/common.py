# Shared by the bench scripts: paths, variants, tags, engine, prompts, CSV tables.
import argparse
import csv
import json
import os
import random

# repo, DATA_DIR, model weights, and compiled builds
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ['DATA_DIR']
MODEL = f'{DATA_DIR}/models/Llama-3.2-1B'
COMPILED = f'{DATA_DIR}/cache/compiled'

# tensor-parallel degree
TP = 2
# generated tokens per request of a timed run
GEN = 128
# debug metadata of a profiling build
DEBUG_ENV = dict(XLA_IR_DEBUG='1', XLA_HLO_DEBUG='1', NEURON_FRAMEWORK_DEBUG='1')
# file in a build dir that compile.py made
COMPILED_BY = 'compiled_by.txt'
# separator of each variable joined across atoms
JOIN = {'OPT_KERNELS': ',', 'OPT_TKG_CC': ';', 'OPT_CTE_CC': ';'}


def config_args():
    """Parser with the arguments that pick one configuration."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument(
        '--seq-len', type=int, default=1024, help='max_model_len = prompt + generated'
    )
    parser.add_argument(
        '--variant', default='baseline', help='atoms of bench/variants.txt joined by -'
    )
    return parser


def config_tag(batch, seq_len, variant, gen=None):
    """b<batch>_s<seq_len>[_g<gen>]_tp2[_<variant>]."""
    gen_part = f'_g{gen}' if gen else ''
    tag = f'b{batch}_s{seq_len}' + gen_part + f'_tp{TP}'

    # baseline has no variant suffix
    variant_part = '' if variant == 'baseline' else f'_{variant}'
    return tag + variant_part


def merge(a, b, path=''):
    """a deep-merged with b; a leaf set to two values is an error."""
    # merge two dicts key by key
    if isinstance(a, dict) and isinstance(b, dict):
        out = dict(a)
        for key, value in b.items():
            if key in a:
                out[key] = merge(a[key], value, f'{path}.{key}')
            else:
                out[key] = value
        return out

    # two lists join, in order, without repeats
    if isinstance(a, list) and isinstance(b, list):
        return a + [x for x in b if x not in a]

    # two leaves must agree
    if a != b:
        raise SystemExit(f'atoms set {path[1:]} to both {a!r} and {b!r}')
    return a


def variant_override(variant):
    """NxDI override of a variant; sets its environment and the patch hook."""
    # read the atoms: name -> (override, environment)
    atoms = {}
    with open(f'{ROOT}/bench/variants.txt') as f:
        for line in f:
            if line.strip() and not line.startswith('#'):
                name, override_json, *env_pairs = line.rstrip('\n').split('|')
                atom_override = json.loads(override_json or '{}')
                atom_env = dict(pair.split('=', 1) for pair in env_pairs)
                atoms[name] = (atom_override, atom_env)

    # check the variant's atoms: known, once each, in file order
    names = [] if variant == 'baseline' else variant.split('-')
    order = list(atoms)
    known = set(names) <= set(order)
    if not known or names != sorted(set(names), key=order.index):
        raise SystemExit(f'{variant}: not atoms of bench/variants.txt, once each, in file order')
    if JOIN.keys() & os.environ.keys():
        raise SystemExit(f'{", ".join(JOIN)} come from --variant only')

    # merge the atoms' overrides and environments
    override, env = dict(enable_bucketing=False), {}
    for name in names:
        atom_override, atom_env = atoms[name]
        override = merge(override, atom_override)
        for key, value in atom_env.items():
            if key in env and key not in JOIN:
                raise SystemExit(f'atoms set {key} twice')
            env[key] = f'{env[key]}{JOIN[key]}{value}' if key in env else value

    # set the environment and the patch hook
    os.environ.update(env)
    if 'OPT_KERNELS' in env:
        import hook.sitecustomize  # noqa: F401  installs the patch hook here
    return override


def build_llm(batch, seq_len, override):
    """vLLM engine for one configuration."""
    from vllm import LLM

    return LLM(
        model=MODEL,
        tensor_parallel_size=TP,
        max_num_seqs=batch,
        max_model_len=seq_len,
        enable_prefix_caching=False,
        additional_config=dict(override_neuron_config=override),
    )


def random_prompts(llm, batch, prompt_len):
    """batch prompts of prompt_len random token ids, seeded."""
    from vllm.inputs import TokensPrompt

    # seeded ids away from the vocabulary's ends
    rng = random.Random(0)
    vocab = llm.get_tokenizer().vocab_size

    # one prompt of prompt_len ids per request
    prompts = []
    for _ in range(batch):
        token_ids = [rng.randrange(1000, vocab - 1000) for _ in range(prompt_len)]
        prompts.append(TokensPrompt(prompt_token_ids=token_ids))
    return prompts


def write_rows(path, rows, key):
    """Write rows to a CSV table, replacing the rows that share their key columns."""
    # read the old rows, with the same columns
    fields = list(rows[0])
    old = []
    if os.path.exists(path):
        with open(path, newline='') as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != fields:
                raise SystemExit(f'{path}: columns {reader.fieldnames} differ from {fields}')
            old = list(reader)

    # drop the old rows that the new ones replace
    new_keys = set()
    for row in rows:
        new_keys.add(tuple(str(row[column]) for column in key))
    kept = []
    for row in old:
        if tuple(row[column] for column in key) not in new_keys:
            kept.append(row)

    # write the header, the kept rows, then the new
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(kept + rows)
