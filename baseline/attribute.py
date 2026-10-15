# Per-operator wall-clock attribution of one Neuron Explorer instruction trace.
#   neuron-explorer view -n X.neff -s X.ntff --output-format json --output-file X.json
#   python attribute.py X.json --out-prefix <dir>/<graph>_<tag> [--remap OLD=NEW]
# Each compute instruction maps to an operator by its NxDI module path, else its NKI kernel path,
# else its Python call site. Wall clock is swept: an instant with k operators active on any compute
# engine credits 1/k to each, an instant with none goes to 'dma/sync wait'; shares sum to the
# graph's time. A trace cut at the runtime's instruction cap is attributed over its traced window.
import argparse
import collections
import csv
import functools
import json
import math
import re

ENGINES = {
    'Tensor': 'tensor',
    'TensorMatrix': 'tensor',
    'Vector': 'vector',
    'Scalar': 'scalar',
    'GpSimd': 'gpsimd',
}

# Module-path categories; first match wins.
CATEGORIES = [
    ('sampling', r'_sample_on_device|Sampler'),
    ('kv_update', r'update_cache|kv_mgr|KVCacheManager'),
    ('rmsnorm', r'RMSNorm'),
    ('qkv_rope', r'prep_qkv_tensors|GroupQueryAttention_QKV|rotary'),
    ('o_proj', r'GroupQueryAttention_O'),
    ('attention', r'NeuronLlamaAttention'),
    ('mlp_down', r'NeuronLlamaMLP.*RowParallelLinear'),
    ('mlp_gate_up_act', r'NeuronLlamaMLP'),
    ('embedding', r'embed|ParallelEmbedding'),
    ('lm_head', r'lm_head|einsum_dot'),  # top-level matmul outside the decoder layers
]
CAT_RE = [(c, re.compile(r)) for c, r in CATEGORIES]

# Call-site categories, for outlined layers whose module path is 'Unknown'.
SOURCE_RE = [
    ('sampling', re.compile(r'sampl', re.I)),
    ('mlp', re.compile(r'\bmlp\(')),
    ('qkv_rope', re.compile(r'prep_qkv_tensors|qkv_proj')),
    ('attention', re.compile(r'attention')),
    ('rmsnorm', re.compile(r'norm\(')),
    ('lm_head', re.compile(r'lm_head')),
]
# NKI kernels carry only the kernel's own source path.
PATH_RE = [
    ('attention', re.compile(r'/nki/.*(attn|flash|attention)')),
]
# Labels that the unresolved table lists by source.
UNLABELLED = ('unresolved (outlined)', 'unattributed', 'other')


@functools.cache
def source_line(loc, remap=()):
    """Line at loc ('path:line') after (old, new) path-prefix rewrites; '' if unreadable."""
    path, _, line = loc.rpartition(':')
    for old, new in remap:
        if path.startswith(old):
            path = new + path[len(old) :]
    try:
        with open(path) as f:
            return f.readlines()[int(line) - 1]
    except (OSError, ValueError, IndexError):
        return ''


def categorize(layer, loc=None, remap=()):
    """Operator of one instruction, from its layer (module path) and NKI source location."""
    path = re.sub(r'\[[^\]]*\]', '', layer or '')
    if path == 'Unknown' and not loc:
        return 'unattributed'  # compiler-generated, neither a module path nor a call site
    if path in ('', 'Unknown') and loc:
        for c, r in PATH_RE:
            if r.search(loc):
                return c
        text = ('sampling.py ' if 'sampling.py' in loc else '') + source_line(loc, remap)
        for c, r in SOURCE_RE:
            if r.search(text):
                return c
        return 'unresolved (outlined)'
    for c, r in CAT_RE:
        if r.search(path):
            return c
    return 'other'


def union(intervals):
    """Total length covered by (start, end) intervals."""
    tot, cur_s, cur_e = 0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            tot += 0 if cur_e is None else cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    return tot + (0 if cur_e is None else cur_e - cur_s)


def attribute(trace_json, out_prefix, remap=()):
    """Write <out_prefix>_{operators,engine_busy,unresolved}.csv and _window.json for one trace.

    remap: (old, new) prefix rewrites for source paths recorded on another host.
    """
    remap = tuple(remap)
    with open(trace_json) as f:
        d = json.load(f)
    exec_total = int(d['metadata'][0]['last_hw_timestamp'])
    n_instr = len(d['instruction'])
    events, engine_busy = [], collections.defaultdict(list)
    # (category, layer, loc) -> [busy ns, count]
    unresolved = collections.defaultdict(lambda: [0, 0])
    for i in d['instruction']:
        if i.get('execution_unit') != 'compute' or i.get('label') not in ENGINES:
            continue
        s = int(i['timestamp'])
        e = s + int(i.get('duration', 0))
        cat = categorize(i.get('layer'), i.get('nki_source_location'), remap)
        events.append((s, e, cat))
        engine_busy[(ENGINES[i['label']], cat)].append((s, e))
        if cat in UNLABELLED:
            u = unresolved[(cat, i.get('layer') or '', i.get('nki_source_location') or '')]
            u[0] += e - s
            u[1] += 1
    cc_ops = d.get('cc_ops', [])
    del d

    # Capped trace: count at a power of two, last instruction well before the graph's end.
    last_end = max(e for _, e, _ in events)
    cap = 2 ** round(math.log2(n_instr)) if n_instr >= 2**20 else None
    truncated = (
        cap is not None and abs(n_instr - cap) < 0.005 * cap and last_end < 0.98 * exec_total
    )
    total = last_end if truncated else exec_total
    if truncated:
        print(
            f'trace cut at {n_instr} instructions (cap {cap}): '
            f'window {total / 1e3:.1f} of {exec_total / 1e3:.1f} us'
        )
    for op in cc_ops:
        s = int(op['timestamp'])
        if s < total:
            events.append((s, min(s + int(op['duration']), total), 'collective'))

    # Sweep-line exclusive attribution.
    pts = sorted([(s, 1, c) for s, e, c in events] + [(e, -1, c) for s, e, c in events])
    active, wall, prev = collections.Counter(), collections.Counter(), 0
    for t, step, c in pts:
        if t > prev:
            cats = [k for k, n in active.items() if n > 0]
            if cats:
                for k in cats:
                    wall[k] += (t - prev) / len(cats)
            else:
                wall['dma/sync wait'] += t - prev
            prev = t
        active[c] += step
    if total > prev:
        wall['dma/sync wait'] += total - prev

    with open(f'{out_prefix}_operators.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['operator', 'wall_us', 'share'])
        for k, v in sorted(wall.items(), key=lambda kv: -kv[1]):
            w.writerow([k, round(v / 1e3, 2), round(v / total, 4)])
    with open(f'{out_prefix}_engine_busy.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['engine', 'operator', 'busy_us', 'share_of_total'])
        for (eng, cat), iv in sorted(engine_busy.items()):
            b = union(iv)
            w.writerow([eng, cat, round(b / 1e3, 2), round(b / total, 4)])
    # Top unlabelled sources, to extend CATEGORIES and SOURCE_RE.
    with open(f'{out_prefix}_unresolved.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['category', 'layer', 'source', 'source_text', 'busy_us', 'n_instr'])
        top = sorted(unresolved.items(), key=lambda kv: -kv[1][0])[:60]
        for (cat, layer, loc), (b, n) in top:
            text = source_line(loc, remap).strip() if loc else ''
            w.writerow([cat, layer, loc, text, round(b / 1e3, 2), n])
    with open(f'{out_prefix}_window.json', 'w') as f:
        window = dict(
            n_instructions=n_instr,
            truncated=truncated,
            exec_us=exec_total / 1e3,
            window_us=total / 1e3,
        )
        json.dump(window, f)

    print(f'total {total / 1e3:.1f} us')
    for k, v in sorted(wall.items(), key=lambda kv: -kv[1]):
        print(f'  {k:18s} {v / 1e3:9.1f} us  {100 * v / total:5.1f}%')


def add_remap_arg(p):
    """Repeatable --remap OLD=NEW, parsed into (old, new) pairs."""
    p.add_argument(
        '--remap',
        action='append',
        default=[],
        type=lambda r: tuple(r.split('=', 1)),
        metavar='OLD=NEW',
        help='rewrite source paths recorded in the trace (e.g. when run off the instance)',
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('trace_json')
    p.add_argument('--out-prefix', required=True)
    add_remap_arg(p)
    args = p.parse_args()
    attribute(args.trace_json, args.out_prefix, args.remap)
