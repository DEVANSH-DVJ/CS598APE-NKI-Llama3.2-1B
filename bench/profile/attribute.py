# Operator wall clock, opcode busy time, and DMA by queue type of one exported trace.
import collections
import functools
import json
import math
import re

# compute engine of each trace label
ENGINES = {
    'Tensor': 'tensor',
    'TensorMatrix': 'tensor',
    'Vector': 'vector',
    'Scalar': 'scalar',
    'GpSimd': 'gpsimd',
}

# module-path categories, first match wins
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

# call-site categories, for outlined layers whose module path is 'Unknown'
SOURCE_RE = [
    ('sampling', re.compile(r'sampl', re.I)),
    ('mlp', re.compile(r'\bmlp\(')),
    ('qkv_rope', re.compile(r'prep_qkv_tensors|qkv_proj')),
    ('attention', re.compile(r'attention')),
    ('rmsnorm', re.compile(r'norm\(')),
    ('lm_head', re.compile(r'lm_head')),
]

# NxDI's NKI kernels by their own source path
PATH_RE = [
    ('attention', re.compile(r'/nki/.*(attn|flash|attention)')),
]

# our kernels by file name, and NxDI's rotated top-k
KERNEL_RE = re.compile(r'/kernels/model/(\w+)\.py:')
TOPK_KERNEL = '/neuronx_distributed/kernels/topk.py:'


@functools.cache
def source_line(loc, remap=()):
    """Line at loc ('path:line') after (old, new) path-prefix rewrites."""
    # rewrite the path prefix
    path, _, line = loc.rpartition(':')
    for old, new in remap:
        if path.startswith(old):
            path = new + path[len(old) :]

    # read the line from the source file
    with open(path) as f:
        return f.readlines()[int(line) - 1]


def kernel_name(bir_loc):
    """Kernel an instruction comes from, by its kernel source line; None if none."""
    match = KERNEL_RE.search(bir_loc or '')
    if match:
        return match[1]
    return 'topk_kernel' if TOPK_KERNEL in (bir_loc or '') else None


def categorize(instr, remap=()):
    """Operator of one instruction: kernel, module path, NKI path, or call site."""
    # kernels by their source line
    kernel = kernel_name(instr.get('bir_debug_info_source_location'))
    if kernel:
        return kernel

    # module path without its index brackets
    path = re.sub(r'\[[^\]]*\]', '', instr.get('layer') or '')
    loc = instr.get('nki_source_location')
    if path == 'Unknown' and not loc:
        return 'unattributed'  # compiler-generated, neither a module path nor a call site

    # outlined layers by NKI path, then call site
    if path in ('', 'Unknown') and loc:
        for category, pattern in PATH_RE:
            if pattern.search(loc):
                return category
        prefix = 'sampling.py ' if 'sampling.py' in loc else ''
        text = prefix + source_line(loc, remap)
        for category, pattern in SOURCE_RE:
            if pattern.search(text):
                return category
        return 'unresolved_outlined'

    # everything else by module path
    for category, pattern in CAT_RE:
        if pattern.search(path):
            return category
    return 'other'


def union(intervals):
    """Total length covered by (start, end) intervals."""
    # merge sorted intervals into disjoint runs
    total, run_start, run_end = 0, None, None
    for start, end in sorted(intervals):
        if run_end is None or start > run_end:
            total += 0 if run_end is None else run_end - run_start
            run_start, run_end = start, end
        else:
            run_end = max(run_end, end)

    # add the last open run
    return total + (0 if run_end is None else run_end - run_start)


def packets(trace):
    """DMA packet records of a trace, without the per-transfer aggregates."""
    return [r for r in trace['dma'] if r.get('aggregated') != 'yes']


def dma_rows(dma):
    """Bytes and active time (union of packet intervals) per queue type, then all."""
    # group packet intervals by queue type and in all
    groups = collections.defaultdict(list)
    for packet in dma:
        start = int(packet['timestamp'])
        interval = (
            start,
            start + int(packet.get('duration', 0)),
            int(packet.get('transfer_size', 0)),
        )
        groups[packet.get('queue_type', '?')].append(interval)
        groups['all'].append(interval)

    # bytes and active time per group, most packets first
    by_count = sorted(groups.items(), key=lambda item: -len(item[1]))
    rows = []
    for queue_type, intervals in by_count:
        total_bytes = sum(size for _, _, size in intervals)
        spans = ((start, end) for start, end, _ in intervals)
        active_us = round(union(spans) / 1e3, 2)
        rows.append(dict(queue_type=queue_type, bytes=total_bytes, active_us=active_us))
    return rows


def attribute(trace_json, remap=()):
    """Window (us), truncated flag, and operator, opcode, and DMA rows of one trace.

    remap: (old, new) prefix rewrites for source paths recorded on another host.
    """
    # load the trace
    remap = tuple(remap)
    with open(trace_json) as f:
        trace = json.load(f)
    exec_total = int(trace['metadata'][0]['last_hw_timestamp'])
    n_instr = len(trace['instruction'])

    # operator interval and opcode busy time per compute instruction
    events = []
    # (engine, operator, opcode) -> [busy ns, count]
    opcodes = collections.defaultdict(lambda: [0, 0])
    for instr in trace['instruction']:
        if instr.get('execution_unit') != 'compute' or instr.get('label') not in ENGINES:
            continue
        start = int(instr['timestamp'])
        end = start + int(instr.get('duration', 0))
        category = categorize(instr, remap)
        events.append((start, end, category))

        # add its busy time to its opcode
        busy = opcodes[(ENGINES[instr['label']], category, str(instr.get('opcode', '')))]
        busy[0] += end - start
        busy[1] += 1

    # collectives and DMA rows, then free the trace
    cc_ops = trace.get('cc_ops', [])
    dma = dma_rows(packets(trace))
    del trace

    # capped trace: count at a power of two, ends well before the graph
    last_end = max(end for _, end, _ in events)
    cap = 2 ** round(math.log2(n_instr)) if n_instr >= 2**20 else None
    truncated = (
        cap is not None and abs(n_instr - cap) < 0.005 * cap and last_end < 0.98 * exec_total
    )
    total = last_end if truncated else exec_total

    # collectives clipped to the window
    for op in cc_ops:
        start = int(op['timestamp'])
        if start < total:
            events.append((start, min(start + int(op['duration']), total), 'collective'))

    # sweep line: k active operators share an instant
    starts = [(start, 1, category) for start, _, category in events]
    ends = [(end, -1, category) for _, end, category in events]
    points = sorted(starts + ends)

    # split each elapsed span among the active operators
    active, wall, prev = collections.Counter(), collections.Counter(), 0
    for now, step, category in points:
        if now > prev:
            busy_operators = [name for name, count in active.items() if count > 0]
            if busy_operators:
                for name in busy_operators:
                    wall[name] += (now - prev) / len(busy_operators)
            else:
                wall['dma_sync_wait'] += now - prev
            prev = now
        active[category] += step

    # time after the last event waits on DMA
    if total > prev:
        wall['dma_sync_wait'] += total - prev

    # operator rows, largest wall clock first
    by_wall = sorted(wall.items(), key=lambda item: -item[1])
    operators = [
        dict(operator=name, wall_us=round(ns / 1e3, 2), share=round(ns / total, 4))
        for name, ns in by_wall
    ]

    # opcode rows, largest busy time first
    by_busy = sorted(opcodes.items(), key=lambda item: -item[1][0])
    opcode_rows = [
        dict(engine=engine, operator=name, opcode=opcode, busy_us=round(ns / 1e3, 2), n_instr=n)
        for (engine, name, opcode), (ns, n) in by_busy
    ]
    return total / 1e3, truncated, operators, opcode_rows, dma
