# Device time and DMA of one kernel call, or a kernel's share of a decode profile.
import argparse
import collections
import glob
import json
import os
import tempfile

from bench.profile.analyze import export, graph_files, graphs
from bench.profile.attribute import ENGINES, kernel_name, packets, union

# kernel -> its file name in kernels/model
KERNELS = {'mlp': 'decode_mlp', 'attn': 'decode_attn', 'prefill': 'prefill_attn'}
# max gap inside one kernel call
CALL_GAP_NS = 20000
# width of a DMA rate bin
BIN_NS = 20000


def bf16(gen, *shape, scale=1.0):
    """Random bf16 tensor of a shape."""
    import torch

    return (torch.randn(shape, generator=gen) * scale).to(torch.bfloat16)


def mlp_call(gen, batch, seq_len):
    """Decode MLP kernel and its inputs."""
    from kernels.model.decode_mlp import decode_mlp

    # hidden state and the three projections
    hidden, inter = 2048, 4096
    x = bf16(gen, hidden, batch)
    gate = bf16(gen, hidden, inter, scale=0.02)
    up = bf16(gen, hidden, inter, scale=0.02)
    down = bf16(gen, inter, hidden, scale=0.02)
    return decode_mlp, (x, gate, up, down)


def attn_call(gen, batch, seq_len):
    """Decode attention kernel and its inputs, caches full but one slot."""
    import torch

    from kernels.model.decode_attn import GROUP, KVH, D, decode_attn, kernel_inputs

    # query, transposed K cache, V cache, and lengths
    q = bf16(gen, batch, KVH * GROUP, D)
    kt = bf16(gen, batch, KVH, D, seq_len)
    v = bf16(gen, batch, KVH, seq_len, D)
    lens = torch.full((batch,), seq_len - 1)
    return decode_attn, kernel_inputs(q, kt, v, lens)


def prefill_call(gen, batch, seq_len):
    """Prefill attention kernel and its inputs."""
    import torch

    from kernels.model.prefill_attn import DA, GROUP, D, prefill_attn

    # query, K, and V of four KV heads
    q = bf16(gen, 4 * GROUP, seq_len, D)
    k = bf16(gen, 4, seq_len, D)
    v = bf16(gen, 4, seq_len, D)

    # partition f, block t is token t*128 + f, ones first
    va = torch.cat([torch.ones_like(v[:, :, :1]), v], dim=2)
    va = va.reshape(4, seq_len // 128, 128, DA).permute(0, 2, 1, 3)
    return prefill_attn, (q.transpose(1, 2), k.transpose(1, 2), va)


# kernel -> its call builder
CALLS = {'mlp': mlp_call, 'attn': attn_call, 'prefill': prefill_call}


def dma_summary(dma, end):
    """Print DMA bytes by queue and type, engine busy time, and rate per bin."""
    # bytes per queue, type, and bin, intervals per engine
    by_queue = collections.Counter()
    by_type = collections.Counter()
    busy = collections.defaultdict(list)
    bins = collections.Counter()

    # add each packet's bytes and interval
    for packet in dma:
        start, size = int(packet['timestamp']), int(packet.get('transfer_size', 0))
        by_queue[packet['subgroup'].split('-')[0]] += size
        by_type[packet.get('queue_type', '?')] += size
        stop = start + int(packet.get('duration', 0))
        busy[packet.get('dma_engine')].append((start, stop))
        bins[start // BIN_NS] += size

    # print the bytes by queue and by queue type
    queue_mb = [(queue, round(size / 1e6, 1)) for queue, size in by_queue.most_common(6)]
    print('[kernel] by queue (MB):', queue_mb)
    type_mb = [(queue_type, round(size / 1e6, 1)) for queue_type, size in by_type.most_common()]
    print('[kernel] by queue type (MB):', type_mb)

    # print the engine busy time, max to min
    busy_us = sorted((union(intervals) / 1e3 for intervals in busy.values()), reverse=True)
    print(
        f'[kernel] {len(busy_us)} DMA engines, busy us max/median/min: '
        f'{busy_us[0]:.1f} / {busy_us[len(busy_us) // 2]:.1f} / {busy_us[-1]:.1f}'
    )

    # print the rate of each bin up to the end
    rates = ' '.join(str(int(bins[i] / BIN_NS)) for i in range(end // BIN_NS + 1))
    print(f'[kernel] GB/s per {BIN_NS // 1000} us: {rates}')


def standalone(kernel, batch, seq_len):
    """Profile one kernel call on a NeuronCore and print its time, rate, and DMA."""
    import torch
    import torch_xla

    # build the kernel's inputs
    kernel_fn, inputs = CALLS[kernel](torch.Generator().manual_seed(0), batch, seq_len)
    nbytes = sum(tensor.nbytes for tensor in inputs)

    with tempfile.TemporaryDirectory(prefix='kernel_') as tmp:
        # enable the device profile
        os.environ.update(
            NEURON_RT_INSPECT_ENABLE='1',
            NEURON_RT_INSPECT_DEVICE_PROFILE='1',
            NEURON_RT_INSPECT_SYSTEM_PROFILE='0',
            NEURON_RT_INSPECT_OUTPUT_DIR=f'{tmp}/profile',
        )

        # contiguous inputs on the device
        dev = torch_xla.device()
        device_inputs = [tensor.contiguous().to(dev) for tensor in inputs]
        os.chdir(tmp)  # compile logs go to cwd

        # run the kernel twice, waiting on each result
        for _ in range(2):
            result = kernel_fn(*device_inputs)
            first_out = result[0] if isinstance(result, (tuple, list)) else result
            first_out.cpu()

        # the largest rank-0 profile is the kernel's graph
        ntffs = glob.glob(f'{tmp}/profile/**/*_vnc_0.ntff', recursive=True)
        ntff = max(ntffs, key=os.path.getsize)
        model_id = os.path.basename(ntff).split('_vnc_')[0]
        neff, _ = graph_files(os.path.dirname(ntff), model_id)

        # export and load the trace
        export(neff, ntff, f'{tmp}/trace.json')
        with open(f'{tmp}/trace.json') as f:
            trace = json.load(f)

    # graph end and DMA packets
    end = int(trace['metadata'][0]['last_hw_timestamp'])
    dma = packets(trace)

    # compute starts at the first matmul
    matmul_starts = [
        int(instr['timestamp']) for instr in trace['instruction'] if instr.get('opcode') == 'MATMUL'
    ]
    compute_start = min(matmul_starts)

    # bytes moved and time with a transfer in flight
    moved = sum(int(packet.get('transfer_size', 0)) for packet in dma)
    transfers = []
    for packet in dma:
        start = int(packet['timestamp'])
        transfers.append((start, start + int(packet.get('duration', 0))))
    active = union(transfers)

    # print the time, rate, and DMA summary
    print(
        f'[kernel] {kernel} batch {batch} seq_len {seq_len}: '
        f'compute {(end - compute_start) / 1e3:.1f} us (graph {end / 1e3:.1f} us), '
        f'DMA {moved / 1e6:.1f} MB ({nbytes / 1e6:.1f} MB of inputs) '
        f'in {active / 1e3:.1f} us of transfers -> {moved / active:.0f} GB/s',
        flush=True,
    )
    dma_summary(dma, end)

    # busy intervals per engine, time per opcode
    busy, op_time = collections.defaultdict(list), collections.Counter()
    for instr in trace['instruction']:
        if instr.get('execution_unit') == 'compute' and int(instr['timestamp']) >= compute_start:
            start = int(instr['timestamp'])
            busy[instr['label']].append((start, start + int(instr.get('duration', 0))))
            op_time[(instr['label'], instr.get('opcode', ''))] += int(instr.get('duration', 0))

    # print the engine busy time and top opcodes
    busy_us = {
        engine: round(union(intervals) / 1e3, 1) for engine, intervals in sorted(busy.items())
    }
    print('[kernel] engine busy us:', busy_us)
    top_ops = op_time.most_common(8)
    top_us = [(f'{engine}:{opcode}', round(ns / 1e3, 1)) for (engine, opcode), ns in top_ops]
    print('[kernel] top opcodes us:', top_us)


def share(kernel, profile):
    """Print the kernel's calls, time, and engine busy time in a profile's decode graph."""
    (run_dir,) = glob.glob(f'{profile}/i-*/*')

    with tempfile.TemporaryDirectory(prefix='kernel_') as tmp:
        # find the decode graph's files
        graph_kinds = graphs(profile, tmp)
        decode_ids = [graph_id for graph_id, (kind, _) in graph_kinds.items() if kind == 'decode']
        (model_id,) = decode_ids
        neff, ntff = graph_files(run_dir, model_id)

        # export and load the trace
        export(neff, ntff, f'{tmp}/trace.json')
        with open(f'{tmp}/trace.json') as f:
            trace = json.load(f)

    # graph end
    end = int(trace['metadata'][0]['last_hw_timestamp'])

    # this kernel's compute instructions
    kernel_instrs = []
    for instr in trace['instruction']:
        name = kernel_name(instr.get('bir_debug_info_source_location'))
        if (
            instr.get('execution_unit') == 'compute'
            and instr.get('label') in ENGINES
            and name == KERNELS[kernel]
        ):
            start = int(instr['timestamp'])
            stop = start + int(instr.get('duration', 0))
            kernel_instrs.append((start, stop, ENGINES[instr['label']]))

    # fail if the kernel has no instruction
    if not kernel_instrs:
        raise SystemExit(f'[kernel] no instruction of {KERNELS[kernel]} in the decode graph')

    # group instructions into calls
    calls = []
    for start, stop, _ in sorted(kernel_instrs):
        if calls and start - calls[-1][1] <= CALL_GAP_NS:
            calls[-1][1] = max(calls[-1][1], stop)
        else:
            calls.append([start, stop])
    window = sum(stop - start for start, stop in calls)

    # DMA bytes of packets that start inside a call
    in_calls = 0
    for packet in packets(trace):
        stamp = int(packet['timestamp'])
        if any(start <= stamp < stop for start, stop in calls):
            in_calls += int(packet.get('transfer_size', 0))

    # print the calls and their share of the graph
    print(
        f'[kernel] {kernel} in {os.path.basename(profile)} decode: '
        f'{len(kernel_instrs)} instructions, {len(calls)} calls, '
        f'{window / 1e3:.1f} of {end / 1e3:.1f} us '
        f'({100 * window / end:.1f}%), {in_calls / 1e6:.1f} MB of DMA inside the calls'
    )

    # print the engine busy time
    busy = collections.defaultdict(list)
    for start, stop, engine in kernel_instrs:
        busy[engine].append((start, stop))
    busy_us = {
        engine: round(union(intervals) / 1e3, 1) for engine, intervals in sorted(busy.items())
    }
    print('[kernel] engine busy us:', busy_us)


if __name__ == '__main__':
    # parse the arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('kernel', choices=KERNELS)
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--seq-len', type=int, default=1024)
    parser.add_argument('--profile', help='a capture.py profile dir: the share of its decode graph')
    args = parser.parse_args()

    # a profile's share, or one call on its own
    if args.profile:
        share(args.kernel, os.path.abspath(args.profile))
    else:
        standalone(args.kernel, args.batch, args.seq_len)
