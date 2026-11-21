# Device time and DMA picture of one kernel call, under the runtime's device profiler.
#   python opt/probe/kernel_profile.py {mlp,attn} --batch B [--seq-len S]
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)


def build(kind, B, S):
    import ml_dtypes
    import numpy as np

    rng = np.random.default_rng(0)

    def r(*shape, scale=1.0):
        return (rng.standard_normal(shape) * scale).astype(ml_dtypes.bfloat16)

    if kind == 'mlp':
        from opt.kernels.mlp_decode import mlp_decode

        H, NI = 2048, 4096
        args = (r(H, B), r(H, NI, scale=0.02), r(H, NI, scale=0.02), r(NI, H, scale=0.02))
        return mlp_decode, args, 3 * H * NI * 2
    if kind == 'attn':
        from opt.kernels.decode_attn import chunking, decode_attn_prior

        tc, nc, nbc = chunking(S)
        lens = np.full((B, 128, 1), S - 1, np.float32)
        args = (r(B, 2, 128, 8), r(B, 4, 64, S), r(B, 4, nc, nbc, 128, 64), lens)
        return decode_attn_prior, args, 2 * B * 4 * S * 64 * 2
    raise ValueError(kind)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('kind', choices=['mlp', 'attn'])
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--seq-len', type=int, default=8192)
    p.add_argument('--keep', default=None, help='copy the profile dir here')
    a = p.parse_args()

    out = tempfile.mkdtemp(prefix='kprof-')
    os.environ.update(
        NEURON_PLATFORM_TARGET_OVERRIDE='trn1',
        NEURON_RT_INSPECT_ENABLE='1',
        NEURON_RT_INSPECT_DEVICE_PROFILE='1',
        NEURON_RT_INSPECT_SYSTEM_PROFILE='0',
        NEURON_RT_INSPECT_OUTPUT_DIR=out,
    )
    import torch
    import torch_xla

    kernel, args, nbytes = build(a.kind, a.batch, a.seq_len)
    dev = torch_xla.device()
    targs = [
        torch.from_numpy(x.astype('float32'))
        .to(torch.bfloat16 if x.dtype.name == 'bfloat16' else torch.float32)
        .to(dev)
        for x in args
    ]
    work = tempfile.mkdtemp(prefix='kprof-run-')
    os.chdir(work)
    for _ in range(2):
        res = kernel(*targs)
        (res[0] if isinstance(res, (tuple, list)) else res).cpu()

    ntffs = sorted(glob.glob(f'{out}/**/*_vnc_0.ntff', recursive=True), key=os.path.getsize)
    ntff = ntffs[-1]
    model = os.path.basename(ntff).split('_vnc_')[0]
    neff = sorted(glob.glob(f'{os.path.dirname(ntff)}/neff_{model}_vnc_*.neff'))[0]
    js = f'{work}/trace.json'
    subprocess.run(
        [
            'neuron-explorer',
            'view',
            '-n',
            neff,
            '-s',
            ntff,
            '--output-format',
            'json',
            '--output-file',
            js,
        ],
        check=True,
        capture_output=True,
    )
    d = json.load(open(js))
    ns = int(d['metadata'][0]['last_hw_timestamp'])
    # skip the ~2 ms runtime wait at graph start
    mm = [int(i['timestamp']) for i in d['instruction'] if i.get('opcode') == 'MATMUL']
    t0 = max(0, min(mm) - 20000)
    kdma = [
        (int(r['timestamp']), int(r['timestamp']) + int(r.get('duration', 0)))
        for r in d['dma']
        if int(r.get('transfer_size', 0)) >= 512 and int(r['timestamp']) >= t0
    ]
    k0 = min(s for s, _ in kdma)
    kns = ns - k0
    print(
        f'[kprof] {a.kind} B={a.batch} S={a.seq_len}: kernel {kns / 1e3:.1f} us '
        f'(graph {ns / 1e3:.1f} us), {nbytes / 1e6:.1f} MB to read -> {nbytes / kns:.0f} GB/s',
        flush=True,
    )
    subprocess.run([sys.executable, f'{ROOT}/opt/probe/dma_profile.py', js, '--bin-us', '20'])
    from opt.probe.dma_profile import union

    busy, ops = {}, {}
    for i in d['instruction']:
        if i.get('execution_unit') != 'compute':
            continue
        s0 = int(i['timestamp'])
        busy.setdefault(i['label'], []).append((s0, s0 + int(i.get('duration', 0))))
        k = (i['label'], i.get('opcode', ''))
        ops[k] = ops.get(k, 0) + int(i.get('duration', 0))
    print('engine busy us:', {k: round(union(v) / 1e3, 1) for k, v in sorted(busy.items())})
    top = sorted(ops.items(), key=lambda kv: -kv[1])[:8]
    print('top opcodes us:', [(f'{e}:{o}', round(t / 1e3, 1)) for (e, o), t in top])
    if a.keep:
        shutil.copytree(out, a.keep, dirs_exist_ok=True)


if __name__ == '__main__':
    main()
