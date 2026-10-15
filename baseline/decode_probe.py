# Decode instruction trace by engine, attribute.py category and opcode, or its GpSimd DMA detail.
#   python decode_probe.py X.json --out X.csv [--remap OLD=NEW]   busy time and count per group
#   python decode_probe.py X.json --dma                           GpSimd DMA_DIRECT2D instructions
import argparse
import collections
import csv
import json

from attribute import ENGINES, add_remap_arg, categorize

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('trace_json')
    p.add_argument('--out', help='write the engine x category x opcode table here')
    p.add_argument('--dma', action='store_true', help='print the GpSimd DMA_DIRECT2D detail')
    add_remap_arg(p)
    args = p.parse_args()
    remap = tuple(args.remap)
    with open(args.trace_json) as f:
        d = json.load(f)
    ins = d['instruction']

    # Busy time and count per (engine, category, opcode).
    if args.out:
        agg = collections.defaultdict(lambda: [0, 0])
        for i in ins:
            if i.get('execution_unit') != 'compute' or i.get('label') not in ENGINES:
                continue
            cat = categorize(i.get('layer'), i.get('nki_source_location'), remap)
            a = agg[(ENGINES[i['label']], cat, str(i.get('opcode', '')))]
            a[0] += int(i.get('duration', 0))
            a[1] += 1
        with open(args.out, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['engine', 'category', 'opcode', 'busy_us', 'n_instr'])
            for (e, c, o), (b, n) in sorted(agg.items(), key=lambda kv: -kv[1][0]):
                w.writerow([e, c, o, round(b / 1e3, 2), n])
        print('exec_us', int(d['metadata'][0]['last_hw_timestamp']) / 1e3, 'n_instr', len(ins))

    # GpSimd DMAs: top HLO names, sample instructions, durations, time span.
    if args.dma:
        dma = [i for i in ins if i.get('label') == 'GpSimd' and i.get('opcode') == 'DMA_DIRECT2D']
        print('n', len(dma))
        by = collections.defaultdict(lambda: [0, 0])
        for i in dma:
            k = (
                i.get('hlo_name', ''),
                i.get('bir_instruction_name', '')[:60],
                i.get('layer', '')[:60],
            )
            by[k][0] += int(i.get('duration', 0))
            by[k][1] += 1
        for k, (b, n) in sorted(by.items(), key=lambda kv: -kv[1][0])[:12]:
            print(f'{b / 1e3:8.2f} ms {n:6d}  hlo={k[0][:70]!r} bir={k[1]!r} layer={k[2]!r}')
        keys = (
            'hlo_name',
            'hlo_attrs',
            'operands',
            'bir_instruction_name',
            'fully_qualified_subgraph',
            'duration',
            'evt_wait_time',
            'subgroup',
            'engine_instance_idx',
        )
        for i in dma[:2] + dma[len(dma) // 2 : len(dma) // 2 + 1]:
            print({k: str(i.get(k))[:300] for k in keys})
        durs = sorted(int(i['duration']) for i in dma)
        if durs:
            pcts = [durs[int(len(durs) * q)] for q in (0.1, 0.5, 0.9)]
            print('duration ns p10/p50/p90/max', pcts, durs[-1])
        ts = sorted(int(i['timestamp']) for i in dma)
        if ts:
            print('span ms', (ts[-1] - ts[0]) / 1e6)
