# DMA bytes, queues, descriptor types and rate of an exported trace.
#   python opt/probe/dma_profile.py X.json [--bin-us 100]
import argparse
import collections
import json


def union(intervals):
    tot, cs, ce = 0, None, None
    for s, e in sorted(intervals):
        if ce is None or s > ce:
            tot += 0 if ce is None else ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    return tot + (0 if ce is None else ce - cs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('trace_json')
    p.add_argument('--bin-us', type=int, default=100)
    a = p.parse_args()
    d = json.load(open(a.trace_json))
    total_ns = int(d['metadata'][0]['last_hw_timestamp'])
    peak = d['metadata'][0].get('dma_ddr_bandwidth', 0) / 1e9
    names = {str(q['q_idx']): q['q_name'] for q in d.get('dma_queues_info', [])}
    by_q, by_type, eng_busy = (
        collections.Counter(),
        collections.Counter(),
        collections.defaultdict(list),
    )
    bins = collections.Counter()
    first, last, total = None, 0, 0
    binw = a.bin_us * 1000
    for r in d['dma']:
        sz, t = int(r.get('transfer_size', 0)), int(r['timestamp'])
        e = t + int(r.get('duration', 0))
        q = r['subgroup'].split('-')[0]
        by_q[names.get(q.lstrip('Q'), q)] += sz
        by_type[r.get('queue_type', '?')] += sz
        eng_busy[r.get('dma_engine')].append((t, e))
        bins[t // binw] += sz
        total += sz
        if sz >= 512:
            first = t if first is None else min(first, t)
            last = max(last, e)
    window = (last - first) if first is not None else 0
    print(f'graph {total_ns / 1e6:.3f} ms, DMA {total / 1e6:.1f} MB (peak {peak:.0f} GB/s)')
    if window:
        print(
            f'packets >= 512 B move in {first / 1e6:.3f}..{last / 1e6:.3f} ms: '
            f'{total / window:.0f} GB/s over that window'
        )
    print('by queue (MB):', [(k, round(v / 1e6, 1)) for k, v in by_q.most_common(6)])
    print('by descriptor type (MB):', [(k, round(v / 1e6, 1)) for k, v in by_type.most_common()])
    busy = sorted((union(v) / 1e6 for v in eng_busy.values()), reverse=True)
    print(
        f'{len(busy)} DMA engines, busy ms max/median/min: {busy[0]:.2f} / '
        f'{busy[len(busy) // 2]:.2f} / {busy[-1]:.2f}'
    )
    n = total_ns // binw + 1
    print(f'GB/s per {a.bin_us} us:', ' '.join(str(int(bins[i] / binw)) for i in range(n)))


if __name__ == '__main__':
    main()
