# First divergence between two logprob_check.py outputs and the top-2 gaps there.
import json
import sys

a, b = (json.load(open(f)) for f in sys.argv[1:3])
for s, (x, y) in enumerate(zip(a['seqs'], b['seqs'])):
    div = next((i for i, (p, q) in enumerate(zip(x, y)) if p[0] != q[0]), None)
    if div is None:
        lp = max(abs(p[1][0][1] - q[1][0][1]) for p, q in zip(x, y))
        print(f'seq {s}: {len(x)} tokens equal, max |chosen logprob diff| {lp:.4f}')
        continue
    gap = [v[div][1][0][1] - v[div][1][1][1] for v in (x, y)]
    lp = max((abs(p[1][0][1] - q[1][0][1]) for p, q in zip(x[:div], y[:div])), default=0.0)
    print(
        f'seq {s}: first difference at step {div}: top-2 gap there {gap[0]:.4f} (ref) / '
        f'{gap[1]:.4f} (variant); max |chosen logprob diff| before it {lp:.4f}'
    )
