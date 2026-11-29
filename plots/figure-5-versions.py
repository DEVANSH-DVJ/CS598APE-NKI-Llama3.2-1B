# Decode step of each decode attention version.
import common
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# version -> name, color, hatch
VERSIONS = {
    'tuned': ('NxDI (tuned)', common.AMBER, ''),
    'v2': ('v2: precomputed descriptors', '#9dbbe3', '//////'),
    'v3': ('v3: contiguous cache loads', '#5c8fd0', '......'),
    'v4': ('v4: query padded on chip', common.BLUE, ''),
}

if __name__ == '__main__':
    common.args()
    # device decode step by (batch, context, version)
    ms = {}
    for row in common.rows('versions'):
        ms[(int(row['batch']), int(row['seq_len']), row['version'])] = float(row['step_ms'])
    # contexts per batch size
    cells = {}
    for b, s, _ in ms:
        cells.setdefault(b, set()).add(s)
    batches = [b for b in common.BATCHES if b in cells]
    fig = plt.figure(figsize=(3.33, 2.4), layout='constrained')
    ratios = [len(cells[b]) for b in batches]
    axes = fig.subplots(1, len(batches), width_ratios=ratios, squeeze=False)[0]

    # one panel per batch size
    for ax, b in zip(axes, batches):
        contexts = sorted(cells[b])
        series = []
        for v, (_, color, hatch) in VERSIONS.items():
            values = [ms.get((b, s, v)) for s in contexts]
            series.append((values, {'color': color, 'hatch': hatch}))
        common.bars(ax, [common.k_label(s) for s in contexts], series)
        # report axis limits: 8% over the tallest bar
        ax.set_ylim(0, 1.08 * max(y for values, _ in series for y in values if y is not None))
        ax.set_title(f'Batch size {b}')
    axes[0].set_ylabel('Device decode step (ms)')
    fig.supxlabel('Context length (tokens)')

    # versions in two rows on top
    handles = []
    for name, color, hatch in VERSIONS.values():
        handles.append(Patch(facecolor=color, edgecolor='white', hatch=hatch, label=name))
    fig.legend(handles=handles, loc='outside upper center', ncol=2)
    common.save(fig, 'figure-5-versions')
