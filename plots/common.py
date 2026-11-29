# Style, data readers, axes, and table writer shared by the figures and tables.
import csv
import os
import sys
from decimal import ROUND_HALF_UP, Decimal

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

BATCHES = (1, 4)
CONTEXTS = (1024, 2048, 4096, 8192, 16384, 32768)

# ink, grid colors
INK, GRID = '#333333', '#e3e4df'
# default gray, tuned amber, ours blue
GRAY, AMBER, BLUE = '#666666', '#d79b00', '#1a5fb4'

# config -> color, marker, linestyle
STYLE = {
    'nxdi-default': (GRAY, '^', ':'),
    'nxdi-topk': ('#ecc370', 'D', '-.'),
    'nxdi-tuned': (AMBER, 's', '--'),
    'ours': (BLUE, 'o', '-'),
}

# white gaps between bars, grid behind
BAR = {'edgecolor': 'white', 'linewidth': 0.5, 'zorder': 3}
# gray upright n/a at the axes foot
NA = {'color': GRAY, 'fontsize': 7, 'rotation': 90, 'ha': 'center', 'va': 'bottom'}

# print size, no text under 7 pt
plt.rcParams.update(
    {
        'pdf.fonttype': 42,
        'font.family': 'DejaVu Sans',
        'font.size': 8,
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
        'legend.fontsize': 7,
        'figure.labelsize': 8,
        'axes.titlesize': 8,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.linewidth': 0.6,
        'axes.axisbelow': True,
        'text.color': INK,
        'axes.labelcolor': INK,
        'axes.edgecolor': INK,
        'xtick.color': INK,
        'ytick.color': INK,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.major.size': 2.5,
        'ytick.major.size': 2.5,
        'grid.color': GRID,
        'grid.linewidth': 0.6,
        'hatch.linewidth': 0.6,
        'lines.linewidth': 1.2,
        'lines.markersize': 4,
        'legend.frameon': False,
        'legend.borderpad': 0,
        'legend.borderaxespad': 0,
        'legend.columnspacing': 1.2,
        'legend.handlelength': 2.2,
        'legend.handletextpad': 0.4,
    }
)


def args():
    """Set the data dir and output dir from the command line."""
    global DATA, OUT
    DATA, OUT = sys.argv[1], sys.argv[2]


def path(name):
    """Path of a data file; exit 0 when it is missing."""
    if not os.path.exists(f'{DATA}/{name}'):
        print(f'skipped: no {name}')
        sys.exit(0)
    return f'{DATA}/{name}'


def label(config):
    """Report label of a config."""
    # ours-kvwrite is ours at batch 4, 32K
    return 'ours' if config == 'ours-kvwrite' else config


def rows(name):
    """Rows of a CSV file in the data dir, configs by report label."""
    with open(path(f'{name}.csv'), newline='') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if 'config' in row:
            row['config'] = label(row['config'])
    return rows


def cells(name):
    """Rows of a latency CSV by config, then (batch, seq_len)."""
    cells = {}
    for row in rows(name):
        cells.setdefault(row['config'], {})[(int(row['batch']), int(row['seq_len']))] = row
    return cells


def ms(text, step):
    """A time in ms rounded half up to a step: '9.244', '0.01' -> 9.24."""
    return Decimal(text).quantize(Decimal(step), ROUND_HALF_UP)


def table(name, lines):
    """Write a table to the output dir and print it."""
    with open(f'{OUT}/{name}.csv', 'w', newline='') as f:
        csv.writer(f, lineterminator='\n').writerows(lines)
    csv.writer(sys.stdout, lineterminator='\n').writerows(lines)


def k_label(s):
    """Tick label of a context: 8192 -> 8K."""
    return f'{s // 1024}K'


def save(fig, name):
    """Save a figure tight to its ink."""
    fig.savefig(f'{OUT}/{name}.pdf', bbox_inches='tight', pad_inches=0.01)


def batch_pair(fig, sharey=True):
    """Two panels, batch size 1 and 4, titled."""
    axes = fig.subplots(1, 2, sharey=sharey)
    for ax, b in zip(axes, BATCHES):
        ax.set_title(f'Batch size {b}')
    if sharey:
        axes[1].tick_params(labelleft=False)
    return axes


def context_axis(ax):
    """Log context axis, one tick per context."""
    ax.set_xscale('log', base=2)
    ax.set_xticks(CONTEXTS, [k_label(s) for s in CONTEXTS])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(CONTEXTS[0] / 1.4, CONTEXTS[-1] * 1.4)
    ax.grid(axis='y')


def na(ax, x):
    """Gray n/a at the foot of the axes at x."""
    ax.text(x, 0.02, 'n/a', transform=ax.get_xaxis_transform(), **NA)


def sweep(ax, cells, configs, b, key):
    """One line per config over context, n/a where any config lacks a cell."""
    for config in configs:
        color, marker, linestyle = STYLE[config]
        cfg = cells.get(config, {})
        xs = [s for s in CONTEXTS if (b, s) in cfg]
        ys = [float(cfg[(b, s)][key]) for s in xs]
        ax.plot(xs, ys, color=color, marker=marker, linestyle=linestyle, zorder=3)
    for s in CONTEXTS:
        if any((b, s) not in cells.get(config, {}) for config in configs):
            na(ax, s)


def bars(ax, labels, series):
    """Grouped bars, one group per label; series is (values, style), None if missing."""
    width = 0.8 / len(series)
    for i, (values, style) in enumerate(series):
        for x, y in enumerate(values):
            if y is not None:
                ax.bar(x + (i - (len(series) - 1) / 2) * width, y, width, **style, **BAR)
    # n/a where a group has no bars
    for x in range(len(labels)):
        if all(values[x] is None for values, _ in series):
            na(ax, x)
    # one tick per group, axis over the bars
    ax.set_xticks(range(len(labels)), labels)
    ax.spines['bottom'].set_zorder(4)
    ax.tick_params(axis='x', length=0)
    ax.set_xlim(-0.5, len(labels) - 0.5)
    ax.grid(axis='y')


def line_handles(names):
    """Legend handles of configs as their lines, in names order."""
    handles = []
    for config, name in names.items():
        color, marker, linestyle = STYLE[config]
        handles.append(Line2D([], [], color=color, marker=marker, linestyle=linestyle, label=name))
    return handles
