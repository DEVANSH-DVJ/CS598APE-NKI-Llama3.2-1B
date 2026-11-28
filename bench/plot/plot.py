# Report figures from the CSV tables of results/, as PDFs in one directory.
import csv
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

# repo root, above results/
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# bytes a decode step reads per core
WEIGHT_BYTES = 1235.7e6
KV_BYTES_PER_TOKEN = 16384

# linear layer FLOPs per core per token
LINEAR_FLOPS_PER_TOKEN = 0.973e9
# causal attention FLOPs per core per s^2: 16 layers x 16 heads x 4D / 2
CAUSAL_ATTN_FLOPS_PER_S2 = 128 * 256

# decode FLOPs per core: 2 per bf16 weight, one per weight byte
DECODE_FLOPS_PER_TOKEN = WEIGHT_BYTES
# decode attention FLOPs per earlier token, twice the causal half
DECODE_ATTN_FLOPS_PER_TOKEN = 2 * CAUSAL_ATTN_FLOPS_PER_S2

# roofline per core: HBM slope, PE array roof
HBM_BYTES_PER_S = 410e9
PE_FLOPS_PER_S = 92e12

# batch sizes of the cells
BATCHES = (1, 4)
# contexts, shortest first
CONTEXTS = (1024, 2048, 4096, 8192, 16384, 32768)
# cells of the versions figure, by batch size then context
PROFILED = ((1, 8192), (1, 32768), (4, 8192), (4, 32768))

# palette: text and rules, grid
INK, GRID = '#333333', '#e3e4df'
# config colors: default gray, tuned amber, ours blue
GRAY, AMBER, BLUE = '#666666', '#d79b00', '#1a5fb4'

# variants of ours: kvwrite at batch size 4 and 32K only
OURS = (
    'topk-ktrans-attn-attncte-lmhead-qkv-oproj',
    'topk-ktrans-attn-attncte-kvwrite-lmhead-qkv-oproj',
)

# line style: variant -> color, marker, linestyle
LINES = {
    'baseline': (GRAY, '^', ':'),
    'topk': ('#ecc370', 'D', '-.'),
    'topk-ktrans': (AMBER, 's', '--'),
    'ours': (BLUE, 'o', '-'),
}

# configs: variant -> name
CONFIGS = {
    'baseline': 'NxDI (default)',
    'topk-ktrans': 'NxDI (tuned)',
    'ours': 'Optimized NKI Kernels',
}

# the two NxDI configs
NXDI = {variant: CONFIGS[variant] for variant in ('baseline', 'topk-ktrans')}

# tuning steps: variant -> name
TUNING = {
    'baseline': 'NxDI (default)',
    'topk': '+ top-k kernel',
    'topk-ktrans': '+ transposed K cache = NxDI (tuned)',
}

# decode attention versions: version -> name, color, hatch
VERSIONS = {
    'tuned': ('NxDI (tuned)', AMBER, ''),
    'v2': ('v2: precomputed descriptors', '#9dbbe3', '//////'),
    'v3': ('v3: contiguous cache loads', '#5c8fd0', '......'),
    'v4': ('v4: query padded on chip', BLUE, ''),
}

# bars of every figure, white gaps, grid behind
BAR = {'edgecolor': 'white', 'linewidth': 0.5, 'zorder': 3}

# figure style at print size, no text under 7 pt
RC = {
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


def context(s):
    """Tick label of a context: 8192 -> 8K."""
    return f'{s // 1024}K'


def save(fig, path):
    """Save a figure tight to its ink."""
    fig.savefig(path, dpi=1200, bbox_inches='tight', pad_inches=0.01)


def decode_bytes(b, s):
    """Bytes a decode step reads per core: weights and KV cache."""
    return WEIGHT_BYTES + KV_BYTES_PER_TOKEN * b * s


def decode_flops(b, s):
    """FLOPs of a decode step per core: linear layers and attention."""
    return b * (DECODE_FLOPS_PER_TOKEN + DECODE_ATTN_FLOPS_PER_TOKEN * s)


def prefill_bytes(b, s):
    """Bytes a prefill moves per core: weights and KV cache per sequence."""
    return b * (WEIGHT_BYTES + KV_BYTES_PER_TOKEN * s)


def prefill_flops(b, s):
    """FLOPs of a prefill per core: linear layers and causal attention."""
    return b * (LINEAR_FLOPS_PER_TOKEN * s + CAUSAL_ATTN_FLOPS_PER_S2 * s * s)


def roof_ms(flops, nbytes):
    """Roofline in ms: the slower of HBM and the PE array."""
    return 1e3 * max(nbytes / HBM_BYTES_PER_S, flops / PE_FLOPS_PER_S)


def decode_ms(b, s):
    """Decode roofline in ms, batch b at context s."""
    return roof_ms(decode_flops(b, s), decode_bytes(b, s))


def prefill_ms(b, s):
    """Prefill roofline in ms, batch b at context s."""
    return roof_ms(prefill_flops(b, s), prefill_bytes(b, s))


def rows(name):
    """Rows of a CSV table of results/."""
    with open(f'{ROOT}/results/{name}.csv', newline='') as f:
        return list(csv.DictReader(f))


def latency_rows():
    """Rows of latency.csv per variant and cell, OURS as ours."""
    table = {}
    for row in rows('latency'):
        cell = (int(row['batch']), int(row['seq_len']))
        variant = 'ours' if row['variant'] in OURS else row['variant']
        table.setdefault(variant, {})[cell] = row
    return table


def context_axis(ax, contexts=CONTEXTS):
    """Log context axis, one tick per context."""
    ax.set_xscale('log', base=2)
    ax.set_xticks(contexts, [context(s) for s in contexts])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(contexts[0] / 1.4, contexts[-1] * 1.4)
    ax.grid(axis='y')


def sweep(ax, table, variants, b, value, contexts=CONTEXTS):
    """One line per variant over context, n/a where a cell is missing."""
    for variant in variants:
        color, marker, linestyle = LINES[variant]
        present = [s for s in contexts if (b, s) in table[variant]]
        ys = [value(b, s, table[variant][(b, s)]) for s in present]
        ax.plot(present, ys, color=color, marker=marker, linestyle=linestyle, zorder=3)

        # gap marker at each missing context
        for s in contexts:
            if s not in present:
                ax.text(
                    s,
                    0.03,
                    'n/a',
                    color=color,
                    ha='center',
                    va='bottom',
                    fontsize=7,
                    transform=ax.get_xaxis_transform(),
                )


def line_handles(names):
    """Legend handles of variants as their lines."""
    handles = []
    for variant, name in names.items():
        color, marker, linestyle = LINES[variant]
        handles.append(Line2D([], [], color=color, marker=marker, linestyle=linestyle, label=name))
    return handles


def batch_pair(fig, sharey=True):
    """Two panels, batch size 1 and 4, titled."""
    axes = fig.subplots(1, 2, sharey=sharey)
    for ax, b in zip(axes, BATCHES):
        ax.set_title(f'Batch size {b}')
    if sharey:
        axes[1].tick_params(labelleft=False)
    return axes


def latency(path, table):
    """TTFT and TPOT of every config over context."""
    fig = plt.figure(figsize=(7, 2.1), layout='constrained')
    # TTFT wider for its longer y labels
    subfigs = fig.subfigures(1, 2, wspace=0.04, width_ratios=(1.1, 1))

    # one panel pair per measure: sub-caption, label, column, y ticks and limits per batch size
    panels = [
        (
            '(a) Time to first token',
            'TTFT (ms)',
            'ttft_median_ms',
            {1: ([30, 100, 300, 1e3, 3e3], (20, 5e3)), 4: ([100, 300, 1e3, 3e3, 1e4], (80, 2e4))},
        ),
        (
            '(b) Time per output token',
            'TPOT (ms)',
            'tpot_ms',
            {1: ([6, 8, 10, 15, 20], (6, 20)), 4: ([5, 10, 20, 50], (5, 60))},
        ),
    ]
    for subfig, (caption, ylabel, key, yaxes) in zip(subfigs, panels):
        axes = batch_pair(subfig, sharey=False)
        for ax, b in zip(axes, BATCHES):
            sweep(ax, table, CONFIGS, b, lambda b, s, row: float(row[key]))
            context_axis(ax)
            ax.set_xlabel('Context length (tokens)')

            # log y fitted per panel, plain ticks
            ticks, limits = yaxes[b]
            ax.set_yscale('log')
            ax.set_yticks(ticks, [f'{t:g}' for t in ticks])
            ax.set_ylim(*limits)
            ax.yaxis.set_minor_locator(NullLocator())
        axes[0].set_ylabel(ylabel)
        subfig.supxlabel(caption)

    fig.legend(handles=line_handles(CONFIGS), loc='outside upper center', ncol=len(CONFIGS))
    save(fig, path)


def tuning(path, table):
    """TPOT of each tuning step over context."""
    fig = plt.figure(figsize=(3.33, 2.3), layout='constrained')
    axes = batch_pair(fig)
    for ax, b in zip(axes, BATCHES):
        sweep(ax, table, TUNING, b, lambda b, s, row: float(row['tpot_ms']))
        context_axis(ax)
    axes[0].set_ylabel('TPOT (ms)')
    axes[0].set_ylim(0, 60)
    axes[0].set_yticks([0, 20, 40, 60])
    fig.supxlabel('Context length (tokens)')

    # two stacked legends, centered, in the reserved top band
    first, second, third = line_handles(TUNING)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.87))
    top = fig.legend(handles=[first, second], loc='upper center', bbox_to_anchor=(0.5, 1), ncol=2)
    fig.add_artist(top)
    fig.legend(handles=[third], loc='upper center', bbox_to_anchor=(0.5, 0.94), ncol=1)
    save(fig, path)


def config_bars(ax, table, configs, b, value):
    """One bar per config and context, n/a where a cell is missing."""
    width = 0.8 / len(configs)
    for i, variant in enumerate(configs):
        color = LINES[variant][0]
        for x, s in enumerate(CONTEXTS):
            bar_x = x + (i - (len(configs) - 1) / 2) * width
            if (b, s) not in table[variant]:
                ax.text(
                    bar_x, 2, 'n/a', color=color, rotation=90, ha='center', va='bottom', fontsize=7
                )
                continue
            ax.bar(bar_x, value(b, s, table[variant][(b, s)]), width, color=color, **BAR)

    # one tick per context, axis over the bars
    ax.set_xticks(range(len(CONTEXTS)), [context(s) for s in CONTEXTS])
    ax.spines['bottom'].set_zorder(4)
    ax.tick_params(axis='x', length=0)
    ax.set_xlim(-0.5, len(CONTEXTS) - 0.5)
    ax.grid(axis='y')


def roofline(path, table):
    """Percent of the roofline of each NxDI config, per phase and cell."""
    fig = plt.figure(figsize=(7, 2.1), layout='constrained')
    subfigs = fig.subfigures(1, 2, wspace=0.04)

    # one panel pair per phase: sub-caption, kind, time column, roofline
    panels = [
        ('(a) Decode (TPOT)', 'memory', 'tpot_ms', decode_ms),
        ('(b) Prefill (TTFT)', 'compute', 'ttft_median_ms', prefill_ms),
    ]
    for subfig, (caption, kind, key, roof) in zip(subfigs, panels):
        axes = batch_pair(subfig)
        for ax, b in zip(axes, BATCHES):
            config_bars(ax, table, NXDI, b, lambda b, s, row: 100 * roof(b, s) / float(row[key]))
            ax.set_xlabel('Context length (tokens)')
        axes[0].set_ylim(0, 60)
        axes[0].set_yticks([0, 20, 40, 60])
        axes[0].set_ylabel(f'% of {kind} roofline')
        subfig.supxlabel(caption)

    handles = [Patch(color=LINES[variant][0], label=name) for variant, name in NXDI.items()]
    fig.legend(handles=handles, loc='outside upper center', ncol=len(NXDI))
    save(fig, path)


def slot_bars(ax, slots, ms, cells):
    """Fixed slots per profiled cell, n/a for a missing one."""
    width = 0.8 / len(slots)
    for x, cell in enumerate(cells):
        for i, (slot, (_, color, hatch)) in enumerate(slots.items()):
            slot_x = x + (i - (len(slots) - 1) / 2) * width
            if (cell, slot) not in ms:
                ax.text(
                    slot_x,
                    0.2,
                    'n/a',
                    rotation=90,
                    ha='center',
                    va='bottom',
                    fontsize=7,
                    zorder=5,
                    bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 0.5},
                )
                continue
            ax.bar(slot_x, ms[(cell, slot)], width, color=color, hatch=hatch, **BAR)

    # one tick per context
    ax.set_xticks(range(len(cells)), [context(s) for _, s in cells])
    ax.tick_params(axis='x', length=0)
    ax.set_xlim(-0.5, len(cells) - 0.5)
    ax.grid(axis='y')

    # legend of the slots
    return [
        Patch(facecolor=color, edgecolor='white', hatch=hatch, label=name)
        for name, color, hatch in slots.values()
    ]


def versions(path):
    """Device decode step of each attention kernel version."""
    ms = {}
    for row in rows('decode_step'):
        cell = (int(row['batch']), int(row['seq_len']))
        ms[(cell, row['version'])] = float(row['step_median_ms'])

    # profiled cells with a bar, per batch size
    panels = [
        [c for c in PROFILED if c[0] == b and any((c, v) in ms for v in VERSIONS)] for b in BATCHES
    ]
    for b, cells in zip(BATCHES, panels):
        if not cells:
            raise SystemExit(f'decode_step.csv: no profiled cell of batch size {b}')
    fig = plt.figure(figsize=(3.33, 2.4), layout='constrained')
    axes = fig.subplots(1, 2, width_ratios=[len(cells) for cells in panels])

    # one panel per batch size, y fitted to its bars
    for ax, b, cells in zip(axes, BATCHES, panels):
        ax.set_title(f'Batch size {b}')
        handles = slot_bars(ax, VERSIONS, ms, cells)
        top = max(ms[cell, v] for cell in cells for v in VERSIONS if (cell, v) in ms)
        ax.set_ylim(0, top * 1.08)
    axes[0].set_ylabel('Device decode step (ms)')
    fig.supxlabel('Context length (tokens)', fontsize=8)

    # versions in two rows on top
    fig.legend(handles=handles, loc='outside upper center', ncol=2)
    save(fig, path)


if __name__ == '__main__':
    # output dir and the figure style
    out = sys.argv[1]
    plt.rcParams.update(RC)
    os.makedirs(out, exist_ok=True)

    # draw each figure
    table = latency_rows()
    latency(f'{out}/latency.pdf', table)
    tuning(f'{out}/tuning.pdf', table)
    roofline(f'{out}/roofline.pdf', table)
    versions(f'{out}/versions.pdf')
