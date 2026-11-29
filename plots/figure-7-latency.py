# TTFT and TPOT of the three configs over context.
import common
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

NAMES = {
    'nxdi-default': 'NxDI (default)',
    'nxdi-tuned': 'NxDI (tuned)',
    'ours': 'Optimized NKI Kernels',
}

# caption, y label, column, report axis limits: batch -> (log ticks, y limits)
PANELS = [
    (
        '(a) Time to first token',
        'TTFT (ms)',
        'ttft_ms',
        {1: ((30, 100, 300, 1e3, 3e3), (20, 5e3)), 4: ((100, 300, 1e3, 3e3, 1e4), (80, 2e4))},
    ),
    (
        '(b) Time per output token',
        'TPOT (ms)',
        'tpot_ms',
        {1: ((6, 8, 10, 15, 20), (6, 20)), 4: ((5, 10, 20, 50), (5, 60))},
    ),
]

if __name__ == '__main__':
    common.args()
    cells = common.cells('latency')
    fig = plt.figure(figsize=(7, 2.1), layout='constrained')
    # TTFT wider for its longer y labels
    subfigs = fig.subfigures(1, 2, wspace=0.04, width_ratios=(1.1, 1))
    for subfig, (caption, ylabel, key, yaxes) in zip(subfigs, PANELS):
        axes = common.batch_pair(subfig, sharey=False)
        for ax, b in zip(axes, common.BATCHES):
            common.sweep(ax, cells, NAMES, b, key)
            common.context_axis(ax)
            ax.set_xlabel('Context length (tokens)')
            # report axis limits: log y, plain ticks
            ticks, limits = yaxes[b]
            ax.set_yscale('log')
            ax.set_yticks(ticks, [f'{t:g}' for t in ticks])
            ax.set_ylim(*limits)
            ax.yaxis.set_minor_locator(NullLocator())
        axes[0].set_ylabel(ylabel)
        subfig.supxlabel(caption)
    fig.legend(handles=common.line_handles(NAMES), loc='outside upper center', ncol=len(NAMES))
    common.save(fig, 'figure-7-latency')
