# TPOT of NxDI as top-k and transposed K cache switch on.
import common
import matplotlib.pyplot as plt

NAMES = {
    'nxdi-default': 'NxDI (default)',
    'nxdi-topk': '+ top-k kernel',
    'nxdi-tuned': '+ transposed K cache = NxDI (tuned)',
}

if __name__ == '__main__':
    common.args()
    cells = common.cells('tuning')
    fig = plt.figure(figsize=(3.33, 2.3), layout='constrained')
    axes = common.batch_pair(fig)
    for ax, b in zip(axes, common.BATCHES):
        common.sweep(ax, cells, NAMES, b, 'tpot_ms')
        common.context_axis(ax)
    axes[0].set_ylabel('TPOT (ms)')
    # report axis limits
    axes[0].set_ylim(0, 60)
    axes[0].set_yticks([0, 20, 40, 60])
    fig.supxlabel('Context length (tokens)')

    # two stacked legends in the top band
    first, second, third = common.line_handles(NAMES)
    # panels in the lower 87%, legend rows at 100% and 94%
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.87))
    top = fig.legend(handles=[first, second], loc='upper center', bbox_to_anchor=(0.5, 1), ncol=2)
    fig.add_artist(top)
    fig.legend(handles=[third], loc='upper center', bbox_to_anchor=(0.5, 0.94), ncol=1)
    common.save(fig, 'figure-2-tuning')
