# Percent of the roofline that each NxDI config attains, per phase.
import common
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Llama 3.2 1B bf16 weights per core, TP 2
WEIGHT_BYTES = 1235.7e6
# KV cache bytes per token per core
KV_BYTES_PER_TOKEN = 16384
# linear layer FLOPs per core per token
LINEAR_FLOPS_PER_TOKEN = 0.973e9
# causal attention FLOPs per s^2: layers x heads x 4D / 2
CAUSAL_ATTN_FLOPS_PER_S2 = 16 * 16 * 4 * 64 // 2
# full row, not causal half
DECODE_ATTN_FLOPS_PER_TOKEN = 2 * CAUSAL_ATTN_FLOPS_PER_S2
# trn1 NeuronCore-v2: HBM B/s, bf16 PE FLOP/s
HBM_BYTES_PER_S = 410e9
PE_FLOPS_PER_S = 92e12

NAMES = {'nxdi-default': 'NxDI (default)', 'nxdi-tuned': 'NxDI (tuned)'}


def roof_ms(flops, nbytes):
    """Roofline in ms: the slower of HBM and the PE array."""
    return 1e3 * max(nbytes / HBM_BYTES_PER_S, flops / PE_FLOPS_PER_S)


def decode_ms(b, s):
    """Decode roofline: weights and KV cache, linear layers and attention."""
    nbytes = WEIGHT_BYTES + KV_BYTES_PER_TOKEN * b * s
    # 2 FLOPs per 2-byte weight
    return roof_ms(b * (WEIGHT_BYTES + DECODE_ATTN_FLOPS_PER_TOKEN * s), nbytes)


def prefill_ms(b, s):
    """Prefill roofline: per sequence, linear layers and causal attention."""
    nbytes = b * (WEIGHT_BYTES + KV_BYTES_PER_TOKEN * s)
    return roof_ms(b * (LINEAR_FLOPS_PER_TOKEN * s + CAUSAL_ATTN_FLOPS_PER_S2 * s * s), nbytes)


def percent(cells, config, b, s, key, roof):
    """Percent of the roofline a cell attains, None when missing."""
    row = cells.get(config, {}).get((b, s))
    return None if row is None else 100 * roof(b, s) / float(row[key])


if __name__ == '__main__':
    common.args()
    cells = common.cells('tuning')
    labels = [common.k_label(s) for s in common.CONTEXTS]
    fig = plt.figure(figsize=(7, 2.1), layout='constrained')
    subfigs = fig.subfigures(1, 2, wspace=0.04)
    # caption, roofline kind, time column, roofline
    panels = [
        ('(a) Decode (TPOT)', 'memory', 'tpot_ms', decode_ms),
        ('(b) Prefill (TTFT)', 'compute', 'ttft_ms', prefill_ms),
    ]
    for subfig, (caption, kind, key, roof) in zip(subfigs, panels):
        axes = common.batch_pair(subfig)
        for ax, b in zip(axes, common.BATCHES):
            series = []
            for config in NAMES:
                values = [percent(cells, config, b, s, key, roof) for s in common.CONTEXTS]
                series.append((values, {'color': common.STYLE[config][0]}))
            common.bars(ax, labels, series)
            ax.set_xlabel('Context length (tokens)')
        # report axis limits
        axes[0].set_ylim(0, 60)
        axes[0].set_yticks([0, 20, 40, 60])
        axes[0].set_ylabel(f'% of {kind} roofline')
        subfig.supxlabel(caption)
    handles = [Patch(color=common.STYLE[c][0], label=name) for c, name in NAMES.items()]
    fig.legend(handles=handles, loc='outside upper center', ncol=len(NAMES))
    common.save(fig, 'figure-3-roofline')
