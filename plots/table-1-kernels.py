# TPOT or TTFT without and with each of our kernels, batch 1.
import common

TPOT, TTFT = 'tpot_ms', 'ttft_ms'
# rounding step per column, as the report prints it
STEP = {TPOT: '0.01', TTFT: '1'}

# kernel, what it replaces, column, config without, config with
ROWS = [
    ('Attention', 'generated code', TPOT, 'nxdi-tuned', 'attn'),
    ('LM head, sampling', 'final RMSNorm, LM head, top-k kernel', TPOT, 'attn', 'lmhead'),
    ('QKV, output projection', 'RMSNorm, QKV, RoPE, output projection', TPOT, 'lmhead', 'ours'),
    ('Attention', 'flash attention kernel', TTFT, 'attn', 'attn-prefill'),
    ('MLP', 'RMSNorm, MLP', TTFT, 'attn-prefill', 'mlp'),
]

if __name__ == '__main__':
    common.args()
    # batch 1 rows by (config, seq_len)
    cells = {(r['config'], int(r['seq_len'])): r for r in common.rows('kernels')}
    contexts = sorted({s for _, s in cells})

    # one row per kernel and context with both configs
    lines = [['kernel', 'replaces', 'metric', 'seq_len', 'without', 'with']]
    for kernel, replaces, key, off, on in ROWS:
        for s in contexts:
            if (off, s) in cells and (on, s) in cells:
                times = [common.ms(cells[(c, s)][key], STEP[key]) for c in (off, on)]
                lines.append([kernel, replaces, key, s, *times])
    common.table('table-1-kernels', lines)
