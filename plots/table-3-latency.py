# TTFT and TPOT of the three configs per batch and context.
import common

CONFIGS = ('nxdi-default', 'nxdi-tuned', 'ours')
# column, rounding step as the report prints it
METRICS = (('ttft_ms', '0.1'), ('tpot_ms', '0.01'))

if __name__ == '__main__':
    common.args()
    cells = {(r['config'], int(r['batch']), int(r['seq_len'])): r for r in common.rows('latency')}
    contexts = sorted({s for _, _, s in cells})

    # one column per metric, batch, config
    columns = [(key, step, b, c) for key, step in METRICS for b in common.BATCHES for c in CONFIGS]
    lines = [['seq_len'] + [f'{key}_b{b}_{c}' for key, _, b, c in columns]]
    for s in contexts:
        row = [s]
        for key, step, b, c in columns:
            cell = cells.get((c, b, s))
            row.append(common.ms(cell[key], step) if cell else '')
        lines.append(row)
    common.table('table-3-latency', lines)
