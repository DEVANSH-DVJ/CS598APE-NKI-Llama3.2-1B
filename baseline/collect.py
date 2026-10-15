# Merge the instance's and sprc's outputs into results/.
#   python collect.py <instance results> <sprc results> [--out <dir>]
# <instance results> is a copy of $WORK/results, <sprc results> is $SPRC_WORK/results.
# Profiles retaken with a full trace (tag suffix _instruction512) replace the capped ones under the
# plain tag, and sprc attribution files replace the instance's.
import argparse
import csv
import glob
import os
import shutil

FULL = '_instruction512'
SKIP = ('_ev64', '_ev256', '_ev512')  # buffer-size experiments
# Prefill rows from traces cut at 2^22 instructions; kept only as a full retake.
CAPPED = {
    ('b1_s8192_tp2', 'prefill'),
    ('b4_s8192_tp2', 'prefill'),
    ('b1_s8192_tp2_noflow', 'prefill'),
}

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('instance', help='copy of $WORK/results from the instance')
    p.add_argument('sprc', help='$SPRC_WORK/results on sprc')
    here = os.path.dirname(os.path.abspath(__file__))
    p.add_argument('--out', default=f'{here}/results')
    args = p.parse_args()
    inst, sprc, R = args.instance, args.sprc, args.out

    # Benchmarks and decode probes
    for f in glob.glob(f'{inst}/*.json'):
        shutil.copy(f, R)
    if os.path.isdir(f'{inst}/validation'):
        shutil.copytree(f'{inst}/validation', f'{R}/validation', dirs_exist_ok=True)
    if os.path.isdir(f'{sprc}/decode_probe'):
        shutil.copytree(f'{sprc}/decode_probe', f'{R}/decode_probe', dirs_exist_ok=True)

    # Attribution files: a full trace beats a capped one, sprc beats the instance.
    A = f'{R}/attribution'
    os.makedirs(A, exist_ok=True)
    sources = [
        (0, f'{inst}/attribution/*_*.csv'),
        (1, f'{sprc}/*_*.csv'),
        (1, f'{sprc}/*_window.json'),
    ]
    best = {}
    for rank, pattern in sources:
        for f in glob.glob(pattern):
            name = os.path.basename(f)
            if name == 'engines.csv' or any(s in name for s in SKIP):
                continue
            r = rank + (2 if FULL in name else 0)
            out = name.replace(FULL, '')
            if r >= best.get(out, (-1, None))[0]:
                best[out] = (r, f)
    for out, (_, f) in best.items():
        shutil.copy(f, f'{A}/{out}')

    # Engine summaries: same rule, one row per (tag, graph).
    rows = {}
    with open(f'{inst}/attribution/engines.csv') as fh:
        rd = csv.DictReader(fh)
        fields = rd.fieldnames
        for row in rd:
            if any(s in row['tag'] for s in SKIP):
                continue
            full = FULL in row['tag']
            row['tag'] = row['tag'].replace(FULL, '')
            key = (row['tag'], row['graph'])
            if full or not rows.get(key, (False,))[0]:
                rows[key] = (full, row)
    with open(f'{A}/engines.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for key, (full, row) in sorted(rows.items()):
            if key in CAPPED and not full:
                continue
            w.writerow(row)
    print(f'{len(best)} attribution files, {len(rows)} engine rows -> {A}')
