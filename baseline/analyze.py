# Engine summary and operator split of one capture.py profile.
#   python analyze.py $WORK/profiles/<tag>
# Writes the system trace and engine summaries to $WORK/analysis/<tag>/, and <graph>_<tag>_*.csv
# plus one engines.csv row per graph to $WORK/results/attribution/. Graphs come from the system
# trace (prefill = context encoding, decode = token generation); rank 0 (vnc_0) only.
# A summary_<graph>.json already in the analysis dir (e.g. made on sprc) is reused.
import csv
import glob
import json
import os
import subprocess
import sys

from attribute import attribute
from common import WORK

# Host RAM per NTFF byte is ~30x for the engine summary and ~150x for the JSON export.
SUMMARY_MAX_NTFF = 4e8
EXPORT_MAX_NTFF = 100e6
# System-trace model names of the two graphs.
GRAPHS = {'context_encoding': 'prefill', 'token_generation': 'decode'}
ENGINE_KEYS = [
    'total_time',
    'tensor_engine_active_time_percent',
    'vector_engine_active_time_percent',
    'scalar_engine_active_time_percent',
    'gpsimd_engine_active_time_percent',
    'dma_active_time_percent',
    'cc_op_active_time_percent',
    'mfu_estimated_percent',
    'mbu_estimated_percent',
    'hbm_read_bytes',
    'model_flops',
]


def explorer(*args, stdout=None):
    cmd = ['neuron-explorer', 'view', *args]
    subprocess.run(cmd, check=True, stdout=stdout, stderr=subprocess.DEVNULL)


def graphs(sys_json):
    """{model_id: (graph, rank-0 exec durations in time order)} from a system trace."""
    kinds = {}
    with open(sys_json) as f:
        events = json.load(f)['trace_event']
    for e in events:
        if e.get('name') == 'nc_exec_running' and e.get('nc_idx') == 0:
            kind = next((g for m, g in GRAPHS.items() if m in e['model_name']), None)
            if kind:
                ev = (e['timestamp'], e['duration'])
                kinds.setdefault(str(e['model_id']), (kind, []))[1].append(ev)
    return {k: (kind, [d for _, d in sorted(ev)]) for k, (kind, ev) in kinds.items()}


if __name__ == '__main__':
    prof = os.path.abspath(sys.argv[1])
    tag = os.path.basename(prof)
    work = f'{WORK}/analysis/{tag}'
    out = f'{WORK}/results/attribution'
    os.makedirs(work, exist_ok=True)
    os.makedirs(out, exist_ok=True)

    sys_json = f'{work}/system.json'
    if not os.path.exists(sys_json):
        system_only = ('-d', prof, '--ignore-device-profile')
        explorer(*system_only, '--output-format', 'json', '--output-file', sys_json)
    run_dir = glob.glob(f'{prof}/i-*/*')[0]
    rows = []
    for model_id, (kind, durs) in graphs(sys_json).items():
        neff = sorted(glob.glob(f'{run_dir}/neff_{model_id}_vnc_*.neff'))[0]
        ntff = f'{run_dir}/{model_id}_vnc_0.ntff'
        size_mb = os.path.getsize(ntff) / 1e6
        summary = f'{work}/summary_{kind}.json'
        if not os.path.exists(summary):
            if os.path.getsize(ntff) > SUMMARY_MAX_NTFF:
                print(
                    f'== {tag} {kind}: NTFF {size_mb:.0f} MB, skipped here',
                    '(sprc/fetch_and_attribute.sh)',
                )
                continue
            with open(summary, 'w') as f:
                explorer('-n', neff, '-s', ntff, '--output-format', 'summary-json', stdout=f)
        with open(summary) as f:
            s = json.load(f)
        s = s[0] if isinstance(s, list) else s
        s = next(iter(s.values())) if len(s) == 1 else s
        # The device profile covers the first execution; later ones come from the system trace.
        later = sorted(durs[1:])[len(durs[1:]) // 2] / 1e6 if len(durs) > 1 else None
        rows.append(
            dict(
                tag=tag,
                graph=kind,
                profiled_exec_ms=durs[0] / 1e6,
                later_exec_ms_median=later,
                n_exec=len(durs),
                **{k: s.get(k) for k in ENGINE_KEYS},
            )
        )
        if os.path.getsize(ntff) > EXPORT_MAX_NTFF:
            print(f'== {tag} {kind}: NTFF {size_mb:.0f} MB, engine summary only')
            continue
        trace = f'{work}/{kind}_vnc0.json'
        explorer('-n', neff, '-s', ntff, '--output-format', 'json', '--output-file', trace)
        print(f'== {tag} {kind}')
        attribute(trace, f'{out}/{kind}_{tag}')
        os.remove(trace)  # 0.3-1 GB each; the CSVs keep what is needed

    path = f'{out}/engines.csv'
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
