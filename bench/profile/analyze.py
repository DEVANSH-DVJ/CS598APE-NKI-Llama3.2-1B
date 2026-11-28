# Engine summary, operator split, opcodes, and DMA of one capture.py profile, as CSV tables.
import argparse
import glob
import json
import os
import subprocess
import tempfile

from bench.common import write_rows
from bench.profile.attribute import attribute

# system-trace model names of the two graphs
GRAPHS = {'context_encoding': 'prefill', 'token_generation': 'decode'}

# engine summary fields copied into engines.csv
ENGINE_KEYS = [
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

# peak host memory of a JSON export per NTFF byte
EXPORT_BYTES_PER_NTFF_BYTE = 150


def explorer(*args, stdout=None):
    """Run neuron-explorer view with these arguments."""
    subprocess.run(['neuron-explorer', 'view', *args], check=True, stdout=stdout)


def export(neff, ntff, path):
    """Instruction and DMA trace of one graph as JSON."""
    explorer('-n', neff, '-s', ntff, '--output-format', 'json', '--output-file', path)


def graphs(profile, tmp):
    """{model_id: (graph, rank-0 exec durations in time order)} from a profile's system trace."""
    # export the system trace as json
    sys_json = f'{tmp}/system.json'
    explorer(
        '-d',
        profile,
        '--ignore-device-profile',
        '--output-format',
        'json',
        '--output-file',
        sys_json,
    )
    with open(sys_json) as f:
        events = json.load(f)['trace_event']

    # collect the rank-0 executions of each graph
    found = {}
    for event in events:
        if event.get('name') == 'nc_exec_running' and event.get('nc_idx') == 0:
            names = (name for key, name in GRAPHS.items() if key in event['model_name'])
            graph = next(names, None)
            if graph:
                _, runs = found.setdefault(str(event['model_id']), (graph, []))
                runs.append((event['timestamp'], event['duration']))

    # durations of each graph in time order
    ordered = {}
    for model_id, (graph, runs) in found.items():
        ordered[model_id] = (graph, [duration for _, duration in sorted(runs)])
    return ordered


def graph_files(run_dir, model_id):
    """Rank-0 NEFF and NTFF of one graph in a profile's run dir."""
    neff = sorted(glob.glob(f'{run_dir}/neff_{model_id}_vnc_*.neff'))[0]
    return neff, f'{run_dir}/{model_id}_vnc_0.ntff'


if __name__ == '__main__':
    # parse the profile dir and flags
    parser = argparse.ArgumentParser()
    parser.add_argument('profile', help='a capture.py profile dir, $DATA_DIR/profiles/<tag>')
    parser.add_argument('--out', help='directory of the CSV tables, the profile dir by default')
    parser.add_argument(
        '--remap',
        action='append',
        default=[],
        type=lambda r: tuple(r.split('=', 1)),
        metavar='OLD=NEW',
        help='rewrite source paths recorded on another host',
    )
    args = parser.parse_args()

    # locate the run dir and the host memory
    profile_dir = os.path.abspath(args.profile)
    tag = os.path.basename(profile_dir)
    (run_dir,) = glob.glob(f'{profile_dir}/i-*/*')
    memory = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')

    tables = dict(engines=[], operators=[], opcodes=[], dma=[])
    with tempfile.TemporaryDirectory() as tmp:
        # find the graphs in the system trace
        found = graphs(profile_dir, tmp)

        # every graph must fit before any export
        for model_id, (graph, _) in found.items():
            ntff_bytes = os.path.getsize(graph_files(run_dir, model_id)[1])
            need = EXPORT_BYTES_PER_NTFF_BYTE * ntff_bytes
            if need > memory:
                raise SystemExit(
                    f'[analyze] {graph} export needs about {need / 1e9:.0f} GB of '
                    f'{memory / 1e9:.0f} GB: run analyze.py on a large-memory host'
                )

        for model_id, (graph, durations) in found.items():
            # read the engine summary of this graph
            neff, ntff = graph_files(run_dir, model_id)
            with open(f'{tmp}/summary.json', 'w') as f:
                explorer('-n', neff, '-s', ntff, '--output-format', 'summary-json', stdout=f)
            with open(f'{tmp}/summary.json') as f:
                summary = json.load(f)

            # one summary dict, possibly wrapped in a list and a one-key dict
            summary = summary[0] if isinstance(summary, list) else summary
            summary = next(iter(summary.values())) if len(summary) == 1 else summary

            # attribute the exported trace to operators
            trace_path = f'{tmp}/trace.json'
            export(neff, ntff, trace_path)
            window_us, truncated, operators, opcodes, dma = attribute(trace_path, args.remap)
            os.remove(trace_path)

            # the device profile has the first run, the system trace all
            later = ''
            if len(durations) > 1:
                later_runs = sorted(durations[1:])
                later = later_runs[len(later_runs) // 2] / 1e3

            # add this graph's engine row
            key = dict(tag=tag, graph=graph)
            tables['engines'].append(
                dict(
                    key,
                    profiled_exec_us=round(durations[0] / 1e3, 1),
                    later_exec_median_us=round(later, 1) if later else '',
                    n_exec=len(durations),
                    window_us=round(window_us, 1),
                    truncated=truncated,
                    **{k: summary[k] for k in ENGINE_KEYS},
                )
            )

            # add this graph's operator, opcode, and DMA rows
            tables['operators'] += [dict(key, **row) for row in operators]
            tables['opcodes'] += [dict(key, **row) for row in opcodes]
            tables['dma'] += [dict(key, **row) for row in dma]

            # print the operator split of this graph
            print(f'[analyze] {tag} {graph}: {window_us:.1f} us, truncated {truncated}')
            for row in operators:
                share = f'{100 * row["share"]:5.1f}%'
                print(f'[analyze]   {row["operator"]:20s} {row["wall_us"]:10.1f} us {share}')

    # write every table as csv
    for name, rows in tables.items():
        write_rows(f'{args.out or profile_dir}/{name}.csv', rows, ['tag', 'graph'])
