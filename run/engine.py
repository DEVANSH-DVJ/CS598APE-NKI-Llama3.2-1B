import os

from configs import CONFIGS

DATA = os.environ['DATA_DIR']
MODEL = f'{DATA}/models/Llama-3.2-1B'
TP = 2
# shipped builds, from the release archives
NEFFS = f'{DATA}/neffs'
# COMPILE=1 recompiles cells up to this context
COMPILE_MAX = 4096


def build_dir(config, batch, seq_len, root=NEFFS):
    """Build dir of one cell under root."""
    return f'{root}/{config}_b{batch}_s{seq_len}'


def setup(config, batch, seq_len, path):
    """NxDI override of one config; sets its kernels and build dir."""
    override, kernels = CONFIGS[config]
    # set before vLLM loads NxDI
    os.environ['NKI_KERNELS'] = ','.join(kernels)
    os.environ['NEURON_COMPILED_ARTIFACTS'] = path
    return {'enable_bucketing': False, **override}


def build(config, batch, seq_len):
    """vLLM engine of one config, loaded from $DATA_DIR/neffs or compiled with COMPILE=1."""
    # recompile small cells into $DATA_DIR/compiled
    if os.environ.get('COMPILE') == '1' and seq_len <= COMPILE_MAX:
        path = build_dir(config, batch, seq_len, f'{DATA}/compiled')
    else:
        path = build_dir(config, batch, seq_len)
        # never let vLLM compile a shipped cell
        if not os.path.exists(f'{path}/model.pt'):
            raise SystemExit(f'{path}: no shipped build, run run/compile.py')
    override = setup(config, batch, seq_len, path)
    from vllm import LLM

    return LLM(
        model=MODEL,
        tensor_parallel_size=TP,
        max_num_seqs=batch,
        max_model_len=seq_len,
        enable_prefix_caching=False,
        additional_config={'override_neuron_config': override},
    )
