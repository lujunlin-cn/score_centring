"""CPU-only checkpoint replay on both archived eight-group engineering updates.

    python3 -Bu probe_streaming_checkpoint.py cpu-01

Use --node 0 or --node 1 with unique labels if the two sources live on different hosts.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import re
import shutil
import socket
import sys
import time
from unittest.mock import patch

import streaming_checkpoint


CODE = Path('/root/work/hajimi2026/releases/gsc06-formal-2210709/code')
BASE = Path('/root/work/filestorage/ckpt/exp002-v06')
OUTPUT = BASE / 'engineering-checkpoint-stream'
PARAMETERS = (596049920, 1720574976)


class CpuModel:
    """Named BF16 destinations for the production TrialLearner.restore and project paths."""
    def __init__(self, shapes):
        import torch
        self.tensors = {key: torch.zeros(shape, device='cpu', dtype=torch.bfloat16)
                        for key, shape in shapes.items()}

    def named_parameters(self):
        return self.tensors.items()


def read(path):
    return json.loads(path.read_bytes())


def source_identity(source, name):
    from build_data import sha
    inputs = read(source / 'input.json')
    summary = read(source / 'summary.json')
    entry = read(source / 'update_A.json')
    traces = [sha(source / f'group_{i}.json') for i in range(8)]
    if (inputs.get('engineering_only') is not True or inputs['model'] != name
            or inputs['groups'] != 8 or inputs['group_size'] != 8 or inputs['batch'] != 2
            or inputs['purpose'] != 'training' or summary['inputs'] != inputs
            or summary['arms']['A'] != entry or summary['hashes'] != traces
            or summary['replayed'] != 8 or summary['max_q_error'] != 0 or not summary['verified_q']
            or (source / 'failure.json').exists()):
        raise ValueError('Incomplete or inconsistent engineering update')
    return entry, dict(arm='A', traces=traces, source=sha(source / 'input.json'), step=1)


def replay(source, output, name, parameter_count):
    import torch
    import recovery_gate
    from build_data import record, sha
    from recovery_gate import TrialLearner, tensor_digest

    entry, metadata = source_identity(source, name)
    src = source / 'A.pt'
    path = output / 'A.pt'
    result = dict(model=name, engineering_only=True, source=str(src), device='cpu',
                  historical_save_s=entry['save_s'], historical_restore_s=entry['restore_check_s'])
    start = time.monotonic()
    result['source_sha256'] = sha(src)
    result['source_hash_s'] = time.monotonic() - start
    if result['source_sha256'] != entry['checkpoint_sha256']:
        raise ValueError('Source checksum mismatch')
    state = torch.load(src, map_location='cpu', mmap=True, weights_only=True)
    shapes = {k: value.shape for k, value in state['master'].items()}
    optimizer = state['optimizer']
    group, = optimizer['param_groups']
    if (state['metadata'] != metadata or optimizer['state'] or group['lr'] != 0.01
            or group['momentum'] != 0 or group['weight_decay'] != 0
            or group['params'] != list(range(len(shapes)))
            or any(v.dtype != torch.float32 for v in state['master'].values())
            or sum(v.numel() for v in state['master'].values()) != parameter_count):
        raise ValueError('Incompatible checkpoint contents')
    record(output / 'source.json', result)
    print('INPUT', name, src.stat().st_size, result['source_hash_s'], flush=True)
    metrics = {}
    pin = streaming_checkpoint.save_state(path, state, metrics=metrics)
    del state
    record(output / 'save.json', metrics)
    result['save'] = metrics
    result['same_archive_as_source'] = pin == entry['checkpoint_sha256']
    print('SAVED', name, metrics, flush=True)

    restored = TrialLearner(CpuModel(shapes))

    def observe_sha(file):
        started = time.monotonic()
        digest = sha(file)
        result['reread_s'] = time.monotonic() - started
        result['reread_sha256'] = digest
        return digest

    # Restore reads every byte and checks the supplied digest. Time that call
    # to build_data.sha without adding another full pass through the archive.
    start = time.monotonic()
    with patch.object(recovery_gate, 'sha', observe_sha):
        restored.restore(path, pin, metadata)
    result['restore_s'] = time.monotonic() - start
    result['master'] = tensor_digest(restored.master)
    result['projected'] = tensor_digest(dict(restored.model.named_parameters()))
    if (result['reread_sha256'] != pin or result['master'] != entry['master']
            or result['projected'] != entry['projected'] or restored.optimizer.state_dict() != optimizer):
        raise ValueError('Checkpoint hash, FP32 master, BF16 projection or optimizer changed')
    result['verified'] = True
    record(output / 'verified.json', result)
    print('VERIFIED', name, result['same_archive_as_source'], result['reread_s'], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label')
    parser.add_argument('--node', choices=(0, 1), type=int)
    args = parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}', args.label):
        parser.error('Expected a new single directory label')
    nodes = [0, 1] if args.node is None else [args.node]
    os.environ.update(OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='4',
                      TORCH_DEVICE_BACKEND_AUTOLOAD='0')
    sys.path.insert(0, str(CODE))
    import torch
    from build_data import MODELS, record, sha
    output = OUTPUT / args.label
    if OUTPUT.resolve() != OUTPUT:
        raise ValueError('Unexpected output root')
    output.mkdir(parents=True, exist_ok=False)
    try:
        sources = {n: BASE / f'workspaces/engineering-14-eight-{n}-01' for n in nodes}
        for source in sources.values():
            if source.resolve(strict=True) != source or (source / 'A.pt').resolve(strict=True) != source / 'A.pt':
                raise ValueError('Unexpected source path')
        free = shutil.disk_usage(output).free
        required = sum((source / 'A.pt').stat().st_size for source in sources.values()) + 2**26
        files = [Path(__file__), Path(streaming_checkpoint.__file__), CODE/'recovery_gate.py', CODE/'build_data.py']
        record(output / 'input.json', dict(engineering_only=True, command=sys.argv, python=sys.version,
               torch=str(torch.__version__), host=socket.gethostname(), time=time.time(), free=free,
               required=required, nodes=nodes, files={p.name: sha(p) for p in files}))
        if free < required:
            raise RuntimeError('Insufficient space for the requested replicas')
        results = {}
        for node in nodes:
            name = MODELS[node]
            folder = output / name
            folder.mkdir()
            results[name] = replay(sources[node], folder, name, PARAMETERS[node])
            gc.collect()
        record(output / 'summary.json', results)
    except BaseException as error:
        record(output / 'failure.json', dict(error=repr(error), time=time.time()))
        raise


if __name__ == '__main__':
    main()
