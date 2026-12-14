"""Four-NPU, author_smoke-only controls. No formal case can be launched here.

Run with the frozen release installed and the engineering files in this directory.
    python -Bu single_host_bench.py NEW_LOG_ROOT NEW_CKPT_ROOT --stages pre01 pre02 tr01 diag07 diag17
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from probe_paired_step import SEEDS
from single_diagnostics import RELEASE, RELEASE_SHA256
from utilization import sample


HERE = Path(__file__).resolve().parent
REFERENCE = Path('/root/work/filestorage/ckpt/exp002-v06/engineering-paired-step/paired06-tri-01')
STAGES = ('verl01', 'tr01', 'pre01', 'pre02', 'diag07', 'diag17')


def now():
    return datetime.now(timezone.utc).isoformat()


def record(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


def commands(stage, output):
    if stage == 'lookup01':
        for device in range(4):
            yield str(device), str(device), ['probe_single_lookup.py', str(output/str(device)),
                                            str(REFERENCE), '--shard', str(device)]
        return
    if stage == 'verl01':
        for device in range(4):
            yield f'case{device}', str(device), [
                'probe_linked_sampling.py', str(output/f'case{device}'), '--device', str(device),
                '--index', str(device % 3), '--modes', 'verl', 'copy', '--repeats', '2',
                '--purpose', 'training' if device < 3 else 'evaluation']
        return
    for learner, seed in enumerate(SEEDS, 1):
        folder = str(output/str(seed))
        if stage in ('tr01', 'pre01', 'pre02'):
            depth = '1' if stage == 'pre01' else '2'
            groups = '8' if stage == 'tr01' else '3'
            args = ['single_training.py', folder, '--model', '0', '--seed', str(seed),
                    '--code', str(RELEASE/'code'), '--mode', 'verl', '--prefetch', depth,
                    '--groups', groups, '--reference', str(REFERENCE)]
        else:
            model, repeats = ('1.7B', '2') if stage == 'diag17' else ('0.6B', '1')
            args = ['single_diagnostics.py', folder, '--model', model, '--seed', str(seed),
                    '--devices', '0', str(learner), '--repeats', repeats]
        yield str(seed), f'0,{learner}', args


def run(stage, work, checkpoints):
    folder = work/stage
    folder.mkdir(parents=True)
    output = folder
    if stage in ('tr01', 'pre01', 'pre02'):
        output = checkpoints/stage
        output.mkdir(parents=True)
    _, devices = sample()
    if any(card['processes'] for card in devices.values()):
        raise RuntimeError('Expected four free 910B2 devices')
    jobs = list(commands(stage, output))
    record(folder/'plan.json', dict(stage=stage, engineering_only=True, started=now(), jobs=jobs,
                                   release_sha256=RELEASE_SHA256, host=socket.gethostname()))
    workers = {}
    try:
        for key, visible, args in jobs:
            env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=visible, PYTHONPATH=str(RELEASE/'code'),
                       TOKENIZERS_PARALLELISM='false', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4',
                       TRANSFORMERS_OFFLINE='1', HF_HUB_OFFLINE='1')
            env.pop('EXP002_PAIR', None)
            if ',' in visible:
                env['EXP002_PAIR'] = visible
            with (folder/f'{key}.log').open('xb') as log:
                workers[key] = subprocess.Popen([sys.executable, '-Bu', *args], cwd=HERE, env=env,
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        with (folder/'smi.jsonl').open('x') as meter:
            while True:
                codes = {key: worker.poll() for key, worker in workers.items()}
                if any(codes.values()):
                    raise RuntimeError(f'{stage} child exits {codes}')
                raw, devices = sample()
                entry = dict(time=now(), devices=devices, host=socket.gethostname(), raw=raw)
                print(json.dumps(entry), file=meter, flush=True)
                if None not in codes.values():
                    break
                time.sleep(8)
        for key in workers:
            result = json.loads((output/key/'summary.json').read_bytes())
            if result.get('engineering_only') is not True:
                raise ValueError(f'Missing engineering evidence for {key}')
        record(folder/'completed.json', dict(finished=now(), codes=codes))
        print('VERIFIED', stage, now(), flush=True)
    except BaseException as error:
        for worker in workers.values():
            if worker.poll() is None:
                worker.terminate()
        for worker in workers.values():
            worker.wait()
        record(folder/'failure.json', dict(finished=now(), error=repr(error)))
        raise


def stop(number, frame):
    raise SystemExit(128 + number)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('checkpoints', type=Path)
    parser.add_argument('--stages', nargs='+', choices=STAGES + ('lookup01',), default=STAGES)
    args = parser.parse_args()
    if len(set(args.stages)) != len(args.stages):
        parser.error('Use each stage at most once per invocation')
    manifest = (RELEASE/'release.json').read_bytes()
    if hashlib.sha256(manifest).hexdigest() != RELEASE_SHA256:
        raise ValueError('Wrong base release')
    for name, pin in json.loads(manifest)['files'].items():
        if hashlib.sha256((RELEASE/name).read_bytes()).hexdigest() != pin:
            raise ValueError(f'Changed release member {name}')
    signal.signal(signal.SIGTERM, stop)
    for stage in args.stages:
        run(stage, args.work.resolve(), args.checkpoints.resolve())


if __name__ == '__main__':
    main()
