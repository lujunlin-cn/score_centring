"""Run the two independent post-update checks on the idle engineering pair."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

BASE = Path('/root/work/hajimi2026')
WORK = Path('/root/work/filestorage/ckpt/exp002-v06/workspaces')


def run(release, node, label):
    prior = WORK/f'engineering-14-learn-{node}-01'
    deadline = time.monotonic()+2400
    while not (prior/'summary.json').exists():
        if time.monotonic() >= deadline or (prior/'failure.json').exists():
            raise RuntimeError('Missing successful eight-group engineering recovery')
        time.sleep(10)
    state = json.loads((prior/'summary.json').read_bytes())
    if state['max_q_error'] or state['replayed'] != 8 or not state['inputs']['engineering_only']:
        raise RuntimeError('Incomplete paired engineering evidence')
    manifest = json.loads((release/'manifest.json').read_bytes())
    for name, digest in manifest.items():
        if hashlib.sha256((release/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Changed deployment module {name}')
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
    processes = []
    for card, script, task, options in [(2, 'probe_checkpoint_sampling', 'eval', []),
                                        (3, 'probe_adapted_diagnostics', 'ht', ['--checkpoint'])]:
        output = BASE / f'gsc14-{task}-{node}-{label}'
        if output.exists():
            raise FileExistsError(output)
        args = [sys.executable, '-Bu', str(release/(script+'.py')), str(output), '--device', str(card), *options]
        with output.with_suffix('.log').open('x') as log:
            job = subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT)
        processes.append(job)
        print('ENGINEERING', datetime.now(timezone.utc).isoformat(), task, card, job.pid, args, flush=True)
    codes = [job.wait() for job in processes]
    print('EXIT', codes, flush=True)
    return int(any(codes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('release', type=Path)
    parser.add_argument('--node', type=int, choices=(0, 1), required=True)
    parser.add_argument('--label', default='01')
    args = parser.parse_args()
    if (args.node != int('worker' in socket.gethostname()) or not args.label.isalnum()
            or args.release.resolve().parent != BASE/'releases'):
        parser.error('Wrong host, label or deployment')
    sys.exit(run(args.release.resolve(), args.node, args.label))
