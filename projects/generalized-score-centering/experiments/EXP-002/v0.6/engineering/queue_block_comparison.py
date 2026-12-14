"""Queue independent paired comparisons after atomic archival of each reference."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import socket
import subprocess
import sys
import time

BASE = Path('/root/work/hajimi2026')
ROOT = Path('/root/work/filestorage/ckpt/exp002-v06/workspaces')
NODE = int('worker' in socket.gethostname())
HERE = Path(__file__).resolve().parent


def compare(device, arm, block, label, scalar):
    stem = f'{NODE}-{arm.lower()}'
    source = ROOT / f'engineering-14-reference-{stem}'
    output = ROOT / f'engineering-14-{label}-{stem}'
    log = BASE / f'gsc14-{label}-{stem}.log'
    if output.exists():
        raise FileExistsError(output)
    with log.open('x') as stream:
        deadline = time.monotonic() + 1800
        while not (source / 'reference.json').is_file():
            reference_log = (BASE / f'gsc14-reference-{stem}.log').read_text(errors='replace')
            if time.monotonic() >= deadline or 'Traceback (most recent call last)' in reference_log:
                raise RuntimeError(f'No valid reference for {stem}')
            time.sleep(5)
        command = [sys.executable, '-Bu', str(HERE / 'probe_block_grad.py'), str(source), str(output),
                   '--device', str(device), '--arm', arm, '--block', str(block), '--sgd', '--checkpoint']
        if NODE:
            command.extend(['--preset', 'down8_mean'])
        if scalar:
            command.append('--scalar')
        print('COMMAND', json.dumps(command), file=stream, flush=True)
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
        print('PAIRED', stem, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--label', required=True)
    parser.add_argument('--scalar', action='store_true')
    parser.add_argument('--block', type=int, default=32)
    parser.add_argument('--arm', choices=('A', 'B', 'both'), default='both')
    args = parser.parse_args()
    if not args.label.replace('-', '').isalnum():
        parser.error('Invalid label')
    pairs = [(3, 'A')] if NODE else [(2, 'A'), (3, 'B')]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(compare, i, a, args.block, args.label, args.scalar)
                   for i, a in pairs if args.arm in ('both', a)]
        for future in futures:
            future.result()
