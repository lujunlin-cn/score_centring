"""Run the real 1.7B probability gate, then swap the two full-Gram timing jobs."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from probe import ROOT


def wait_for(job):
    if not re.fullmatch('j-[a-f0-9]{28}', job):
        raise ValueError('Invalid hx job identifier')
    path = ROOT.parent/'hx-state/701c50e8fafca20a3a26/jobs'/job/'status.json'
    while True:
        entry = json.loads(path.read_bytes())
        if entry['job_id'] != job or not entry['request_id'].startswith('gsc-opt2-'):
            raise ValueError('Expected a matching two-NPU engineering job')
        if entry['state'] == 'SUCCEEDED' and entry['exit_code'] == 0:
            return
        if entry['state'] not in ('STARTING', 'PENDING', 'RUNNING'):
            raise RuntimeError(f'Preceding job failed: {job} {entry["state"]}')
        time.sleep(10)


def execute(script, name, *args):
    if not re.fullmatch('[a-z0-9-]+', name):
        raise ValueError('Use a new lowercase probe name')
    print('BEGIN', time.time(), name, flush=True)
    command = [sys.executable, '-Bu', str(Path(__file__).with_name(script)), name, *args]
    with (ROOT/f'{name}.log').open('xb') as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    print('END', time.time(), name, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--after')
    parser.add_argument('--point', default='step01opt')
    parser.add_argument('--verified-prefix')
    args = parser.parse_args()
    if args.after:
        wait_for(args.after)
    if args.verified_prefix:
        receipt = json.loads((ROOT/args.verified_prefix/'done.json').read_bytes())
        if (receipt['tolerance'] != 2e-6 or not 0 <= receipt['forced']['max_abs'] <= 2e-6
                or len(receipt['parts']) != 4 or not all(0 <= row['max_abs'] <= 2e-6 for row in receipt['parts'])
                or sum(row['tokens'] for row in receipt['parts']) != receipt['forced']['tokens']):
            raise RuntimeError('Invalid original probability gate')
    else:
        execute('parity17.py', args.name+'force')
    execute('gram_timing.py', args.name+'a', args.point, '6', '6')
    execute('gram_timing.py', args.name+'b', args.point, '6', '6', '--reverse')
