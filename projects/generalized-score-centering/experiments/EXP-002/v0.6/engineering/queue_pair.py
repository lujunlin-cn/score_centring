"""Use the spare pair after its earlier trial exits, while the g02 engineering barrier is active."""
from pathlib import Path
import hashlib
import json
import os
import socket
import sys
import time

BASE = Path('/root/work/hajimi2026')
GATE = Path('/root/work/filestorage/ckpt/exp002-v06/workspaces/exp002-v06-2x4-run001-g02')
SCRIPT = BASE / 'releases/gsc06-kv-pair-01.py'
PIN = '4812ecc9cbb87640db58d00830b9eee835615e10f2341fa6890909c47a034059'


def main():
    node = int('worker' in socket.gethostname())
    previous = BASE / ('gsc06-kv-long-1-2-a' if node else 'gsc06-kv-long-0-4-a')
    arm = 'A' if node else 'B'
    print('WAIT_ENGINEERING', previous, arm, flush=True)
    while True:
        record = json.loads((GATE / f'node_{node}/run_manifest.json').read_text())
        if record['host'] != socket.gethostname() or record['stage'] != 'gradient' or record['status'] != 'RUNNING':
            raise SystemExit('Engineering phase closed')
        if (previous / f'{arm}.json').exists():
            time.sleep(15)
            if not json.loads((previous / f'{arm}.json').read_text())['gradient_sha256']:
                raise ValueError('Incomplete preceding job')
            break
        time.sleep(10)
    if hashlib.sha256(SCRIPT.read_bytes()).hexdigest() != PIN:
        raise ValueError('Modified paired test')
    print('BEGIN_PAIR',node,flush=True)
    os.execv(sys.executable, [sys.executable, '-Bu', str(SCRIPT), '2', 'a'])


if __name__ == '__main__':
    main()
