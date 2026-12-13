"""Capture paired npu-smi device, memory, process and stage observations on one host."""
from datetime import datetime, timedelta, timezone
import argparse
import json
from pathlib import Path
import re
import socket
import statistics
import subprocess
import time

ROOT = Path('/root/work/filestorage/ckpt/exp002-v06')
GATE = ROOT / 'workspaces/exp002-v06-2x4-run001-g02'


def sample():
    raw = subprocess.check_output(['npu-smi', 'info'], text=True, timeout=15)
    cards = {}
    for line in raw.splitlines():
        columns = [field.strip() for field in line.split('|')]
        if len(columns) < 5:
            continue
        if '910B2' in columns[1]:
            index = int(columns[1].split()[0])
            cards[index] = dict(power_w=float(columns[3].split()[0]), processes=[])
        elif re.search(r'[0-9A-F]{4}:[0-9A-F]{2}:', columns[2], re.I):
            core = columns[3].split()[0]
            cards[index].update(ai_core_percent=int(core) if core.isdigit() else None,
                                hbm_mb=int(columns[3].split('/')[-2].split()[-1]))
        elif re.fullmatch(r'\d+(?:\s+\d+)?', columns[1]) and columns[2].isdigit():
            cards[int(columns[1].split()[0])]['processes'].append(int(columns[2]))
    if len(cards) != 4 or any('ai_core_percent' not in card for card in cards.values()):
        raise ValueError('Unexpected npu-smi output')
    return raw, cards


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('label')
    parser.add_argument('--count', type=int, default=16)
    args = parser.parse_args()
    node = int('worker' in socket.gethostname())
    manifest = GATE / f'node_{node}/run_manifest.json'
    target = ROOT / f'engineering-utilization-{args.label}'
    target.mkdir(exist_ok=True)
    path = target / f'node_{node}.jsonl'
    history = []
    with path.open('x') as stream:
        for tick in range(args.count):
            if tick:
                time.sleep(2)
            state = json.loads(manifest.read_text())
            if socket.gethostname() != state['host']:
                raise ValueError('Unexpected node')
            raw, devices = sample()
            history.append(devices)
            ts = datetime.now(timezone(timedelta(hours=8))).isoformat()
            record = dict(time=ts, stage=state['stage'], passed=state['passed'], host=state['host'],
                          devices=devices, raw=raw)
            print(json.dumps(record), file=stream, flush=True)
    print(path, ts)
    for index in devices:
        values = [reading[index]['ai_core_percent'] for reading in history]
        measured = [value for value in values if value is not None]
        print(index, devices[index]['processes'], devices[index]['hbm_mb'], len(measured),
              statistics.mean(measured) if measured else None, max(measured, default=None))


if __name__ == '__main__':
    main()
