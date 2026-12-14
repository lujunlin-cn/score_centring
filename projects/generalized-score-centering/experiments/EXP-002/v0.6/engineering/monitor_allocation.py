"""Collect time-aligned resource samples for the EXP-002 two-node optimization window."""
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import socket
import time
from utilization import sample, ROOT


def main():
    zone = timezone(timedelta(hours=8))
    deadline = datetime(2026, 12, 15, 14, tzinfo=zone)
    node = int('worker' in socket.gethostname())
    path = ROOT / 'workspaces/exp002-v06-2x4-run001-recovery-01' / f'node_{node}'
    if json.loads((path / 'run_manifest.json').read_bytes())['host'] != socket.gethostname():
        raise RuntimeError('Wrong node identity')
    output = ROOT / 'engineering-utilization-dec14'
    output.mkdir(exist_ok=True)
    with (output / f'node_{node}.jsonl').open('x') as stream:
        while datetime.now(zone) < deadline and not (output / 'stop').exists():
            now = datetime.now(zone)
            entry = dict(time=now.isoformat(), host=socket.gethostname(), visible=os.getenv('ASCEND_VISIBLE_DEVICES'))
            try:
                raw, devices = sample()
                state = json.loads((path / 'run_manifest.json').read_bytes())
                entry.update(recovery=state['status'], devices=devices, raw=raw)
            except Exception as exc:
                entry.update(error=repr(exc))
            print(json.dumps(entry), file=stream, flush=True)
            time.sleep(min(30, max(0, (deadline - datetime.now(zone)).total_seconds())))


if __name__ == '__main__':
    main()
