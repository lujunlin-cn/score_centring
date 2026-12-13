"""Watch both nodes, validate gate barriers, export the first terminal evidence once."""
import hashlib
import json
from pathlib import Path
import tarfile
import time
from datetime import datetime, timezone

WORK = Path('/root/work/filestorage/ckpt/exp002-v06')
DEPLOY = Path('/root/work/hajimi2026/releases/gsc06-e4bcb3f3')
ROOT = WORK / 'workspaces/exp002-v06-2x4-run001-g02'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def snapshot(i):
    node = ROOT / f'node_{i}'
    state = read(node / 'run_manifest.json')
    logs = {}
    for p in sorted((node/'logs').glob(state['stage']+'*.log')):
        records = [s for s in p.read_text(errors='replace').splitlines() if s.startswith(
            ('REPLAY', 'SHORT', 'LONG', 'OOM', 'FORWARD', 'Qwen3', 'RuntimeError', 'Traceback', 'ValueError'))]
        if records:
            logs[p.name] = records[-1][:260]
    return dict(node=i, status=state['status'], stage=state['stage'], passed=state['passed'],
                model=state['model'], width=state.get('verified_microbatch'),
                reward_groups=len(list(node.glob('reward/pair_*/group_??.json'))), logs=logs,
                error=state.get('error'))


def keep(info):
    if info.issym() or info.name.endswith(('.pt', '.pt.pending')):
        return None
    return info


def main():
    previous = None
    while True:
        state = [snapshot(i) for i in range(2)]
        if previous != state:
            print(datetime.now(timezone.utc).isoformat(), json.dumps(state), flush=True)
            previous = state
        if all(n['status'] in ('NODE_PASSED', 'BLOCKED') for n in state):
            if any(n['status'] == 'BLOCKED' for n in state) or (ROOT/'run_manifest.json').exists():
                break
        time.sleep(15)
    folder = Path('/root/work/hajimi2026')
    archive = folder / 'gsc06-g02.tar.gz'
    with tarfile.open(archive, 'x:gz') as t:
        t.add(ROOT, arcname='g02', filter=keep)
        t.add(folder/'gsc06-g02-worker.log', arcname='g02/worker.log')
    print('ARCHIVED',archive,archive.stat().st_size,sha(archive),flush=True)
    if any(n['status'] == 'BLOCKED' for n in state):
        return 3
    assert read(ROOT/'run_manifest.json')['status']=='GATES_PASSED'
    for i in range(2):
        for key, checksum in read(ROOT/f'node_{i}/run_manifest.json')['code'].items():
            if sha(DEPLOY/key) != checksum:
                raise ValueError(f'Changed gate release {key}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
