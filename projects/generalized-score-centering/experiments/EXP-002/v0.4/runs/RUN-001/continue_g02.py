"""Wait on the shared preflight, then execute the reviewed release on each designated host."""
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import uuid


WORK = Path('/root/work/filestorage/ckpt/exp002-v04')
GATE = WORK / 'workspaces/exp002-v04-2x4-run001-g02'
COMMIT = '0e60d216c2cde72390a922584053987f519a4cbb'
RELEASE = Path('/root/work/hajimi2026/releases/gsc04-0e60d21')
MANIFEST_SHA = 'f4c4b0c344cefbeb518f0b640f2d7a24b49e64c1ab8e17ad0555165df6027bca'
RUN = 'run001-g02-formal'


def read(path):
    return json.loads(path.read_bytes())


def main(node):
    if node not in (0, 1):
        raise ValueError('Invalid node')
    manifests = [GATE / f'node_{i}/run_manifest.json' for i in range(2)]
    host = socket.gethostname()
    if read(manifests[node])['host'] != host:
        raise ValueError('Wrong host for this node')
    release = RELEASE / 'release.json'
    if hashlib.sha256(release.read_bytes()).hexdigest() != MANIFEST_SHA or read(release)['commit'] != COMMIT:
        raise ValueError('Mismatched deployment')
    for file, checksum in read(release)['files'].items():
        if hashlib.sha256((RELEASE/file).read_bytes()).hexdigest() != checksum:
            raise ValueError(f'Changed release file {file}')
    folder = WORK / 'supervision' / RUN
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f'node_{node}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        attempt = folder / f'node_{node}_{uuid.uuid4().hex}'
        attempt.mkdir()
        def event(status, **fields):
            item = dict(time=datetime.now(timezone.utc).isoformat(), node=node, pid=os.getpid(), host=host,
                        stage=status, gate=GATE.name, sha=COMMIT, release=MANIFEST_SHA, **fields)
            with (attempt / 'events.jsonl').open('a') as stream:
                print(json.dumps(item), file=stream, flush=True)
            print(json.dumps(item), flush=True)

        try:
            previous = None
            while True:
                states = [read(path) for path in manifests]
                current = [(s['stage'], s['status']) for s in states]
                if current != previous:
                    event('WAITING', observed=current)
                    previous = current
                if any(s['status'] == 'BLOCKED' for s in states):
                    raise RuntimeError([s.get('error') for s in states])
                if (GATE / 'run_manifest.json').exists():
                    summary = read(GATE / 'run_manifest.json')
                    if (summary['status'] != 'GATES_PASSED' or summary['run_id'] != GATE.name
                            or summary['instances'] != [s['instance'] for s in states]):
                        raise RuntimeError('Invalid preflight summary')
                    break
                time.sleep(15)
            command = ['bash', str(RELEASE/'launch_experiment.sh'), '--gates', GATE.name, '--run-id', RUN,
                       '--commit', COMMIT, '--release-sha256', MANIFEST_SHA, '--node', str(node)]
            event('VERIFYING', command=command)
            with (attempt / 'execution.log').open('xb') as output:
                subprocess.run(command, check=True, cwd=RELEASE, stdout=output, stderr=subprocess.STDOUT)
            event('MEASURED')
        except BaseException as error:
            event('STOPPED', reason=repr(error))
            raise


if __name__ == '__main__':
    main(int(sys.argv[1]))
