"""Start the reviewed entry only after the shared four-stage result exists on both hosts."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import time

WORK = Path('/root/work/filestorage/ckpt/exp002-v06')
GATE = WORK / 'workspaces/exp002-v06-2x4-run001-g02'
DEPLOY = Path('/root/work/hajimi2026/releases/gsc06-formal-2210709')
RUN = WORK / 'runs/RUN-001'
COMMIT = '2210709731f5e972f9049e5a02b01adff6ad6a9f'
PIN = '1c472d6d0d24e5015c210f5e9525b81f9a1cbbd272a20af34e047cb9e8f2de3e'
GATE_HOSTS = ('dl-498b8f9679563a3282887d38768de58a-r0-55b3e32dba7f-0',
              'dl-498b8f9679563a3282887d38768de58a-worker-55b3e32dba7f-0')


def log(*message):
    print(datetime.now(timezone.utc).isoformat(), *message, flush=True)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(node):
    return ['bash', str(DEPLOY/'launch_experiment.sh'), '--gates', GATE.name, '--run-id', RUN.name,
            '--commit', COMMIT, '--release-sha256', PIN, '--node', str(node)]


def verify_release():
    release = DEPLOY / 'release.json'
    if sha(release) != PIN:
        raise ValueError('Formal manifest SHA changed')
    info = read(release)
    if info['commit'] != COMMIT or len(info['files']) != 34:
        raise ValueError('Unexpected formal release')
    for name, expected in info['files'].items():
        if sha(DEPLOY/name) != expected:
            raise ValueError(f'Formal path changed {name}')


def ready():
    states = [read(GATE/f'node_{i}/run_manifest.json') for i in (0, 1)]
    for i, state in enumerate(states):
        if state['host'] != GATE_HOSTS[i] or state['run_id'] != GATE.name:
            raise ValueError('Wrong host or gate identity')
        if state['status'] == 'BLOCKED':
            raise RuntimeError(f"Gate failed on node {i} at {state['stage']}")
    result = GATE / 'run_manifest.json'
    if not result.exists() or any(x['status'] != 'NODE_PASSED' for x in states):
        return False
    summary = read(result)
    if (summary['status'] != 'GATES_PASSED' or summary['run_id'] != GATE.name or
            summary['passed'] != ['parity','gradient','reward','recovery'] or
            any(x['identity'] != summary['identity'] for x in states)):
        raise ValueError('Gate provenance mismatch')
    return True


def main(node):
    if socket.gethostname() != GATE_HOSTS[node]:
        raise RuntimeError('Wrong container')
    verify_release()
    log('WAIT', GATE, command(node))
    while not ready():
        time.sleep(20)
    verify_release()
    log('RECHECK_GATES_AND_FREEZE', command(node))
    # run_experiment verifies all gate evidence again and publishes execution_freeze.json before sampling.
    failures = RUN/'attempts'
    if any(failures.glob('*/failure.json')):
        raise RuntimeError('Prior failed attempt requires explicit recovery')
    with subprocess.Popen(command(node), cwd=DEPLOY) as child:
        while child.poll() is None:
            if node == 1 and not (RUN / 'node_0_verified.json').exists() and any(failures.glob('*/failure.json')):
                log('STOP_WAITING', 'Primary training attempt failed')
                child.terminate()
                return 3
            time.sleep(10)
        log('EXIT', child.returncode)
        return child.returncode


if __name__ == '__main__':
    if sys.argv[1:] not in (['0'], ['1']):
        raise ValueError('Specify node 0 or 1')
    raise SystemExit(main(int(sys.argv[1])))
