"""Continue a preflight only when the exact predecessor has returned success."""
import json
import os
from pathlib import Path
import sys
import time


def wait(job_id):
    status, = Path('../../hx-state').glob(f'*/jobs/{job_id}/status.json')
    while True:
        job = json.loads(status.read_text())
        if job['job_id'] != job_id or Path(job['cwd']).resolve() != Path.cwd():
            raise RuntimeError('Different predecessor job or workspace')
        if job['state'] == 'SUCCEEDED' and job['exit_code'] == 0:
            return
        if job['state'] != 'RUNNING':
            raise RuntimeError(f"Predecessor stopped: {job['state']}")
        proc = Path(f"/proc/{job['pid']}/stat")
        if not proc.is_file() or proc.read_text().rsplit(')', 1)[1].split()[19] != str(job['pid_start']):
            time.sleep(1)
            if json.loads(status.read_text())['state'] == 'RUNNING':
                raise RuntimeError('Predecessor no longer running')
        time.sleep(10)


if __name__ == '__main__':
    print('Waiting for', sys.argv[1], flush=True)
    wait(sys.argv[1])
    print('Starting', sys.argv[2:], flush=True)
    os.execv(sys.executable, [sys.executable, '-Bu', *sys.argv[2:]])
