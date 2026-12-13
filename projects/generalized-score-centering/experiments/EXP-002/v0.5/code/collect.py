"""Supervise an already submitted screen and preserve the stage even on a stop."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import tarfile
import time


def main(stage):
    if stage not in ('screen', 'ablate'):
        raise ValueError(stage)
    root = Path('/root/work/filestorage/ckpt/exp002-v05/RUN-001')
    code = Path('/root/work/hajimi2026/releases/gsc05-0fa7793f/v0.5')
    freeze = json.loads((code / f'{stage}_freeze.json').read_text())
    source, results = root / stage, root / f'{stage}_analysis'
    target = Path(f'{stage}.tar.gz')
    if target.exists() or results.exists():
        raise FileExistsError('Existing stage result')
    previous = None
    while True:
        done = [n for n in (0, 1) if (source / f'node_{n}/done.json').exists()]
        counts = {str(f.relative_to(source)): len(list(f.glob('group_*.json')))
                  for f in sorted(source.glob('node_*/*')) if f.is_dir() and f.name != 'data'}
        if counts != previous:
            print(datetime.now(timezone.utc).isoformat(), counts, flush=True)
            previous = counts
        failures = list(source.glob('failed_*.json'))
        if failures:
            print([f.read_text() for f in failures], flush=True)
            return 1
        if len(done) == 2:
            break
        time.sleep(5)
    result = subprocess.run(freeze['verification'].split(), check=False)
    with tarfile.open(target, 'x:gz') as tar:
        tar.add(source, arcname=stage)
        if results.exists():
            tar.add(results, arcname=results.name)
    with target.open('rb') as handle:
        print('archive', hashlib.file_digest(handle, 'sha256').hexdigest(), flush=True)
    return result.returncode


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
