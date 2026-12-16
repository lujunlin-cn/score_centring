"""Collect only this engineering task's logs, source snapshots and measurement receipts."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import tarfile

ROOT = Path('/root/work/hajimi2026/gsc-opt2-20261215')
JOBS = ROOT.parent/'hx-state/701c50e8fafca20a3a26/jobs'
CKPT = Path('/root/work/filestorage/ckpt/exp003/engineering-opt2-20261215')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def collect(name):
    out = ROOT/f'{name}.tar.gz'
    entries = {}

    def add(key, member):
        if not member.is_file() or member.is_symlink():
            raise ValueError(f'Invalid evidence source: {member}')
        if key in entries:
            raise ValueError(f'Duplicate entry: {key}')
        entries[key] = member

    for status in sorted(JOBS.glob('j-*/status.json')):
        row = json.loads(status.read_bytes())
        job = status.parent.name
        if job == 'j-e03fad1e70916206223b7a27ec46':
            key = 'inspect'
        elif row.get('request_id','').startswith('gsc-opt2-'):
            key = row['request_id'][9:]
        else:
            continue
        if row['state'] not in ('SUCCEEDED', 'FAILED', 'CANCELLED'):
            raise RuntimeError(f'Wait for the engineering job before archiving: {key}')
        if Path(row['script_path']).parent == status.parent:
            script = Path(row['script_path'])
            if sha(script) != row['script_sha256']:
                raise RuntimeError(f'Changed job source: {key}')
            add(f'jobs/{key}/source.py', script)
        for part in ('stdout.log', 'stderr.log', 'status.json'):
            if key == 'host01' and part == 'stdout.log':
                # The framework inspection also printed third-party source code.
                continue
            add(f'jobs/{key}/{part}', status.parent/part)
    for f in sorted(ROOT.rglob('*')):
        if not f.is_file() or f.is_symlink():
            continue
        key = f.relative_to(ROOT).as_posix()
        if 'profile' in f.parts:
            if f.parent.name == 'ASCEND_PROFILER_OUTPUT' and f.name in (
                    'op_statistic.csv', 'step_trace_time.csv', 'api_statistic.csv'):
                add(key, f)
            continue
        if f.suffix in ('.log','.json','.py','.csv') and not f.name.startswith('gsc-bundle-'):
            add(key,f)
    for f in sorted(CKPT.rglob('*.json')):
        add('ckpt/'+f.relative_to(CKPT).as_posix(),f)
    add('reference/release.json', ROOT.parent/'releases/gsc11-six-6486504be6/release.json')
    if out.exists():
        raise FileExistsError(out)
    with out.open('xb') as raw:
        with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as gz:
            with tarfile.open(fileobj=gz,mode='w') as tar:
                for key,f in entries.items():
                    tar.add(f,arcname=key,recursive=False)
    proof = dict(archive=out.name, sha256=sha(out), entries=len(entries), bytes=out.stat().st_size,
                 free_bytes=shutil.disk_usage(CKPT).free)
    print('EVIDENCE',json.dumps(proof),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    arg = parser.parse_args()
    if not re.fullmatch('evidence_[0-9]{2}',arg.name):
        parser.error('Choose a new evidence number')
    collect(arg.name)
