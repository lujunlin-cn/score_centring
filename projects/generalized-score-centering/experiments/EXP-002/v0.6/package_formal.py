"""Package the reviewed formal git objects with a separate, hashed source manifest."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[4]


def git(*args):
    return subprocess.check_output(['git', *args], cwd=REPO)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def package(revision, output):
    commit = git('rev-parse', '--verify', revision + '^{commit}').decode().strip()
    tree = commit + ':' + ROOT.relative_to(REPO).as_posix()
    names = ['spec_v0_6.md', 'protocol_freeze.md', 'device_plan_2x4.json',
             'launch_2x4_preflight.sh', 'launch_experiment.sh']
    paths = git('ls-tree', '-r', '--name-only', tree, 'code').decode().splitlines()
    names.extend(p for p in paths if p.endswith(('.py', '.json')))
    files = {name: git('cat-file', 'blob', tree + '/' + name) for name in sorted(names)}
    if b'verify_completed_g03' in files['code/run_experiment.py']:
        for module in ('kv_replay', 'graph_sampling', 'parallel_sampling','verified_g03','test_verified_g03'):
            files[f'code/{module}.py'] = git('cat-file','blob',tree+f'/engineering/{module}.py')
        if b'continue_recovery' in files['code/run_experiment.py']:
            for module in ('continue_recovery', 'inspect_recovery', 'overlap_recovery', 'test_continue_recovery'):
                files[f'code/{module}.py'] = git('cat-file', 'blob', tree+f'/engineering/{module}.py')
        files = dict(sorted(files.items()))
    hashes = {name: digest(raw) for name, raw in files.items()}
    release = json.dumps(dict(commit=commit, files=hashes), indent=2).encode() + b'\n'
    files['release.json'] = release
    if 'code/continue_recovery.py' in files:
        # Input archive is independently pinned by inspect_recovery and kept outside the source manifest.
        files['g03_confirmation_b.tar.gz'] = git('cat-file', 'blob', tree+'/logs/g03_confirmation_b.tar.gz')
    with tarfile.open(output, 'x:gz') as tar:
        for name, raw in files.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(raw)
            entry.mode = 0o755 if name.endswith('.sh') else 0o644
            tar.addfile(entry, io.BytesIO(raw))
    print(json.dumps(dict(commit=commit, files=len(hashes), release_sha256=digest(release),
                          archive_sha256=digest(output.read_bytes()))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('revision')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    package(args.revision, args.output)
