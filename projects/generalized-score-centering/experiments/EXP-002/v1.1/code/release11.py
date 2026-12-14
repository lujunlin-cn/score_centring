"""Build a deterministic single-host source release from the local Git checkout.

    python -B code/release11.py HEAD release.tar.gz
    python -B code/release11.py HEAD ready.tar.gz --freeze execution_freeze.json

The manifest hash is identical with or without the separate execution freeze.
"""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile


EXPERIMENT = Path(__file__).resolve().parents[2]
PROTOCOL = 'EXP-002/v1.1'
ROOT_FILES = ('launch_training.sh', 'protocol_freeze.md', 'spec_v1_1.md', 'validation_plan.json',
              'budget.py', 'split_summary.json', 'input_check.json', 'training_job.md')
MODULE_DIRS = ('v0.6/code', 'v0.6/engineering', 'v1.1/code')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def git(*args, data=None):
    return subprocess.check_output(['git', *args], cwd=EXPERIMENT, input=data)


def module(name):
    return name.endswith('.py') and not name.startswith('test_')


def sources(commit):
    names = {name: f'v1.1/{name}' for name in ROOT_FILES}
    names['six_card_amendment.md'] = 'v1.1/six_card_amendment.md'
    for pin in ('input_pins.json', 'model_pins.json'):
        names['code/' + pin] = 'v0.6/code/' + pin
    tree = git('ls-tree', '-r', '-z', '--name-only', commit, '--', *MODULE_DIRS)
    for source in tree.decode().split('\0'):
        path = PurePosixPath(source)
        if str(path.parent) not in MODULE_DIRS or not module(path.name):
            continue
        target = 'code/' + path.name
        if target in names:
            raise ValueError(f'Conflicting release inputs: {names[target]} and {source}')
        names[target] = source
    for path in (EXPERIMENT / 'v1.1/code').glob('*.py'):
        if module(path.name) and names.get('code/' + path.name) != 'v1.1/code/' + path.name:
            raise ValueError(f'Uncommitted v1.1 module: {path.name}')
    return dict(sorted(names.items()))


def read_sources(commit):
    names = sources(commit)
    # Catch staged deletions, additions and partial staging even if working bytes match.
    staged = git('diff', '--cached', '--relative', '--name-only', '-z', commit, '--', *MODULE_DIRS,
                 *(f'v1.1/{name}' for name in ROOT_FILES)).decode()
    for name in staged.split('\0'):
        path = PurePosixPath(name)
        if name in names.values() or (str(path.parent) in MODULE_DIRS and module(path.name)):
            raise ValueError(f'Staged release change: {name}')
    prefix = git('rev-parse', '--show-prefix').decode().strip()
    request = ''.join(f'{commit}:{prefix}{source}\n' for source in names.values())
    stream = io.BytesIO(git('cat-file', '--batch', data=request.encode()))
    contents = {}
    for target, source in names.items():
        header = stream.readline().split()
        if len(header) != 3 or header[1] != b'blob':
            raise ValueError(f'Missing Git source: {source}')
        size = int(header[2])
        raw = stream.read(size)
        if len(raw) != size or stream.read(1) != b'\n':
            raise ValueError(f'Incomplete Git source: {source}')
        local = EXPERIMENT / source
        normalized = raw.replace(b'\r\n', b'\n')
        if local.is_symlink() or local.read_bytes().replace(b'\r\n', b'\n') != normalized:
            raise ValueError(f'Changed release source: {source}')
        contents[target] = normalized
    return contents


def build(commit, files, freeze=None):
    hashes = {name: digest(raw) for name, raw in files.items()}
    frozen = files['protocol_freeze.md'].decode()
    for name in ROOT_FILES:
        if name not in ('launch_training.sh', 'protocol_freeze.md') and hashes[name] not in frozen:
            raise ValueError(f'Protocol pin mismatch: {name}')
    manifest = dict(protocol=PROTOCOL, commit=commit, files=hashes)
    release = (json.dumps(manifest, sort_keys=True, indent=2) + '\n').encode()
    members = dict(files)
    members['release.json'] = release
    if freeze is not None:
        config = json.loads(freeze)
        if (not isinstance(config, dict) or config.get('protocol') != PROTOCOL
                or config.get('commit') != commit or config.get('release_sha256') != digest(release)):
            raise ValueError('Freeze must match protocol, commit and release_sha256')
        members['execution_freeze.json'] = freeze
    # The archive fits in memory. Complete validation before creating any output.
    output = io.BytesIO()
    with gzip.GzipFile(filename='', mode='wb', mtime=0, fileobj=output) as compressed:
        with tarfile.open(fileobj=compressed, mode='w', format=tarfile.USTAR_FORMAT) as archive:
            for name, raw in sorted(members.items()):
                entry = tarfile.TarInfo(name)
                entry.size = len(raw)
                entry.mode = 0o755 if name == 'launch_training.sh' else 0o644
                archive.addfile(entry, io.BytesIO(raw))
    data = output.getvalue()
    receipt = dict(protocol=PROTOCOL, commit=commit, files=len(hashes), release_sha256=digest(release),
                   archive_sha256=digest(data), freeze_sha256=digest(freeze) if freeze is not None else None)
    return data, receipt


def package(revision, output, freeze=None):
    commit = git('rev-parse', '--verify', '--end-of-options', revision + '^{commit}').decode().strip()
    files = read_sources(commit)
    data, receipt = build(commit, files, freeze.read_bytes() if freeze else None)
    with output.open('xb') as stream:
        stream.write(data)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('revision', nargs='?', default='HEAD')
    parser.add_argument('output', type=Path)
    parser.add_argument('--freeze', type=Path, help='separately bound execution freeze')
    print(json.dumps(package(**vars(parser.parse_args())), sort_keys=True))
