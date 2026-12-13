"""Export LF Git blobs and immutable data with per-file hashes for the two hosts."""
import argparse
import io
import json
from pathlib import Path
import subprocess
import tarfile

from interfaces import ROOT, digest, encode, sha


def pack(target, content):
    with tarfile.open(target, 'x:gz') as archive:
        for name, data in content.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


def export(output, dataset):
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=ROOT.parent)
    commit = git('rev-parse', 'HEAD').decode().strip()
    files = git('ls-tree', '-r', '--name-only', commit, '--', 'v0.5/code', 'v0.4/code',
                'v0.5/launch.sh', 'v0.5/spec_v0_5.md', 'v0.5/protocol_freeze.md',
                'v0.5/data_manifest.json', 'v0.5/prompt_manifest.json').decode().splitlines()
    if 'v0.5/code/screen.py' not in files:
        raise ValueError('Missing committed entry point')
    payload = {f: git('show', f'{commit}:./{f}') for f in files}
    release = dict(commit=commit, sha256={k: digest(v) for k, v in payload.items()})
    payload['v0.5/release.json'] = encode(release) + b'\n'
    output.mkdir(parents=True)
    (output / 'release.json').write_bytes(payload['v0.5/release.json'])
    pack(output / 'source.tar.gz', payload)
    if dataset:
        manifest = json.loads(payload['v0.5/data_manifest.json'])
        hashes = {f'{k}.jsonl': v['sha256'] for k, v in manifest['splits'].items()}
        hashes['author_original.jsonl'] = manifest['author']['sha256']
        content = {k: (dataset / k).read_bytes() for k in hashes}
        if hashes != {k: digest(v) for k, v in content.items()}:
            raise ValueError('Changed split')
        pack(output / 'dataset.tar.gz', content)
    print(commit, {f.name: sha(f) for f in output.iterdir()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('--dataset', type=Path)
    args = parser.parse_args()
    export(args.out, args.dataset)
