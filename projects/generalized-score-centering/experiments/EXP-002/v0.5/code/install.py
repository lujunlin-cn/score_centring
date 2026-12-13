"""Verify transferred archives before publishing to fresh shared paths."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def sha(file):
    with file.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def install(archive, checksum, dest):
    if sha(archive) != checksum:
        raise ValueError('Transfer error')
    staging = dest.with_suffix(dest.suffix + '.staging')
    staging.mkdir(parents=True)
    with tarfile.open(archive) as source:
        source.extractall(staging, filter='data')
    if dest.exists():
        raise FileExistsError(dest)
    staging.rename(dest)
    print(archive, checksum, dest, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source_sha256')
    parser.add_argument('commit')
    parser.add_argument('--data-sha256')
    args = parser.parse_args()
    target = Path('/root/work/hajimi2026/releases') / f'gsc05-{args.commit[:8]}'
    install(Path('source.tar.gz'), args.source_sha256, target)
    release = json.loads((target / 'v0.5/release.json').read_text())
    if release['commit'] != args.commit or any(sha(target/k) != v for k, v in release['sha256'].items()):
        raise ValueError('Wrong code release')
    if args.data_sha256:
        install(Path('dataset.tar.gz'), args.data_sha256, Path('/root/work/filestorage/datasets/exp002-countdown-v0.5'))
