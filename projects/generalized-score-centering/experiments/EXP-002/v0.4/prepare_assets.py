"""Unpack an uploaded project ZIP on the shared volume and publish after verification."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import time
import zipfile


def members(archive):
    names = set()
    for item in archive.infolist():
        name = item.filename.removesuffix('/')
        if (not name or '\\' in name or set(name.split('/')) & {'', '.', '..'}
                or name in names or item.flag_bits & 1 or stat.S_ISLNK(item.external_attr >> 16)):
            raise ValueError(f'Unsafe, encrypted or repeated entry: {name!r}')
        names.add(name)
        yield item


def unpack(source, output, workers):
    if os.path.lexists(output):
        raise FileExistsError(output)
    start = time.monotonic()
    initial = source.stat()
    stage = output.with_name(f'.{output.name}.extracting')
    stage.mkdir()
    with zipfile.ZipFile(source) as archive:
        entries = list(members(archive))
        files = [item for item in entries if not item.is_dir()]
        size = sum(item.file_size for item in files)
        if not files or size > shutil.disk_usage(stage).free:
            raise ValueError('Empty archive or insufficient free space')
        print('entries', len(entries), 'files', len(files), 'bytes', size, flush=True)
        directories = set()
        for item in entries:
            path = Path(item.filename)
            directories.update(path.parents)
            if item.is_dir():
                directories.add(path)
        directories.discard(Path('.'))

        def extract(item):
            path = stage / item.filename
            # Reading to EOF verifies the central-directory CRC for each file.
            with archive.open(item) as reader, path.open('xb') as writer:
                shutil.copyfileobj(reader, writer, length=1024 * 1024)
            if path.stat().st_size != item.file_size:
                raise ValueError(f'Length mismatch: {item.filename}')
            if item.create_system == 3 and item.external_attr >> 16 & 0o111:
                path.chmod(0o755)
            return item.file_size

        def mkdir(path):
            (stage / path).mkdir()

        with ThreadPoolExecutor(max_workers=workers) as pool:
            by_depth = {}
            for path in directories:
                by_depth.setdefault(len(path.parts), []).append(path)
            for depth in sorted(by_depth):
                list(pool.map(mkdir, by_depth[depth]))
            print('directories', len(directories), flush=True)
            written = 0
            for i in range(0, len(files), 4096):
                written += sum(pool.map(extract, files[i:i+4096]))
                print('verified', min(i + 4096, len(files)), written, round(time.monotonic()-start), flush=True)
    with source.open('rb') as stream:
        checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
    final = source.stat()
    if written != size or (initial.st_ino, initial.st_size, initial.st_mtime_ns) != (
            final.st_ino, final.st_size, final.st_mtime_ns):
        raise ValueError('Archive changed during extraction')
    info = dict(source=str(source), sha256=checksum, archive_bytes=final.st_size, output=str(output),
                entries=len(entries), directories=len(directories), files=len(files), bytes=size,
                verified_crc_and_size=len(files), elapsed_seconds=round(time.monotonic()-start, 2),
                files_by_root=Counter(item.filename.split('/')[0] for item in files))
    if os.path.lexists(output):
        raise FileExistsError(output)
    stage.rename(output)
    return info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=['datasets', 'benchmarks'])
    parser.add_argument('--root', type=Path, default=Path('/root/work/filestorage'))
    parser.add_argument('--workers', type=int, default=32)
    args = parser.parse_args()
    source = args.root / 'hajimi2026' / f'{args.kind}.zip'
    record = source.with_suffix('.inventory.json')
    if os.path.lexists(record):
        raise FileExistsError(record)
    info = unpack(source, args.root / args.kind, args.workers)
    with record.open('x', encoding='utf-8') as stream:
        json.dump(info, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps(info), flush=True)
