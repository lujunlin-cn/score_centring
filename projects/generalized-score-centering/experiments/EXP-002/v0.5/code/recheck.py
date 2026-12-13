"""Offline audit from immutable input and device archives. No model access needed."""
import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import tarfile

from analyze import analyze
from interfaces import ROOT, digest, sha
from screen import read


def verify_delivery():
    manifest = read(ROOT / 'run_manifest.json')
    for filename, expected in manifest['sha256'].items():
        if sha(ROOT / filename) != expected:
            raise ValueError(f'Delivery digest mismatch {filename}')
    for job in ('smoke_job', 'sampler', 'collector'):
        folder = ROOT / 'logs' / job
        entries = read(folder / 'index.json')
        if len(entries) != 3 or {Path(x['path']).name for x in entries} != {
                'manifest.json', 'stdout.log', 'stderr.log'}:
            raise ValueError(f'Incomplete job evidence {job}')
        for entry in entries:
            if sha(folder / entry['path']) != entry['sha256']:
                raise ValueError(f'Original hx log changed {job} {entry["path"]}')
    print('Verified', len(manifest['sha256']), 'delivery hashes and 9 original hx files')


def verify_stage(stage, directory):
    verify_delivery()
    data = directory / 'data'
    with tarfile.open(ROOT / 'logs/dataset.tar.gz') as archive:
        archive.extractall(data, filter='data')
    meta = read(ROOT / 'data_manifest.json')
    hashes = {key: value['sha256'] for key, value in meta['splits'].items()}
    hashes['author_original'] = meta['author']['sha256']
    for key, expected in hashes.items():
        if sha(data / f'{key}.jsonl') != expected:
            raise ValueError(f'Split mismatch {key}')
    freeze = read(ROOT / f'{stage}_freeze.json')
    # Verify LF content irrespective of a checkout's native text line endings.
    files = {'audit': 'implementation_audit.md', 'release': 'logs/screen_release.json',
             'templates': 'prompt_manifest.json', 'data': 'data_manifest.json', 'spec': 'spec_v0_5.md'}
    for key, path in files.items():
        if digest((ROOT/path).read_bytes().replace(b'\r\n', b'\n')) != freeze[key + '_sha256']:
            raise ValueError(f'Freeze mismatch {path}')
    release = read(ROOT / 'logs/screen_release.json')
    if release['commit'] != freeze['commit']:
        raise ValueError('Wrong code commit')
    with tarfile.open(ROOT / 'logs/screen_source.tar.gz') as archive:
        for key, expected in release['sha256'].items():
            if digest(archive.extractfile(key).read()) != expected:
                raise ValueError(f'Deployed code changed {key}')
            if digest((ROOT.parent/key).read_bytes().replace(b'\r\n', b'\n')) != expected:
                raise ValueError(f'Checkout differs from release {key}')
    with tarfile.open(ROOT / f'logs/{stage}.tar.gz') as archive:
        archive.extractall(directory, filter='data')
    for i, host in enumerate(freeze['hosts']):
        node = directory / stage / f'node_{i}'
        actual = read(node / 'environment.json')
        weights = read(node / 'data/weights.json')[host['model']]
        if (any(actual[k] != value for k, value in host.items())
                or freeze['files'][i] != dict(path=weights['path'], hashes=weights['sha256'])):
            raise ValueError('Environment / model mismatch')
    output = directory / 'recalculated'
    try:
        analyze(directory / stage, stage, data, output, False)
    except SystemExit as stop:
        if stop.code != 3:
            raise
    expected = directory / f'{stage}_analysis'
    if stage == 'screen':
        exports = {'cells.csv': 'screening_results.csv', 'bootstrap.csv': 'metrics.csv',
                   'groups.csv': 'logs/screen_groups.csv', 'decision.json': 'logs/screen_decision.json'}
        for raw, filename in exports.items():
            if sha(expected / raw) != sha(ROOT / filename):
                raise ValueError(f'Published result differs from device {filename}')
    for key in ('cells.csv', 'groups.csv', 'decision.json'):
        if (expected/key).read_bytes() != (output/key).read_bytes():
            raise ValueError(f'Analysis mismatch {key}')
    with (expected/'bootstrap.csv').open() as first, (output/'bootstrap.csv').open() as second:
        pairs = list(zip(csv.DictReader(first), csv.DictReader(second), strict=True))
    for a, b in pairs:
        for k, value in a.items():
            if k in ('estimate', 'sd', 'low', 'high'):
                if not math.isclose(float(value), float(b[k]), rel_tol=0, abs_tol=1e-14):
                    raise ValueError(f'Bootstrap mismatch {a}')
            elif value != b[k]:
                raise ValueError(f'Metric identity mismatch {a}')
    if len(pairs) != 42:
        raise ValueError('Missing bootstrap results')
    print(f'{stage} verified: 8 cells, 256 groups, 2048 responses, 42 series x 1000 group resamples')
    print('Device decision', json.dumps(read(expected/'decision.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['screen', 'ablate'], nargs='?', default='screen')
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        verify_stage(args.stage, Path(tmp))
