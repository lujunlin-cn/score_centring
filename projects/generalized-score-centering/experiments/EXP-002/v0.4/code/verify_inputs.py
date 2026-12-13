"""Check immutable inputs, saved prefixes and all gate metrics before backward."""
import json
from pathlib import Path
import sys

import numpy as np

from build_data import MODELS, rows, sha

BATCHES = (1, 2, 4, 8)
LENGTHS = (32, 128, 512, 1024)

PINS = json.loads(Path(__file__).with_name('input_pins.json').read_text())
MANIFESTS = PINS['manifests']
if set(MANIFESTS) != {'data_manifest.json', 'weights.json', *(f'{name}.json' for name in MODELS)}:
    raise ValueError('Incomplete data or model manifests')


def verify_inputs(data):
    for filename, expected in MANIFESTS.items():
        file = data / filename
        if sha(file) != expected:
            raise ValueError(f'Changed input manifest {file}')
        if filename == 'weights.json':
            continue
        meta = json.loads(file.read_text())
        prefix = '' if filename == 'data_manifest.json' else file.stem + '_'
        for split, entry in meta['splits'].items():
            path = data / f'{prefix}{split}.jsonl'
            if sha(path) != entry['sha256']:
                raise ValueError(f'Changed input split {path}')


def verify_matrix(directory, data=Path('data')):
    verify_inputs(data)
    results = json.loads((directory / 'summary.json').read_text())
    required = {(n, b, t) for n in MODELS for b in BATCHES for t in LENGTHS}
    for row in results:
        name, batch, length = row['model'], row['batch'], row['length']
        required.remove((name, batch, length))
        raw = json.loads((directory / f'{name}_{batch}.json').read_text())
        if raw['prompt'] != rows(data / f'{name}_validation.jsonl')[0]:
            raise ValueError('Prompt mismatch')
        if np.shape(raw['ids']) != (1024, batch) or np.shape(raw['metrics']) != (1024, batch, 5):
            raise ValueError('Incomplete rows')
        maximum = np.asarray(raw['metrics'])[:length].max(axis=(0, 1))
        expected = [row[key] for key in ('max_abs', 'max_tv', 'max_kl', 'max_row_error')]
        if expected != [*maximum[:3], max(maximum[3:])] or not np.isfinite(maximum).all():
            raise ValueError('Inconsistent summary')
        if max(row['max_abs'], row['max_row_error']) > 2e-6:
            raise ValueError('Parity gate failed')
    if required:
        raise ValueError('Incomplete parity gate')
    return results


if __name__ == '__main__':
    result = verify_matrix(Path(sys.argv[1]), Path(sys.argv[2]))
    print('VERIFIED', len(result), 'model/batch/length comparisons')
