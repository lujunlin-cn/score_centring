"""Merge independent pair-local parity runs without recomputing or altering rows."""
import argparse
import json
from pathlib import Path
import shutil

from build_data import record
from parity import check_coverage
from verify_inputs import BATCHES, MODELS


def merge(inputs, output):
    summaries = []
    environments = []
    workers = []
    files = {}
    for source in inputs:
        summary = json.loads((source / 'summary.json').read_text())
        summaries.extend(summary)
        environments.append(json.loads((source / 'environment.json').read_text()))
        workers.append(json.loads((source / 'worker.json').read_text()))
        for name, batch in {(item['model'], item['batch']) for item in summary}:
            filename = f'{name}_{batch}.json'
            if filename in files:
                raise ValueError(f'Duplicate trajectory across processes: {filename}')
            files[filename] = source / filename
    check_coverage(summaries, MODELS, BATCHES)
    output.mkdir()
    for filename, source_file in files.items():
        shutil.copy2(source_file, output / filename)
    record(output / 'summary.json', sorted(summaries,
          key=lambda row: (row['model'], row['batch'], row['length'])))
    record(output / 'environment.json', environments)
    record(output / 'worker.json', workers)
    print(f'MERGED {len(summaries)} parity rows into {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('inputs', type=Path, nargs='+')
    args = parser.parse_args()
    merge(args.inputs, args.output)
