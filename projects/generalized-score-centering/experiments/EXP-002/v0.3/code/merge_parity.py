"""Merge independent pair-local parity runs without recomputing or altering rows."""
import argparse
import json
from pathlib import Path
import shutil

from build_data import record


def merge(inputs, output):
    output.mkdir()
    summaries = []
    environments = []
    workers = []
    for source in inputs:
        summary = json.loads((source / 'summary.json').read_text())
        summaries.extend(summary)
        environments.append(json.loads((source / 'environment.json').read_text()))
        workers.append(json.loads((source / 'worker.json').read_text()))
        for item in summary:
            source_file = source / f"{item['model']}_{item['batch']}.json"
            target = output / source_file.name
            if target.exists():
                raise ValueError(f'duplicate parity file {target}')
            shutil.copy2(source_file, target)
    expected = {(name, batch, length) for name in ('Qwen3-0.6B-Base', 'Qwen3-1.7B-Base')
                for batch in (1, 2, 4, 8) for length in (32, 128, 512, 1024)}
    observed = {(row['model'], row['batch'], row['length']) for row in summaries}
    if observed != expected or len(summaries) != len(expected):
        raise ValueError(f'incomplete parity matrix: {len(observed)}/{len(expected)}')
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
