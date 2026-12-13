"""Rebuild the paired engineering table from the original job output."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / 'logs/prefix_probe'
JOB = 'j-c1ca9bee4c541f31b9ea3a3b4ab3'


def comparisons(log, model, expected):
    pairs = set()
    previous = None
    for line in log.read_text(encoding='utf8').splitlines():
        if line.startswith('INPUT '):
            _, name, length, checksum = line.split()
            if name != model or len(checksum) != 64:
                raise ValueError('Unexpected input identity')
        if not line.startswith('MEASURE '):
            continue
        item = json.loads(line[8:])
        key = item['arm'], item['length']
        if int(length) != item['length'] or item['tensors'] != 310:
            raise ValueError('Inconsistent sample or parameter set')
        if item['mode'] == 'g02':
            if previous is not None:
                raise ValueError('Unpaired measurement')
            previous = item, checksum
            continue
        base, q = previous
        if (key in pairs or key != (base['arm'],base['length']) or item['mode'] != 'prefix_storage'
                or checksum != q or not item['identical_losses'] or item['rel_l2'] or item['max_abs']
                or item['prefix_count'] != 56*(item['length']-1) or item['elements'] != base['elements']):
            raise ValueError('Missing or inconsistent comparison')
        pairs.add(key)
        previous = None
        yield [model, *key, 4, q, base['elapsed_s'], item['elapsed_s'], base['elapsed_s']/item['elapsed_s'],
               base['peak_bytes'], item['peak_bytes'], item['max_abs'], item['rel_l2'],item['identical_losses']]
    if pairs != expected or previous is not None:
        raise ValueError('Incomplete log')


def main():
    index = json.loads((LOGS/'index.json').read_text())
    index.append(dict(path='worker.log',sha256='a1af2f687bff90ae43c308c653cadd4d23da91d6338819baffa70fe3a7b4115e'))
    for record in index:
        if sha256((LOGS/record['path']).read_bytes()).hexdigest() != record['sha256']:
            raise ValueError('Log digest mismatch')
    job = json.loads((LOGS/JOB/'manifest.json').read_text())
    if job['state'] != 'SUCCEEDED' or job['exit_code'] != 0:
        raise ValueError('Incomplete job')
    required = {('A',n) for n in (8,32,128)}
    items = list(comparisons(LOGS/JOB/'stdout.log','Qwen3-0.6B',required | {('B',8),('B',32)}))
    items.extend(comparisons(LOGS/'worker.log','Qwen3-1.7B',required))
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['model','arm','length','batch','q_sha256','g02_seconds','prefix_seconds','speedup',
                     'g02_peak_bytes','prefix_peak_bytes','gradient_max_abs','gradient_rel_l2','identical_loss'])
    writer.writerows(items)


if __name__ == '__main__':
    main()
