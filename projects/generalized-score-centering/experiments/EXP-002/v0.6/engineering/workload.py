"""Transparent workload scenarios, using only historical D cell lengths and paired probe timings."""
import csv
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import sys
import tarfile

FOLDER = Path(__file__).resolve().parent
SCREEN = FOLDER.parents[1] / 'v0.5/logs/screen.tar.gz'
PIN = '6b6ffcbdcb0cc1618a0bce00bff1f8a71ce4e461f72cf11149af7dbffd11c33f'


def counts(groups, width):
    generated = mixed = 0
    for group in groups:
        lengths = [len(item['tokens']) for item in group['outcomes']]
        if len(lengths) != 8 or group['cell'] != 'D':
            raise ValueError('Invalid screening group')
        extents = [max(lengths[i:i+width]) for i in range(0, 8, width)]
        generated += sum(16 * ceil(n/16) for n in extents)
        if len(set(group['rewards'])) > 1:
            mixed += sum(extents)
    return generated, mixed


def main():
    if sha256(SCREEN.read_bytes()).hexdigest() != PIN:
        raise ValueError('Historical data changed')
    with (FOLDER/'paired_times.csv').open(encoding='utf8') as handle:
        timings = {row['model']: row for row in csv.DictReader(handle) if row['length'] == '128'}
    with (FOLDER/'long_results.csv').open(encoding='utf8') as handle:
        long = {(r['model'],int(r['width']),r['arm']):float(r['seconds']) for r in csv.DictReader(handle)}
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['model','width','sampler_steps_per_group','mixed_steps_per_group',
                     'learner_steps_3seeds','g02_128_linear_days','prefix_128_linear_days','prefix_1024_linear_days'])
    with tarfile.open(SCREEN) as archive:
        for node, model in enumerate(('Qwen3-0.6B', 'Qwen3-1.7B')):
            groups = [json.load(archive.extractfile(f'screen/node_{node}/D/group_{i:02d}.json')) for i in range(32)]
            if any(g['model'] != model for g in groups):
                raise ValueError('Historical model mismatch')
            for width in (1, 2, 4):
                generated, mixed = counts(groups, width)
                learner_steps = mixed * (512*3//32) * (2-node)
                times = [learner_steps*float(timings[model][column]) / (128*86400)
                         for column in ('g02_seconds','prefix_seconds')]
                arms = ('A','B') if node == 0 else ('A',)
                full = None
                if all((model,width,arm) in long for arm in arms):
                    cost = sum(long[model,width,arm] for arm in arms) / len(arms)
                    full = learner_steps * cost / (1024*86400)
                writer.writerow([model,width,generated/32,mixed/32,learner_steps,*times,full])


if __name__ == '__main__':
    main()
