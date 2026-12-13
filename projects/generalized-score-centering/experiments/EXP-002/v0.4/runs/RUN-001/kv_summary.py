"""Reconstruct the nine matched measurements from the two NPU probe formats."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def measurements():
    lines = next(ROOT.glob('memory-probe/*/stdout.log')).read_text().splitlines()
    for first, second in zip(lines[::2], lines[1::2], strict=True):
        left, right = first.split(), second.split()
        if left[:2] != right[:2] or left[3] != 'forward' or right[2] != 'backward':
            raise ValueError('Mismatched forward/backward records')
        yield dict(model='Qwen3-0.6B', arm='A', length=int(left[1]), flat=left[0]=='flat',
                   q_sha256=left[2], loss=float(left[4]), peak=int(right[5]), seconds=float(right[6]),
                   relative=None if right[4]=='None' else float(right[4]), includes_inspection=True)
    for log in (next(ROOT.glob('flat-probe/*/stdout.log')), ROOT/'flat-probe/worker.log'):
        for line in log.read_text(encoding='utf-8').splitlines():
            if line.startswith('{"model"'):
                yield dict(json.loads(line), includes_inspection=False)


def compare():
    pairs = {}
    for item in measurements():
        key = item['model'], item['arm'], item['length']
        pair = pairs.setdefault(key, {})
        if item['flat'] in pair:
            raise ValueError('Duplicate measurement')
        pair[item['flat']] = item
    expected = {(model, arm, t) for model, arm in [('Qwen3-0.6B', 'A'), ('Qwen3-0.6B', 'B'),
                                                 ('Qwen3-1.7B', 'A')] for t in (8, 35, 128)}
    if set(pairs) != expected:
        raise ValueError('Incomplete probe matrix')
    for (model, arm, length), pair in sorted(pairs.items()):
        old, new = pair[False], pair[True]
        if old['q_sha256'] != new['q_sha256'] or old['loss'] != new['loss'] or new['relative'] != 0:
            raise ValueError('Numerical mismatch')
        yield dict(model=model, arm=arm, batch=8, length=length, q_sha256=old['q_sha256'],
                   loss=old['loss'], relative_l2=new['relative'], includes_inspection=old['includes_inspection'],
                   original_bytes=old['peak'], flat_bytes=new['peak'], memory_saved=1-new['peak']/old['peak'],
                   original_s=old['seconds'], flat_s=new['seconds'], speedup=old['seconds']/new['seconds'])


if __name__ == '__main__':
    records = list(compare())
    with (ROOT/'kv_comparison.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
