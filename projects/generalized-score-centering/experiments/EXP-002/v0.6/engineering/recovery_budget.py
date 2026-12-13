"""Reproduce the width-2 learner cost scenario for the v0.6 recovery gate.

Run with Python 3.11+ to print CSV, or --check to verify recovery_budget.csv.
Rows are per group and arm, followed by arm and model subtotals. The model
row counts valid tokens and both sampler passes once, across all arms.

The first mixed witness in snapshot A has pre-backward evidence only. Its
index predicts which block select_groups will use if the witness passes.
Learner forward includes the measured loss readback. Backward is the rest
of long_pair.measure() until synchronization. Linear scaling assumes the
same per-position time across prefix lengths, contention and warmup states.
Each arm has a single timed 1024-step baseline. Forecast error is unknown.
The optional two-pass sampling scenario uses the seven non-witness groups'
observed seconds per padded step. It excludes SGD, file I/O, model loading,
checkpoint hashing and restore. Different rows must not be added together.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import tarfile

HERE = Path(__file__).resolve().parent
LOGS = HERE.parent / 'logs'
GROUPS = 'g03_confirmation_a.tar.gz'
TIMING_A = 'g02_acceleration_a.tar.gz'
TIMING_B = 'g02_acceleration_b.tar.gz'
HASHES = {
    GROUPS: 'a3b959fbf391d104467cf16046a6afdaa6c4e09de65acccbe7324dc3998010b5',
    TIMING_A: '9861857bc9d6469bfb7b2abc62cc6d982b4a7ca9aba5d17c948911465fda4713',
    TIMING_B: '3eb2277749f8bf3e0360d7c90c989c989ee6c69490c41fff16e3d7535eb2c7ef',
}
MODELS = ('Qwen3-0.6B', 'Qwen3-1.7B')


def archive(name):
    path = LOGS / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[name]:
        raise ValueError(f'Archive changed: {name}')
    return tarfile.open(path)


def select_block(source, node):
    base = f'exp002-v06-2x4-run001-g03/node_{node}/reward'
    entries = set(source.getnames())
    items, witnesses = [], []
    for i in range(32):
        pair = 'pair_0_1' if i < 16 else 'pair_2_3'
        stem = f'{base}/{pair}/group_{i:02d}'
        before = stem + '_before_backward.json'
        if before in entries:
            witnesses.append(i)
        path = stem + '.json' if stem + '.json' in entries else before
        group = json.load(source.extractfile(path))
        if group['model'] != MODELS[node] or group['index'] != i or group['batch'] != 2:
            raise ValueError('Group identity changed')
        if before in entries and path != before:
            pending = json.load(source.extractfile(before))
            if any(group[k] != v for k, v in pending.items() if k != 'gradients'):
                raise ValueError('Duplicate records disagree')
        outcomes = group['outcomes']
        correct = sum(item['reward'] for item in outcomes)
        if len(outcomes) != 8 or group['advantages'] != [2*item['reward']-correct/4 for item in outcomes]:
            raise ValueError('Unexpected rewards or advantages')
        lengths = []
        for item in outcomes:
            tokens = item['tokens']
            length = tokens.index(151645) + 1 if 151645 in tokens else 1024
            if length != len(tokens) or not 1 <= length <= 1024:
                raise ValueError('Invalid EOS or truncation')
            lengths.append(length)
        extents = [max(lengths[j:j+2]) for j in range(0, 8, 2)]
        mixed = 0 < correct < 8
        items.append(dict(group=i, correct=correct, mixed=int(mixed), valid_tokens=sum(lengths),
                          extents=extents, sampler_steps=sum(16*math.ceil(n/16) for n in extents),
                          positions=sum(extents) if mixed else 0, source=path,
                          elapsed=group.get('elapsed_s')))
    expected = [next(i for i in range(start, start+16) if items[i]['mixed']) for start in (0, 16)]
    if witnesses != expected:
        raise ValueError('First mixed-group markers disagree with rewards')
    first = witnesses[0] // 8 * 8
    return items[first:first+8]


def calibration(source, node, arm):
    path = f'experiments/gsc06-kv-pair-{node}-2-a/A_prefix.json' if arm == 'A' else 'prefix/B_prefix.json'
    raw = json.load(source.extractfile(path))
    if (raw['arm'], raw['width'], raw['length'], raw['mode']) != (arm, 2, 1024, 'prefix'):
        raise ValueError('Calibration scope mismatch')
    if not 0 < raw['forward_s'] < raw['elapsed_s'] < math.inf:
        raise ValueError('Invalid timing')
    origin = TIMING_A if arm == 'A' else TIMING_B
    return raw['forward_s'], raw['elapsed_s']-raw['forward_s'], origin + '/' + path


def budget(node, block, timings):
    def total(key):
        return sum(item[key] for item in block)

    aggregate = {key: total(key) for key in ('correct', 'mixed', 'valid_tokens', 'positions', 'sampler_steps')}
    aggregate.update(group=f"{block[0]['group']}-{block[-1]['group']}", source='see group rows')
    estimates = []
    for arm, (forward, backward, origin) in timings.items():
        for item in [*block, aggregate]:
            phases = item['positions'] / 1024
            hours = (forward + backward)*phases/3600
            estimates.append(dict(model=MODELS[node], width=2, arm=arm,
                                  scope='arm' if item is aggregate else 'group', group=item['group'],
                                  correct=item['correct'], mixed_groups=item['mixed'], valid_tokens=item['valid_tokens'],
                                  microbatch_extents=' '.join(map(str, item.get('extents', []))),
                                  learner_positions=item['positions'], sampler_steps_per_pass=item['sampler_steps'],
                                  base_forward_s=forward, base_backward_s=backward,
                                  learner_forward_h=forward*phases/3600, learner_backward_h=backward*phases/3600,
                                  learner_total_h=hours, sampler_two_pass_h='', learner_plus_sampler_h='',
                                  quoted_learner_h='', rounding_difference_s='',
                                  group_source=GROUPS + '/' + item['source'], timing_source=origin))
    subtotals = [row for row in estimates if row['scope'] == 'arm']
    model = dict(subtotals[0], scope='model', arm='+'.join(timings), base_forward_s='',
                 base_backward_s='', timing_source='see arm rows')
    for key in ('learner_positions', 'learner_forward_h', 'learner_backward_h', 'learner_total_h'):
        model[key] = sum(row[key] for row in subtotals)
    observed = [item for item in block if item['elapsed'] is not None and '_before_backward' not in item['source']]
    if len(observed) != 7:
        raise ValueError('Unexpected calibration sample for snapshot A')
    sampler_rate = sum(item['elapsed'] for item in observed) / sum(item['sampler_steps'] for item in observed)
    model['sampler_two_pass_h'] = 2 * total('sampler_steps') * sampler_rate / 3600
    model['learner_plus_sampler_h'] = model['learner_total_h'] + model['sampler_two_pass_h']
    model['quoted_learner_h'] = (5.07, 2.325)[node]
    model['rounding_difference_s'] = (model['learner_total_h']-model['quoted_learner_h'])*3600
    return [*estimates, model]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    results = []
    with archive(GROUPS) as source, archive(TIMING_A) as a, archive(TIMING_B) as b:
        for node in range(2):
            block = select_block(source, node)
            timings = {'A': calibration(a, node, 'A')}
            if node == 0:
                timings['B'] = calibration(b, node, 'B')
            results.extend(budget(node, block, timings))
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=results[0], lineterminator='\n')
    writer.writeheader()
    for row in results:
        writer.writerow({k: round(v, 9) if isinstance(v, float) else v for k, v in row.items()})
    if args.check:
        if stream.getvalue() != (HERE/'recovery_budget.csv').read_text(encoding='utf8'):
            raise ValueError('Archived estimates differ from recomputation')
        print('Verified', len(results), 'rows')
    else:
        sys.stdout.write(stream.getvalue())


if __name__ == '__main__':
    main()
