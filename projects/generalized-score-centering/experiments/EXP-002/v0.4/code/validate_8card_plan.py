"""Validate disjoint logical devices and the exact preflight workload."""
import json
from pathlib import Path
import sys

from verify_inputs import BATCHES, MODELS


def validate_pairs(pairs, models):
    used = []
    for pair in pairs:
        devices = pair['devices']
        if len(devices) != 2 or any(type(i) is not int for i in devices) or devices[0] >= devices[1]:
            raise ValueError('Expected two ascending logical NPU indices')
        if pair['model'] not in models or not pair['batches']:
            raise ValueError('Unknown model or empty batch list')
        if any(type(b) is not int for b in pair['batches']) or type(pair['reward_start']) is not int:
            raise ValueError('Batch sizes and group offsets must be integers')
        used.extend(devices)
    if sorted(used) != list(range(4 * len(models))):
        raise ValueError('Each container must use each local logical device exactly once')
    for name in models:
        assigned = [pair for pair in pairs if pair['model'] == name]
        if sorted(b for pair in assigned for b in pair['batches']) != list(BATCHES):
            raise ValueError(f'Invalid batch coverage for {name}')
        if sorted(pair['reward_start'] for pair in assigned) != [0, 16]:
            raise ValueError(f'Invalid validation offsets for {name}')


def validate(path):
    plan = json.loads(path.read_text(encoding='utf-8'))
    if plan['hardware'] != 'Ascend 910B2':
        raise ValueError('Expected Ascend 910B2')
    validate_pairs(plan['preflight_pairs'], MODELS)
    return plan


def validate_2x4(path):
    plan = json.loads(path.read_text(encoding='utf-8'))
    expected = [{'node': index, 'model': name} for index, name in enumerate(MODELS)]
    if plan['hardware'] != 'Ascend 910B2' or plan['nodes'] != expected:
        raise ValueError('Expected one model per node in protocol order')
    for name in MODELS:
        pairs = [dict(pair, model=name) for pair in plan['local_pairs']]
        validate_pairs(pairs, (name,))
    return plan


if __name__ == '__main__':
    print(json.dumps(validate(Path(sys.argv[1])), indent=2))
