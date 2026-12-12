"""Validate disjoint logical devices and the exact preflight workload."""
import json
from pathlib import Path
import sys

from verify_inputs import BATCHES, MODELS


def validate(path):
    plan = json.loads(path.read_text(encoding='utf-8'))
    pairs = plan['preflight_pairs']
    if plan['hardware'] != 'Ascend 910B2' or len(pairs) != 4:
        raise ValueError('Expected four Ascend 910B2 pairs')
    used = []
    for pair in pairs:
        devices = pair['devices']
        if len(devices) != 2 or any(type(i) is not int for i in devices) or devices[0] >= devices[1]:
            raise ValueError('Expected two ascending logical NPU indices')
        if pair['model'] not in MODELS or not pair['batches']:
            raise ValueError('Unknown model or empty batch list')
        if any(type(b) is not int for b in pair['batches']) or type(pair['reward_start']) is not int:
            raise ValueError('Batch sizes and group offsets must be integers')
        used.extend(devices)
    if sorted(used) != list(range(8)):
        raise ValueError('The allocation must cover logical devices 0 through 7 exactly once')
    for name in MODELS:
        assigned = [pair for pair in pairs if pair['model'] == name]
        if sorted(b for pair in assigned for b in pair['batches']) != list(BATCHES):
            raise ValueError(f'Invalid batch coverage for {name}')
        if sorted(pair['reward_start'] for pair in assigned) != [0, 16]:
            raise ValueError(f'Invalid validation offsets for {name}')
    return plan


if __name__ == '__main__':
    print(json.dumps(validate(Path(sys.argv[1])), indent=2))
