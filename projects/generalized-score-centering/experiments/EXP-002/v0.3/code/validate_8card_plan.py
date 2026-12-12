"""Offline validation for the fixed eight-device allocation."""
import json
from pathlib import Path
import sys


def validate(path):
    plan = json.loads(path.read_text())
    devices = plan['visible_devices']
    if devices != list(range(8)):
        raise ValueError('The plan must enumerate physical devices 0 through 7')
    used = []
    for item in plan['preflight_pairs'].values():
        pair = [int(part) for part in item['visible'].split(',')]
        if len(pair) != 2 or pair[0] == pair[1] or any(x not in devices for x in pair):
            raise ValueError(f'Invalid preflight pair {item}')
        used.extend(pair)
    if sorted(used) != devices:
        raise ValueError('Preflight pairs do not cover each physical device once')
    formal = plan['formal_training']
    required = {'0.6B_sampler', '0.6B_arm_A', '0.6B_arm_B', '1.7B_sampler', '1.7B_arm_A'}
    if required - formal.keys():
        raise ValueError('Missing formal training role')
    role_devices = [int(formal[key]) for key in required]
    if len(set(role_devices)) != len(role_devices) or any(x not in devices for x in role_devices):
        raise ValueError('Formal training roles must use distinct physical devices')
    if sorted(set(role_devices) | {int(x) for x in formal['diagnostics']} | {int(formal['orchestrator'])}) != devices:
        raise ValueError('Formal mapping does not cover all eight devices')
    return plan


if __name__ == '__main__':
    result = validate(Path(sys.argv[1]))
    print(json.dumps(result, indent=2))
