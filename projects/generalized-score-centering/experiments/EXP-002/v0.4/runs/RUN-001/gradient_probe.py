"""Reproduce the failed joint reduction and compare its individual VJPs."""
import json
import os
from pathlib import Path
import sys

root = Path('/root/work/filestorage/ckpt/exp002-v04/workspaces/exp002-v04-2x4-run001-g01')
sys.path.insert(0, str(Path.cwd() / 'code'))
os.chdir(root / 'node_0')

from gradient_gate import inspect, sample_case, snapshot
from objective import prefix_reference, replay
from policy import load, torch, MODELS


def probe(name):
    sampler, learner = load(name, 0), load(name, 1)
    folder = root / 'parity/merged'
    prompt, ids, q, checksum = sample_case(sampler, name, 8, 3, None, folder)
    node = root / f'node_{MODELS.index(name)}'
    prior = json.loads((node / 'gradient/pair_0_1' / f'{name}_A_short.json').read_text())
    if checksum != prior['q_sha256']:
        raise RuntimeError('Behavior replay changed')
    print(name, ids.squeeze(-1).tolist(), checksum, flush=True)
    joint = torch.tensor([[1., -1.] * 4] * 3, device='npu:1')
    tests = {'joint': joint}
    for step in range(3):
        factors = torch.zeros_like(joint)
        factors[step] = joint[step]
        tests[f'position_{step}'] = factors
    for lane in (0, 4, 7):
        factors = torch.zeros_like(joint)
        factors[:, lane] = joint[:, lane]
        tests[f'lane_{lane}'] = factors
    for label, factors in tests.items():
        def gradient(method, reference=None):
            learner.zero_grad(set_to_none=True)
            if method == 'prefix':
                value = prefix_reference(learner, prompt, ids, q, factors, 'A')
            else:
                method_blocks = (2, 1) if method == 'checkpoint' else ()
                value = replay(learner, prompt, ids, q, factors, 'A', blocks=method_blocks)
            value.backward()
            result = inspect(learner, reference)
            return dict(loss=value.item(), norm=result['norm'], rel_l2=result.get('rel_l2'))
        candidate = gradient('checkpoint')
        cached = snapshot(learner)
        result = dict(model=name, test=label, cached=candidate, plain=gradient('plain', cached),
                      prefix=gradient('prefix', cached))
        del cached
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    for name in MODELS:
        probe(name)
        torch.npu.empty_cache()
