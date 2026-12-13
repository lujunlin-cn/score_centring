"""Reproduce the eight-token discrepancy on the pinned engineering prompt only."""
import json
import os
from pathlib import Path
import sys

os.environ['ASCEND_RT_VISIBLE_DEVICES'] = '0,1'
os.environ['EXP002_PAIR'] = '0,1'
os.environ['OMP_NUM_THREADS'] = '4'
base = Path('/root/work/hajimi2026/releases/gsc06-d5402e3f/code')
sys.path.insert(0, str(base))
root = Path('/root/work/filestorage/ckpt/exp002-v06/workspaces/exp002-v06-2x4-run001-g01')
os.chdir(root / 'node_0')
from gradient_gate import inspect, sample_case
import objective
from policy import load, torch, MODELS
from verify_inputs import verify_matrix


def measure(learner, terms, count, reference=None):
    original = objective.time_intervals
    if count == 8:
        objective.time_intervals = lambda length: [(i, i+1) for i in range(length)]
    try:
        grads = {}
        objective.backward_fp32(learner, terms, grads)
        metrics = inspect(learner, grads, reference)
        snapshot = {name: g.cpu() for name, g in grads.items()} if reference is None else None
        return metrics, snapshot
    finally:
        objective.time_intervals = original


def main():
    name = MODELS[0]
    folder = root / 'parity/merged'
    matrix = verify_matrix(folder)
    sampler, learner = load(name, 0), load(name, 1)
    prompt, ids, q, checksum = sample_case(sampler, name, 8, 8, matrix, folder)
    failure = json.loads(Path('gradient/pair_0_1/Qwen3-0.6B_A_short_8.json').read_text())
    assert failure['tokens'] == ids.squeeze(-1).tolist() and checksum == failure['q_sha256']
    print('IDENTITY', checksum, ids.squeeze(-1).tolist(), flush=True)
    factors = torch.tensor([[1., -1.] * 4] * len(ids), device='npu:1')
    for arm, count in [('A', 4), ('A', 8), ('B', 8)]:
        def cached(blocks):
            return objective.replay(learner, prompt, ids, q, factors, arm, blocks=blocks)
        stats, values = measure(learner, cached((2, 1)), count)
        prefix = objective.prefix_reference(learner, prompt, ids, q, factors, arm)
        ref, _ = measure(learner, prefix, count, values)
        del prefix
        plain, _ = measure(learner, cached(()), count, values)
        print(json.dumps(dict(arm=arm, intervals=count, cached=stats['norm'], prefix=ref['rel_l2'],
                              no_checkpoint=plain['rel_l2'], tensors=stats['tensors'])), flush=True)
        del values


if __name__ == '__main__':
    main()
