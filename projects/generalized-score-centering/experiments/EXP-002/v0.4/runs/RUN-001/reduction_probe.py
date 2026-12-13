"""Compare FP32 sums of the three original time contributions on both graphs."""
import json
import os
from pathlib import Path
import sys

root = Path('/root/work/filestorage/ckpt/exp002-v04/workspaces/exp002-v04-2x4-run001-g01')
sys.path.insert(0, str(Path.cwd() / 'code'))
os.chdir(root / 'node_0')

from gradient_gate import sample_case
from objective import prefix_reference, replay
from policy import load, torch, MODELS
from reward_gate import arms


def compare(candidate, reference):
    if set(candidate) != set(reference) or not candidate:
        raise ValueError('Parameter mismatch')
    stats = torch.stack([torch.stack((v.norm(), reference[k].norm(), (v-reference[k]).norm()))
                         for k, v in candidate.items()]).cpu().double().norm(dim=0)
    if not torch.isfinite(stats).all() or min(stats[:2]) <= 0:
        raise ValueError('Invalid norm')
    return dict(norm=stats[0].item(), reference=stats[1].item(), rel_l2=(stats[2]/stats[1]).item())


def probe(name):
    sampler, learner = load(name, 0), load(name, 1)
    prompt, ids, q, checksum = sample_case(sampler, name, 8, 3, None, root/'parity/merged')
    prior = root/f'node_{MODELS.index(name)}'/'gradient/pair_0_1'/f'{name}_A_short.json'
    if checksum != json.loads(prior.read_text())['q_sha256']:
        raise RuntimeError('Behavior replay changed')
    joint = torch.tensor([[1., -1.] * 4] * 3, device='npu:1')
    spread = (q-q[:, :1]).abs().amax(dim=(1,2)).tolist()
    print(name, 'lane spread', spread, 'q_sha256', checksum, flush=True)
    for arm in arms(name):
        sums = [{}, {}]
        for t in range(3):
            factors = torch.zeros_like(joint)
            factors[t] = joint[t]
            for i, method in enumerate([replay, prefix_reference]):
                learner.zero_grad(set_to_none=True)
                kwargs = {'blocks':(2, 1)} if i == 0 else {}
                loss = method(learner, prompt, ids, q, factors, arm, **kwargs)
                loss.backward()
                for key, param in learner.named_parameters():
                    if key in sums[i]:
                        sums[i][key].add_(param.grad)
                    else:
                        sums[i][key] = param.grad.detach().float()
            print(name, arm, 'through', t, compare(*sums), flush=True)
        if arm == 'A':
            baseline = sums[0]
        else:
            print(name, 'AB', compare(sums[0],baseline), flush=True)
        del sums


if __name__ == '__main__':
    for name in MODELS:
        probe(name)
        torch.npu.empty_cache()
