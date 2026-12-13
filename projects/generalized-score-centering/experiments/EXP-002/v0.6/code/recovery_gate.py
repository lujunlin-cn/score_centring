"""One isolated validation update per arm, followed by checkpoint and sampler replay."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil

import torch

from build_data import record, rows, sha
from reward_gate import accumulate_group, arms, generate
from verify_inputs import MODELS, verify_inputs


def tensor_digest(parameters):
    digest = hashlib.sha256()
    for name, value in parameters.items():
        digest.update(name.encode())
        raw = value.detach().cpu().contiguous().view(torch.uint8).numpy()
        digest.update(memoryview(raw).cast('B'))
    return digest.hexdigest()


class TrialLearner:
    def __init__(self, model):
        self.model = model
        self.master = {key: torch.nn.Parameter(p.detach().to(device='cpu', dtype=torch.float32, copy=True))
                       for key, p in model.named_parameters()}
        self.optimizer = torch.optim.SGD(self.master.values(), lr=0.01, momentum=0, weight_decay=0, foreach=False)

    @torch.no_grad()
    def project(self):
        for name, p in self.model.named_parameters():
            p.copy_(self.master[name])

    @torch.no_grad()
    def step(self, gradients, token_counts, *, require_signal=True):
        if len(token_counts) != 8 or any(type(n) is not int or n <= 0 for n in token_counts):
            raise ValueError('Expected eight complete token counts')
        if self.master.keys() != gradients.keys():
            raise ValueError('Incomplete parameter set')
        total = sum(token_counts)
        for name, master in self.master.items():
            master.grad = gradients[name].to(device='cpu', dtype=torch.float32, copy=True).div_(total)
        norm = torch.nn.utils.clip_grad_norm_(list(self.master.values()), 1.0, error_if_nonfinite=True).item()
        if require_signal and norm <= 0:
            raise ValueError('No update signal')
        before = {name: master.detach().clone() for name, master in self.master.items()}
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        squared_delta = 0.
        changed = 0
        for name, p in self.model.named_parameters():
            value = self.master[name]
            original = before.pop(name)
            squared_delta += (value - original).norm().item() ** 2
            changed += (original.to(p.dtype) != value.to(p.dtype)).sum().item()
        if not math.isfinite(squared_delta) or (require_signal and squared_delta <= 0):
            raise RuntimeError('Invalid FP32 update')
        self.project()
        return dict(valid_tokens=total, norm=norm, delta_l2=math.sqrt(squared_delta), bf16_changes=changed)

    def save(self, path, metadata):
        pending = path.with_suffix('.pt.pending')
        if path.exists():
            raise FileExistsError(path)
        if shutil.disk_usage(path.parent).free < sum(p.numel()*4 for p in self.master.values()) + 2**26:
            raise RuntimeError('Insufficient space for FP32 recovery state')
        state = dict(master={k: p.detach() for k, p in self.master.items()},
                     optimizer=self.optimizer.state_dict(), metadata=metadata)
        with pending.open('xb') as handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        checksum = sha(pending)
        pending.rename(path)
        return checksum

    @torch.no_grad()
    def restore(self, path, checksum, metadata):
        if sha(path) != checksum:
            raise ValueError('Checkpoint digest mismatch')
        state = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
        if state['metadata'] != metadata or list(state['master']) != list(self.master):
            raise ValueError('Checkpoint identity mismatch')
        for key, p in self.master.items():
            value = state['master'][key]
            if value.dtype != torch.float32 or p.shape != value.shape:
                raise ValueError(f'Checkpoint shape or dtype mismatch {key}')
        self.optimizer.load_state_dict(state['optimizer'])
        for key, p in self.master.items():
            p.copy_(state['master'][key])
        self.project()


def select_groups(name, folders):
    groups = {}
    for folder in folders:
        for path in folder.glob('group_[0-9][0-9].json'):
            item = json.loads(path.read_text())
            index = item['index']
            if index in groups or item['model'] != name:
                raise ValueError('Inconsistent validation results')
            groups[index] = item
    if sorted(groups) != list(range(32)):
        raise ValueError('Missing validation group')
    first = next(i for i in range(32) if groups[i]['gradients'])
    start = first // 8 * 8
    return [groups[i] for i in range(start, start + 8)]


def run(name, output, folders):
    from policy import DATA, load
    from transformers import AutoTokenizer
    verify_inputs(DATA)
    output.mkdir()
    groups = select_groups(name, folders)
    info = json.loads((DATA / 'weights.json').read_text())[name]
    tokenizer = AutoTokenizer.from_pretrained(info['path'], local_files_only=True)
    valid = set(tokenizer.get_vocab().values())
    questions = rows(DATA / 'validation.jsonl')
    sampler = load(name, 0)
    learners = {arm: TrialLearner(load(name, 1)) for arm in arms(name)}
    gradients = {arm: {} for arm in learners}
    counts = []

    def replay_group(item):
        row = questions[item['index']]
        outcomes, parts, seeds, _ = generate(sampler, tokenizer, valid, item['prompt'], row, item['batch'])
        if seeds != item['seeds'] or outcomes != item['outcomes']:
            raise RuntimeError(f"Replay mismatch, group {item['index']}")
        return parts

    for item in groups:
        parts = replay_group(item)
        rewards = [r['reward'] for r in item['outcomes']]
        counts.append(sum(len(r['tokens']) for r in item['outcomes']))
        if len(set(rewards)) > 1:
            for arm, learner in learners.items():
                accumulate_group(learner.model, item['prompt'], parts, rewards, arm, gradients[arm])
        del parts
    report = dict(model=name, groups=[g['index'] for g in groups], token_counts=counts, arms={})
    for arm, learner in learners.items():
        step = learner.step(gradients.pop(arm), counts)
        master_hash = tensor_digest(learner.master)
        model_hash = tensor_digest(dict(learner.model.named_parameters()))
        path = output / f'{arm}.pt'
        metadata = dict(model=name, arm=arm, update=1, schedule=report['groups'],
                        seeds=[g['seeds'] for g in groups], initial_files=info['sha256'])
        checksum = learner.save(path, metadata)
        restored = TrialLearner(load(name, 1))
        restored.restore(path, checksum, metadata)
        if (tensor_digest(restored.master) != master_hash
                or tensor_digest(dict(restored.model.named_parameters())) != model_hash
                or restored.optimizer.state_dict() != learner.optimizer.state_dict()):
            raise RuntimeError(f'Restored learner differs for arm {arm}')
        del restored
        report['arms'][arm] = dict(step=step, sha256=checksum, master=master_hash, model=model_hash)
    for item in groups:
        replay_group(item)
    report.update(replayed_after_restore=8, peak_bytes=[torch.npu.max_memory_allocated(i) for i in (0, 1)])
    record(output / 'summary.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=MODELS)
    parser.add_argument('output', type=Path)
    parser.add_argument('folders', type=Path, nargs=2)
    args = parser.parse_args()
    run(args.model, args.output, args.folders)
