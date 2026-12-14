"""Paired NPU regression gate. Uses only the pinned author_smoke question."""
import hashlib
import json
from pathlib import Path
import time

from build_data import rows
from policy import DATA, incremental, load, probabilities, sample, seed_for, torch
from gradient_gate import inspect
from objective import verify_equivalence, backward_fp32, prefix_reference
import accelerated_learner
from parity import compare
from probe_paired_step import smoke_inputs, MODEL


def gradient_test(learner, prompt, tokens, q, length):
    device = next(learner.parameters()).device
    ids = tokens[:length].to(device)
    raw = q[:length].double()
    behavior = (raw / raw.sum(-1, keepdim=True)).float().to(device)
    prefix = torch.tensor([prompt] * 2, device=device)
    scale = torch.tensor([[1., -1.]] * length, device=device)
    result = {}
    baseline = None
    for arm in ('A', 'B'):
        grads = {}
        terms = accelerated_learner.replay(learner, prefix, ids, behavior, scale, arm)
        backward_fp32(learner, terms, grads)
        del terms
        report = inspect(learner, grads, baseline)
        if report['elements'] != 596049920 or report['tensors'] != 310:
            raise ValueError('Parameter coverage')
        if length < 1024:
            if arm == 'A':
                baseline = {k: g.cpu() for k, g in grads.items()}
            reference = prefix_reference(learner, prefix, ids, behavior, scale, arm, monolithic=False)
            other = {}
            backward_fp32(learner, reference, other)
            del reference
            report['prefix'] = inspect(learner, grads, other)['rel_l2']
            del other
            if max(report['prefix'], report.get('rel_l2', 0)) > 0.015625:
                raise ValueError(f'Short gradient mismatch {length} {arm} {report["prefix"]}')
        del grads
        report.pop('data')
        result[arm] = report
        print('GRAD', length, arm, report, flush=True)
    return result


@torch.no_grad()
def parity(sampler, learner, prompt, width):
    import numpy as np
    left = torch.tensor([prompt]*width, device='npu:0')
    right = left.cpu().to('npu:1')
    generator = torch.Generator(device='npu:0').manual_seed(seed_for(2026121102, 'parity', MODEL, width))
    history = replay = None
    tokens, weights, records = [], [], []
    fingerprint = hashlib.sha256()
    for begin in range(0, 1024, 16):
        ids, qs, ps = [], [], []
        for _ in range(16):
            left, row, history = sample(sampler, left, history, generator)
            ids.append(left)
            qs.append(row)
        indices = torch.stack(ids).cpu()
        for token in indices.to('npu:1').unbind():
            logits, replay = incremental(learner, right, replay)
            ps.append(probabilities(logits))
            right = token
        block = torch.stack(qs).cpu()
        counterpart = torch.stack(ps).cpu().numpy()
        records.extend(compare(block.numpy(), counterpart, indices.squeeze(-1).T.numpy()))
        fingerprint.update(memoryview(block.numpy()).cast('B'))
        if width == 2:
            tokens.append(indices)
            weights.append(block)
        if len(records) in (32, 128, 512, 1024):
            print('PARITY', width, len(records), np.max(records, axis=(0,1)), flush=True)
    report = dict(width=width, q_sha256=fingerprint.hexdigest(), metrics=np.array(records).tolist(),
                  maxima={str(t):np.max(records[:t], axis=(0,1)).tolist() for t in (32,128,512,1024)})
    return report, tokens, weights


def run(folder, slot):
    from runtime11 import publish
    start = time.monotonic()
    row, prompt, _ = smoke_inputs(DATA)
    if torch.npu.device_count() != 2:
        raise RuntimeError('Expected two process-local devices')
    sampler = load(MODEL, 0, learner=False)
    learner = load(MODEL, 1)
    report = dict(objective=verify_equivalence(), smoke=row['semantic_id'], widths=[], gradients={})
    for width in ((1, 4), (2,), (8,))[slot]:
        entry, tokens, weights = parity(sampler, learner, prompt, width)
        publish(folder/f'parity_{width}.json', entry)
        report['widths'].append(width)
        if width == 2:
            ids, behavior = torch.cat(tokens), torch.cat(weights)
            for length in (3, 8, 1024):
                report['gradients'][str(length)] = gradient_test(learner, prompt, ids, behavior, length)
    report['elapsed_s'] = time.monotonic()-start
    publish(folder/f'gate_{slot}.json', report)
