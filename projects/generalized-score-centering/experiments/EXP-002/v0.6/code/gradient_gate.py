"""Check all trained tensors, independent prefix replay, and long graph memory."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

from build_data import record, rows
from policy import DATA, MODELS, load, sample, seed_for, torch
from objective import backward_fp32, prefix_reference, replay, verify_equivalence
from verify_inputs import verify_matrix


@torch.no_grad()
def sample_case(model, name, batch, length, matrix, folder):
    prompt = rows(DATA / f'{name}_smoke.jsonl')[0]
    prefix = torch.tensor([prompt] * batch, device='npu:0')
    rng = torch.Generator(device='npu:0').manual_seed(seed_for(2026121102, 'parity', name, batch))
    expected = json.loads((folder / f'{name}_{batch}.json').read_text())
    inputs, past = prefix, None
    draws, weights = [], []
    for _ in range(length):
        inputs, q, past = sample(model, inputs, past, rng)
        draws.append(inputs)
        weights.append(q)
    q = torch.stack(weights).cpu()
    tokens = torch.stack(draws).cpu()
    if tokens.squeeze(-1).tolist() != expected['ids'][:length] or prompt != expected['prompt']:
        raise RuntimeError('Replayed tokens changed')
    checksum = hashlib.sha256(memoryview(q.numpy()).cast('B')).hexdigest()
    if length in (3, 8) and checksum != expected['short_q'][str(length)]:
        raise RuntimeError('Short probability replay mismatch')
    if length == 1024:
        row, = [r for r in matrix if (r['model'], r['batch'], r['length']) == (name, batch, length)]
        if row['q_sha256'] != checksum:
            raise RuntimeError('Replayed q SHA-256 changed')
    return prefix.cpu().to('npu:1'), tokens.to('npu:1'), q.to('npu:1'), checksum


@torch.no_grad()
def inspect(model, gradients, reference=None):
    stats = []
    names = []
    count = 0
    for name, param in model.named_parameters():
        if not param.requires_grad or name not in gradients or gradients[name].shape != param.shape:
            raise RuntimeError(f'Incomplete gradient {name}')
        names.append(name)
        count += param.numel()
        actual = gradients[name]
        measurements = [actual.norm()]
        if reference is not None:
            expected = reference[name].to(actual.device).float()
            difference = actual - expected
            measurements.extend([expected.norm(), difference.norm(), difference.abs().max()])
        stats.append(torch.stack(measurements))
    values = torch.stack(stats).cpu().double()
    norm = values[:, 0].norm().item()
    if not torch.isfinite(values).all() or norm <= 0 or count != sum(p.numel() for p in model.parameters()):
        raise RuntimeError('Nonfinite, empty or incomplete model gradient')
    result = dict(tensors=len(names), elements=count, norm=norm, data=dict(zip(names, values.tolist(), strict=True)),
                  columns=['l2'], zero_gradients=int((values[:, 0] == 0).sum()))
    if reference is not None:
        result.update(columns=['l2', 'reference_l2', 'delta_l2', 'max_abs'],
                      rel_l2=(values[:, 2].norm() / values[:, 1].norm()).item())
    return result


def short_test(name, sampler, learner, matrix, folder, output, length):
    prompt, ids, q, checksum = sample_case(sampler, name, 8, length, matrix, folder)
    factors = torch.tensor([[1., -1.] * 4] * len(ids), device='npu:1')
    arms = ['A', 'B'] if name == MODELS[0] else ['A']
    reports = {}
    for arm in arms:
        key = f'{name}_{arm}'
        learner.zero_grad(set_to_none=True)
        terms = replay(learner, prompt, ids, q, factors, arm, blocks=(2, 1))
        grads = {}
        backward_fp32(learner, terms, grads)
        candidate = inspect(learner, grads, baseline if arm == 'B' else None)
        cached = {k: g.cpu() for k, g in grads.items()}
        del grads
        if arm == 'A':
            baseline = cached
        reports[arm] = dict(cached=candidate, q_sha256=checksum, loss=torch.stack(terms).sum().item(),
                            tokens=ids.squeeze(-1).tolist(), length=length)
        del terms
        for label in ('prefix', 'whole_prefix'):
            learner.zero_grad(set_to_none=True)
            reference = prefix_reference(learner, prompt, ids, q, factors, arm, monolithic=label == 'whole_prefix')
            grads = {}
            backward_fp32(learner, reference, grads)
            reports[arm][label] = inspect(learner, grads, cached)
            del grads, reference
        print('SHORT', length, key, candidate['tensors'], candidate['elements'], 'norm', candidate['norm'],
              'AB', candidate.get('rel_l2'), 'prefix', reports[arm]['prefix']['rel_l2'],
              'whole_prefix', reports[arm]['whole_prefix']['rel_l2'], flush=True)
        suffix = 'short' if length == 3 else f'short_{length}'
        record(output / f'{key}_{suffix}.json', reports[arm])
        # Two unit roundoffs at BF16 1.0 spacing for the system-level gradient comparison.
        # Packed prefixes change matmul shapes and are recorded as a separate numerical diagnostic.
        if max(candidate.get('rel_l2', 0), reports[arm]['prefix']['rel_l2']) > 2 * torch.finfo(torch.bfloat16).eps:
            raise RuntimeError('Full-parameter gradient disagreement')
    learner.zero_grad(set_to_none=True)
    return {arm: {key: value.get('rel_l2') for key, value in report.items() if isinstance(value, dict)}
            for arm, report in reports.items()}


def long_test(name, sampler, learner, batch, matrix, folder, output):
    torch.npu.reset_peak_memory_stats(0)
    torch.npu.reset_peak_memory_stats(1)
    started = time.monotonic()
    prompt, ids, q, checksum = sample_case(sampler, name, batch, 1024, matrix, folder)
    factors = torch.tensor([[1., -1.] * 4] * len(ids), device='npu:1')[:, :batch]
    print('REPLAY', name, batch, checksum, time.monotonic() - started, flush=True)
    results = {}
    for arm in ('A', 'B') if name == MODELS[0] else ('A',):
        learner.zero_grad(set_to_none=True)
        terms = replay(learner, prompt, ids, q, factors, arm)
        print('FORWARD', name, batch, arm, torch.stack(terms).sum().item(), torch.npu.max_memory_allocated(1), flush=True)
        grads = {}
        backward_fp32(learner, terms, grads)
        stats = inspect(learner, grads)
        del terms, grads
        record(output / f'{name}_{batch}_{arm}_long.json', stats)
        results[arm] = dict(norm=stats['norm'], tensors=stats['tensors'], elements=stats['elements'],
                            q_sha256=checksum, sampler_peak_bytes=torch.npu.max_memory_allocated(0),
                            learner_peak_bytes=torch.npu.max_memory_allocated(1), elapsed_s=time.monotonic()-started)
        print('LONG', name, batch, arm, results[arm], flush=True)
    return results


def run(folder, output, selected_models):
    matrix = verify_matrix(folder)
    output.mkdir()
    result = dict(scalar_grad_error=verify_equivalence(), models={})
    print('SCALAR', result['scalar_grad_error'], flush=True)
    for name in selected_models:
        sampler, learner = load(name, 0), load(name, 1)
        short = short_test(name, sampler, learner, matrix, folder, output, 3)
        multi = short_test(name, sampler, learner, matrix, folder, output, 8)
        info = dict(short=short, short_8=multi, oom=[])
        for batch in (8, 4, 2, 1):
            try:
                info['long'] = long_test(name, sampler, learner, batch, matrix, folder, output)
                info['batch'] = batch
                break
            except RuntimeError as exc:
                if 'out of memory' not in str(exc).lower() or batch == 1:
                    raise
                info['oom'].append(dict(batch=batch, error=str(exc), peak=torch.npu.max_memory_allocated(1)))
                print('OOM', name, info['oom'][-1], flush=True)
            learner.zero_grad(set_to_none=True)
            gc.collect()
            torch.npu.empty_cache()
        result['models'][name] = info
        del sampler, learner
        gc.collect()
        torch.npu.empty_cache()
    record(output / 'summary.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('parity', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', action='append', choices=MODELS)
    args = parser.parse_args()
    run(args.parity, args.output, tuple(args.model or MODELS))
