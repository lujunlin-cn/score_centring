"""Full-parameter score diagnostics on the replayed, shape-matched policy."""
import math
import random
from statistics import mean
import uuid

import numpy as np
import torch

from analysis_metrics import clustered, interval, summarize
from build_data import MODELS, digest, rows, sha
from objective import objective, time_intervals
from policy import ATOL, DATA, incremental, probabilities, seed_for
from recovery_gate import TrialLearner, tensor_digest
from training import publish, read, rollout
from kv_replay import prefix_replay as replay


def positions(length, seed):
    bins = min(length, 4)
    rng = random.Random(seed)
    selected = []
    for i in range(bins):
        lo, hi = i * length // bins, (i + 1) * length // bins
        selected.append((rng.randrange(lo, hi), hi-lo))
    return selected


def inner(first, second):
    parts = [torch.dot(x.float().flatten(), y.float().flatten())
             for x, y in zip(first, second, strict=True)]
    result = torch.stack(parts).cpu().double().sum().item()
    if not math.isfinite(result):
        raise ValueError('Non-finite parameter inner product')
    return result


def accumulate(total, values, reward):
    for target, gradient in zip(total, values, strict=True):
        target.add_(gradient, alpha=reward)


@torch.no_grad()
def distributions(initial, model, prefix, ids, q, outputs, sites, shared):
    """Use the actual FP32 q for centering and normalized FP64 measures for KL."""
    past = replay_cache = None
    repeats = {}
    # Bound the workspace used for reductions over the full vocabulary.
    chunks, saved = [], {}
    for start in range(0, len(ids), 8):
        part = []
        for t in range(start, min(start+8, len(ids))):
            z0, past = incremental(initial, prefix if t == 0 else ids[t-1], past)
            if sites:
                other, replay_cache = incremental(model, prefix if t == 0 else ids[t-1], replay_cache)
                for at, lane in sites:
                    if at == t:
                        repeats[t, lane] = probabilities(other)[lane].clone()
            part.append((z0, outputs[t][1]))
        z0, z = [torch.stack(tensors) for tensors in zip(*part)]
        p0 = torch.stack([probabilities(a) for a, _ in part]).cpu()
        p = torch.stack([probabilities(b) for _, b in part]).cpu()
        weights = q[start:start+len(part)].cpu()
        actions = ids[start:start+len(part)].cpu()
        log0 = z0.cpu().double().log_softmax(-1)
        logp = z.cpu().double().log_softmax(-1)
        actual = weights.double()
        for values in (p0, p, weights):
            if (not torch.isfinite(values).all() or values.min() < 0 or
                    (values.double().sum(-1) - 1).abs().max() > ATOL):
                raise ValueError('Unnormalized or invalid diagnostic probabilities')
        actual /= actual.sum(-1, keepdim=True)
        logq = torch.where(actual > 0, actual.log(), 0.)
        row = torch.stack([(weights-p0).abs().amax(-1), (p0-p).abs().amax(-1),
                           (actual * (logq-logp)).sum(-1), (log0.exp() * (log0-logp)).sum(-1),
                           (logq-logp).gather(-1, actions).squeeze(-1),
                           1 + actual.square().sum(-1) - 2 * actual.gather(-1, actions).squeeze(-1),
                           (actual-weights).norm(dim=-1), (actual-p).norm(dim=-1),
                           (actual-logp.exp()).abs().sum(-1) * .5], -1)
        chunks.append(row.cpu())
        for t, lane in sites:
            if start <= t < start+len(part):
                current = p[t-start, lane].to(q.device)
                repeat = repeats[t, lane]
                if (not torch.isfinite(repeat).all() or repeat.min() < 0 or
                        abs(repeat.cpu().double().sum().item()-1) > ATOL or
                        (current-repeat).abs().max() > ATOL):
                    raise ValueError('Changed learner distribution at fixed weights')
                saved[t, lane] = (p0[t-start, lane].to(q.device), current, repeat)
    values = torch.cat(chunks)
    if (not torch.isfinite(values).all() or values[:, :, 0].max() > ATOL
            or (shared and values[:, :, 1].max() != 0)):
        raise RuntimeError('Diagnostic initial policy or probability gate failed')
    return values, saved


def local_point(logits, q, p0, p, params, step, weight, scalar, repeat):
    def gradient(value):
        return torch.autograd.grad(value, params, retain_graph=True)

    local = gradient(scalar)
    local_energy = inner(local, local)
    del local
    weights, initial, current = (v.detach().cpu().double() for v in (q, p0, p))
    effective = weights / weights.sum()
    initial = initial / initial.sum()
    current = current / current.sum()
    observed = repeat.detach().cpu().double()
    numerical = (effective-initial).to(logits)
    drift = (initial-current).to(logits)
    noise = (observed / observed.sum()-current).to(logits)
    first = gradient((logits * numerical).sum())
    second = gradient((logits * drift).sum())
    n2, d2, product = inner(first, first), inner(second, second), inner(first, second)
    del first, second
    repeat_grad = gradient((logits * noise).sum())
    repeat_norm = math.sqrt(inner(repeat_grad, repeat_grad))
    del repeat_grad
    raw = gradient((logits * (effective-current).to(logits)).sum())
    raw_norm = math.sqrt(inner(raw, raw))
    del raw
    residual = (effective-weights).to(logits)
    centered = gradient((logits * residual).sum())
    return dict(position=step, ht_weight=weight, local_energy=local_energy,
                replay_logit_norm=noise.norm().item(), replay_parameter_norm=repeat_norm,
                weight_sum=weights.sum().item(), raw_logit_norm=(effective-current).norm().item(),
                centered_logit_norm=(effective-weights).norm().item(),
                numerical_logit_norm=numerical.norm().item(), policy_logit_norm=drift.norm().item(),
                numerical_parameter_energy=n2, policy_parameter_energy=d2, parameter_inner=product,
                numerical_parameter_norm=math.sqrt(n2), policy_parameter_norm=math.sqrt(d2),
                decomposition_norm=math.sqrt(max(0., n2+d2+2*product)),
                raw_conditional_norm=raw_norm,
                centered_residual_norm=math.sqrt(inner(centered, centered)))


def sequence_gradient(scores, params):
    """Preserve causal history in each VJP and sum parameter blocks in FP32."""
    total = None
    for start, end in time_intervals(len(scores)):
        block = torch.autograd.grad(torch.stack(scores[start:end]).sum(), params, retain_graph=True)
        if total is None:
            total = [g.detach().to(torch.float32, copy=True) for g in block]
        else:
            accumulate(total, block, 1.)
        del block
    return total


def signal_summary(points):
    rms = {}
    for space in ('logit', 'parameter'):
        rms[space] = {}
        for component in ('policy', 'numerical', 'replay'):
            key = f'{component}_{space}_norm'
            rms[space][component] = math.sqrt(mean(p[key] ** 2 for p in points))
    valid = all(row['policy'] > max(row['numerical'], row['replay']) for row in rms.values())
    return dict(rms=rms, distinguishable=valid, positions=len(points))


def measure_part(model, initial, trace, part, offset, selected, totals, reward_sums, shared):
    params = tuple(model.parameters())
    device = params[0].device
    ids, q, lengths = part
    prefix = torch.tensor([trace['prompt']] * len(lengths), device=device)
    ids, q = ids.to(device), q.to(device)
    outputs = replay(model, prefix, ids, q, None, 'B', trace=True)
    sites = [(t, lane) for lane, points in enumerate(selected) for t, _ in points]
    values, vectors = distributions(initial, model, prefix, ids, q, outputs, sites, shared)
    records, arrays = [], {}
    for lane, length in enumerate(lengths):
        index = offset + lane
        reward = trace['rewards'][index]
        raw_scores = [objective(outputs[t][1][lane], ids[t, lane], None, 'A') for t in range(length)]
        raw = sequence_gradient(raw_scores, params)
        raw_energy = inner(raw, raw)
        del raw, raw_scores
        scores = [outputs[t][0][lane] for t in range(length)]
        gradients = sequence_gradient(scores, params)
        energy = inner(gradients, gradients)
        accumulate(totals, gradients, 1)
        if reward_sums is not None:
            accumulate(reward_sums, gradients, reward)
        del gradients
        v = values[:length, lane]
        row = dict(reward=reward, response_tokens=length, full_energy=energy,
                   raw_full_energy=raw_energy, paired_energy_delta=energy-raw_energy,
                   max_numerical_error=v[:, 0].max().item(), policy_change=v[:, 1].max().item(),
                   tv_qp=v[:, 8].mean().item(), kl_qp=v[:, 2].mean().item(), kl_p0p=v[:, 3].mean().item(),
                   log_ratios=v[:, 4].tolist(), mean_abs_log_ratio=v[:, 4].abs().mean().item(),
                   logit_proxy=v[:, 5].tolist(), logit_local_energy=v[:, 5].sum().item(),
                   centered_logit_residual=v[:, 6].max().item(), raw_logit_mean_norm=v[:, 7].mean().item())
        if selected[lane]:
            points = []
            for t, weight in selected[lane]:
                p0, p, repeat = vectors[t, lane]
                points.append(local_point(outputs[t][1][lane], q[t, lane], p0, p, params,
                                          t, weight, outputs[t][0][lane], repeat))
                for label, tensor in [('q', q[t, lane]), ('p0', p0), ('p', p), ('repeat', repeat)]:
                    arrays[f'{index}_{t}_{label}'] = tensor.cpu().numpy()
            local = math.fsum(point['ht_weight'] * point['local_energy'] for point in points)
            row.update(positions=points, local_energy_ht=local, cross_energy_ht=energy-local,
                       cross_over_local=(energy-local)/local if local > 0 else None)
        records.append(row)
    return records, arrays


def ordered_rows(questions, seed, model):
    size, local = (32, 8) if model == MODELS[0] else (16, 4)
    order = sorted(range(64, 64+size),
                   key=lambda i: digest(f"{seed}:local-split:{questions[i]['semantic_id']}".encode()))
    return order, local


def condition(case, label, model, initial, sampler, tokenizer, valid, config, test, prompts):
    name, seed, width = config['model'], config['seed'], config['width']
    order, local = ordered_rows(test, seed, name)
    half = local // 2
    folder = case / 'verification' / label
    folder.mkdir(parents=True, exist_ok=True)
    summary = folder / 'summary.json'
    if summary.exists():
        return read(summary)
    # Each interrupted diagnostic attempt has its own evidence directory.
    attempt = folder / uuid.uuid4().hex
    attempt.mkdir()
    totals = [torch.zeros_like(p, dtype=torch.float32) for p in model.parameters()]
    cal, held, gradient_sums, metrics, groups = [], [], [], [], []
    for number, i in enumerate(order):
        row = test[i]
        sid = row['semantic_id']
        trace, parts = rollout(sampler, tokenizer, valid, row, prompts[i], width, seed, 'diagnostic')
        publish(case / 'verification' / f'behavior_{i:03d}.json', trace)
        sums = [torch.zeros_like(t) for t in totals] if half <= number < local else None
        values = []
        arrays = {}
        for part in parts:
            offset = len(values)
            selected = [positions(length, seed_for(seed, 'positions', sid, offset+lane)) if number < local else []
                        for lane, length in enumerate(part[2])]
            result, vectors = measure_part(model, initial, trace, part, offset, selected,
                                           totals, sums, label == 'shared0')
            values.extend(result)
            arrays.update(vectors)
        del part, parts
        if len(values) != 8:
            raise ValueError('Missing trajectory')
        if number < half:
            cal.append(values)
        elif number < local:
            held.append(values)
            gradient_sums.append([t.cpu() for t in sums])
        del sums
        group = dict(index=i, semantic_id=sid, metrics=values)
        if arrays:
            path = attempt / f'positions_{i:03d}.npz'
            with path.open('xb') as stream:
                np.savez_compressed(stream, **arrays)
            group['probability_sha256'] = sha(path)
        publish(attempt / f'group_{i:03d}.json', group)
        groups.append(group)
        metrics.extend(values)
        print('DIAGNOSTIC', name, seed, label, number+1, len(order), flush=True)
    gram = [[inner(a, b) for b in gradient_sums] for a in gradient_sums]
    del gradient_sums
    report = summarize(cal, held, gram, seed_for(seed, 'bootstrap'))
    report['mean_centered_score_norm'] = math.sqrt(inner(totals, totals))/len(metrics)
    del totals
    report['trajectory_means'] = {key: mean(r[key] for r in metrics) for key in (
        'full_energy', 'logit_local_energy', 'tv_qp', 'kl_qp', 'kl_p0p', 'mean_abs_log_ratio',
        'raw_logit_mean_norm', 'centered_logit_residual', 'reward', 'response_tokens')}
    sites = [point for item in metrics for point in item.get('positions', [])]
    report['tim'] = signal_summary(sites)
    report['position_means'] = {key: mean(s[key] for s in sites) for key in (
        'numerical_logit_norm', 'policy_logit_norm', 'numerical_parameter_norm', 'policy_parameter_norm',
        'parameter_inner', 'raw_conditional_norm', 'centered_residual_norm')}
    subset = [r for r in metrics if 'cross_energy_ht' in r]
    cross = [r['cross_energy_ht'] for r in subset]
    report['ht'] = dict(mean=mean(cross), absolute_sample_mean=mean(map(abs, cross)),
                        quantiles=np.quantile(cross, [0, .25, .5, .75, 1]).tolist(),
                        reward_cross=mean(r['reward']*r['cross_energy_ht'] for r in subset),
                        local_mean=mean(r['local_energy_ht'] for r in subset))
    report.update(label=label, attempt=attempt.name, local=local, gram=gram, order=order,
                  policy_signal=any(r['policy_change'] > 0 for r in metrics),
                  max_numerical_error=max(r['max_numerical_error'] for r in metrics),
                  max_policy_change=max(r['policy_change'] for r in metrics),
                  trajectories=len(metrics))
    accuracy, collapse = [], []
    for i in range(64):
        trace, parts = rollout(model, tokenizer, valid, test[i], prompts[i], width, seed, 'evaluation')
        del parts
        publish(attempt / f'accuracy_{i:03d}.json', trace)
        accuracy.append(trace['rewards'].count(1)/8)
        collapse.append(int(len({r['token_sha256'] for r in trace['outcomes']}) == 1))
    report.update(accuracy=mean(accuracy), accuracy_by_group=accuracy,
                  collapse_rate=mean(collapse), collapse_by_group=collapse)
    for key, (point, draws, exploratory) in clustered(groups, accuracy, seed_for(seed, 'bootstrap'), collapse).items():
        report['metrics'][key] = dict(interval(point, draws.tolist()), exploratory=exploratory)
    report['behavior_hashes'] = {i: sha(case / 'verification' / f'behavior_{i:03d}.json') for i in order}
    report['file_hashes'] = {f.name: sha(f) for f in sorted(attempt.iterdir())}
    publish(summary, report)
    return report


def evaluate(case, sampler, tokenizer, valid, config, checkpoints):
    from policy import load
    name = config['model']
    test = rows(DATA / 'test.jsonl')
    prompts = rows(DATA / f'{name}_test.jsonl')
    learner = TrialLearner(load(name, 1))
    initial = load(name, 1, learner=False)
    labels = ['shared0', 'A16', 'B16', 'A64', 'B64'] if name == MODELS[0] else ['shared0', 'A64']
    results = {}
    for label in labels:
        if label != 'shared0':
            entry = checkpoints[label[1:]][label[0]]
            learner.restore(case / 'checkpoints' / entry['path'], entry['sha256'], entry['metadata'])
            if tensor_digest(dict(learner.model.named_parameters())) != entry['bf16']:
                raise RuntimeError(f'Checkpoint mismatch {label}')
        results[label] = condition(case, label, learner.model, initial, sampler, tokenizer,
                                   valid, config, test, prompts)
    return results
