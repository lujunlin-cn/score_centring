"""Full-parameter group diagnostics for EXP-002 v1.1.

measure(model, initial, trace, parts, *, seed, detailed, repeat, batch=None,
        cache=None, verify=False) requires independent models on the learner
and CPU microbatches from runtime11.draw. cache is FrozenLogits(initial).
Results include gram, raw_gram, cross_gram (SC rows and raw columns), lengths,
rewards, proxy, local, local2, points (flat HT1 records), trajectories,
repeat_s (extra HT2), gram_s (CPU reduction), and verification in check mode.
The caller times the full job. BatchAccumulator().result() returns gram/tokens.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
from time import perf_counter

import numpy as np
import torch

import accelerated_learner
from diagnostics import inner, positions, sequence_gradient
from fast_diagnostics import local_point
from frozen_logits import FrozenLogits, fingerprint
from objective import objective
from paired_distributions import distributions
from policy import seed_for
from stats11 import coefficients


BLOCK = 262144


def _tiles(vectors):
    """Iterate through one common parameter layout, bounding the host workspace."""
    for layer in zip(*vectors, strict=True):
        if any(value.shape != layer[0].shape for value in layer):
            raise ValueError('Parameter layout mismatch')
        rows = [value.flatten() for value in layer]
        for begin in range(0, rows[0].numel(), BLOCK):
            yield torch.stack([row[begin:begin+BLOCK] for row in rows])


def gram_matrix(vectors):
    matrix = torch.zeros((len(vectors), len(vectors)), dtype=torch.float64)
    for tile in _tiles(vectors):
        # Accumulate in FP64 even for matrix entries very close to the diagonal.
        block = tile.double()
        # Preserve the same 8 x 8 reduction for the primary matrix in both
        # ordinary and detailed measurements. A single 16 x 16 GEMM can change
        # a last FP64 bit when BLAS selects a different micro-kernel.
        for i in range(0, len(vectors), 8):
            for j in range(i, len(vectors), 8):
                result = matrix[i:i+8, j:j+8]
                result.add_(block[i:i+8] @ block[j:j+8].T)
                if i != j:
                    matrix[j:j+8, i:i+8].copy_(result.T)
    if not torch.isfinite(matrix).all():
        raise ValueError('Nonfinite full-parameter Gram')
    return matrix.numpy()


def _basis(rewards, proxy):
    rewards = np.asarray(rewards, dtype=float)
    uniform = coefficients(rewards, np.ones_like(rewards))[0]
    weighted = coefficients(rewards, np.asarray(proxy, dtype=float))[0]
    return torch.from_numpy(np.stack([uniform, weighted - uniform]))


class BatchAccumulator:
    """Two full FP32 vectors per batch, including all cross-prompt inner products."""
    def __init__(self, *, verify=False):
        self.basis = None
        self.direct = [] if verify else None
        self.tokens = 0
        self.groups = 0

    def add(self, vectors, rewards, proxy, tokens):
        if self.groups >= 8 or len(vectors) != 8 or tokens < 8:
            raise ValueError('Invalid H5 batch')
        if self.basis is None:
            self.basis = [[torch.zeros_like(x) for x in vectors[0]] for _ in range(2)]
        weights = _basis(rewards, proxy)
        if self.direct is not None:
            if not self.direct:
                self.direct = [[torch.zeros_like(x) for x in vectors[0]] for _ in range(2)]
            # Independent leave-one-out reductions at lambda=0,1, using only peers.
            reference = torch.zeros((2, 8), dtype=torch.float64)
            for i, reward in enumerate(rewards):
                peers = [j for j in range(8) if i != j]
                u = sum(float(rewards[j]) for j in peers) / 7
                total = math.fsum(proxy[j] for j in peers)
                p = math.fsum(proxy[j] * rewards[j] for j in peers) / total if total else u
                reference[0, i] = (reward - u) / 8
                reference[1, i] = (reward - p) / 8
        for param, layer in enumerate(zip(*vectors, strict=True)):
            targets = [row[param].flatten() for row in self.basis]
            rows = [tensor.flatten() for tensor in layer]
            for start in range(0, rows[0].numel(), BLOCK):
                matrix = torch.stack([value[start:start+BLOCK] for value in rows])
                updates = (weights @ matrix.double()).float()
                if self.direct is not None:
                    for values, coeff in zip(self.direct, reference, strict=True):
                        direct = (matrix.double() * coeff[:, None]).sum(0).float()
                        values[param].view(-1)[start:start+BLOCK].add_(direct)
                for target, increment in zip(targets, updates, strict=True):
                    target[start:start+BLOCK].add_(increment)
        self.tokens += tokens
        self.groups += 1

    def result(self):
        if self.groups != 8:
            raise ValueError('Expected eight complete H5 prompts')
        h = gram_matrix(self.basis)
        result = dict(gram=h.tolist(), tokens=self.tokens)
        if self.direct is not None:
            actual = gram_matrix(self.direct)
            transform = np.array([[1., 0.], [1., 1.]])
            predicted = transform @ h @ transform.T
            delta = float(np.abs(predicted - actual).max())
            scale = float(np.max(np.abs(actual)))
            if delta > 1e-6 * scale:
                raise ValueError(f'H5 direct sum mismatch {delta}, scale {scale}')
            checks = []
            for mode, factor in [('token', 14 / self.tokens), ('count', 14 / 64), ('raw', 1 / 8)]:
                for coefficient in (0., .125, .5, 1.):
                    mix = np.array([1.-coefficient, coefficient])
                    uv = np.array([1., coefficient])
                    direct_norm = factor * math.sqrt(max(0., mix @ actual @ mix))
                    norm = factor * math.sqrt(max(0., uv @ h @ uv))
                    clipped = norm * min(1., 1. / (norm + 1e-6))
                    direct_clipped = direct_norm * min(1., 1. / (direct_norm + 1e-6))
                    if abs(clipped-direct_clipped) > 1e-6 * max(1., direct_clipped):
                        raise ValueError('H5 clipping reconstruction failed')
                    checks.append(dict(mode=mode, coefficient=coefficient, direct_norm=direct_norm,
                                       norm=norm, clipped=clipped, direct_clipped=direct_clipped))
            result['verification'] = dict(direct_UP=actual.tolist(), predicted_UP=predicted.tolist(),
                                          max_abs=delta, scale=scale, token_factor=14 / self.tokens,
                                          scaling=checks)
        return result


def _verification(vectors, matrix, rewards):
    """Check the F-U differences via direct sums of individual score VJPs."""
    rewards = np.asarray(rewards, dtype=float)
    c = torch.from_numpy(np.stack([coefficients(rewards, w)[0]
                                   for w in (np.ones(8), matrix.diagonal())]))
    direct = torch.zeros((2, 2), dtype=torch.float64)
    for tile in _tiles(vectors):
        block = tile.double()
        for i, weights in enumerate(c):
            contributions = block * weights[:, None]
            direct[i, 0] += contributions.square().sum()
            direct[i, 1] += contributions.sum(0).square().sum()
    predicted = np.array([[np.dot(a*a, matrix.diagonal()), a @ matrix @ a] for a in c.numpy()])
    expected = direct.numpy()
    delta_error = np.abs(np.diff(predicted, axis=0) - np.diff(expected, axis=0))[0]
    tolerance = 0.005 * expected[0, 1]
    if (not np.isfinite(expected).all() or np.any(delta_error > tolerance)
            or (np.ptp(rewards) > 0 and expected[0, 1] <= 0)
            or (np.ptp(rewards) == 0 and np.any(predicted != 0))):
        raise ValueError(f'Direct VJP check failed {expected}, {predicted}')
    zero = coefficients(np.zeros(8), matrix.diagonal())[0]
    if np.any(zero) or zero @ matrix @ zero != 0:
        raise ValueError('Zero-advantage negative control failed')
    return dict(direct=expected.tolist(), quadratic=predicted.tolist(), zero_control=True,
                delta_D_error=float(delta_error[0]), delta_M_error=float(delta_error[1]),
                tolerance=float(tolerance))


def _hash(tensor):
    data = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(memoryview(data).cast('B')).hexdigest()


def _host_gradient(scores, params):
    gradient = sequence_gradient(scores, params)
    return [g.detach().to('cpu').contiguous() for g in gradient]


def _points(trace, seed, index, length, key):
    return positions(length, seed_for('v1.0', seed, key, trace['semantic_id'], index))


def _repeat(scores, params, sites):
    records = []
    for t, weight in sites:
        values = torch.autograd.grad(scores[t], params, retain_graph=True)
        squared = inner(values, values)
        del values
        if not math.isfinite(squared):
            raise ValueError('Nonfinite HT2 full-parameter norm')
        records.append(dict(position=t, ht_weight=weight, local_energy=squared))
    return records


def _ht(points):
    return math.fsum(p['ht_weight'] * p['local_energy'] for p in points)


def _sampler_rows(center, lengths, receipt, outcomes):
    """Reconstruct the detached centre independently from the actual multinomial weights."""
    rows = getattr(center, 'raw_rows', None)
    if rows is None:
        # Synthetic unit fixtures may supply an already-normalized distribution.
        if 'normalization_error' in receipt or any('q_sha256' in item for item in outcomes):
            raise ValueError('Missing original sampling rows for a recorded probe')
        return center
    if (rows.shape != center.shape or rows.requires_grad or rows.device.type != 'cpu'
            or rows.dtype != torch.float32 or rows.data_ptr() == center.data_ptr()):
        raise ValueError('Invalid original sampling rows')
    if 'raw_sha256' in receipt and (receipt['shape'] != list(rows.shape)
                                   or _hash(rows) != receipt['raw_sha256']):
        raise ValueError('Unnormalized microbatch changed')
    for lane, length in enumerate(lengths):
        if _hash(rows[:length, lane]) != outcomes[lane]['q_sha256']:
            raise ValueError('Original sampling row digest mismatch')
    errors, rounding = [], []
    for block, actual in zip(rows.split(16), center.split(16), strict=True):
        source = block.double()
        sums = source.sum(-1, keepdim=True)
        if not (sums - 1).abs().max().item() <= 2e-6 or source.min().item() < 0:
            raise ValueError('Invalid original sampling weights')
        source.div_(sums)
        if not torch.equal(source.float(), actual):
            raise ValueError('Changed FP32 centre for the sampled distribution')
        errors.extend((sums.squeeze(-1) - 1).tolist())
        rounding.extend((source - actual).abs().amax(-1).tolist())
    if receipt['normalization_error'] != errors or receipt['rounding_error'] != rounding:
        raise ValueError('Sampler normalization receipt mismatch')
    return rows


def _conditional(logits, source, center, p0, p, params, t, weight, score, replayed):
    """The behavior law is source/sum(source), while SGD uses its FP32 image."""
    point = local_point(logits, source, p0, p, params, t, weight, score, replayed)
    exact, initial, current = (x.detach().cpu().double() for x in (source, p0, p))
    exact /= exact.sum()
    initial /= initial.sum()
    current /= current.sum()
    point['logit_inner'] = torch.dot(exact - initial, initial - current).item()
    # local_point also measures the uncorrected residual. Keep that independent
    # VJP so the effect of the normalization itself can be checked at each site.
    point['uncorrected_residual_norm'] = point['centered_residual_norm']
    point['uncorrected_logit_norm'] = point['centered_logit_norm']
    if not torch.equal(source, center):
        residual = exact - center.double()
        point['centered_logit_norm'] = residual.norm().item()
        if torch.count_nonzero(residual):
            grad = torch.autograd.grad(logits, params, grad_outputs=residual.to(logits), retain_graph=True)
            point['centered_residual_norm'] = math.sqrt(inner(grad, grad))
        else:
            point['centered_residual_norm'] = 0.
    point.update(source_sha256=_hash(source), q_sha256=_hash(center), p0_sha256=_hash(p0),
                 p_sha256=_hash(p), replay_sha256=_hash(replayed))
    return point


def _pair(model, initial, trace, part, first, *, seed, detailed, repeat, cache):
    params = tuple(model.parameters())
    device = params[0].device
    ids, weights, lengths = part
    receipt = trace['normalization'][first // 2]
    if (lengths != receipt['lengths'] or weights.requires_grad or weights.device.type != 'cpu'
            or _hash(weights) != receipt['effective_sha256']):
        raise ValueError('Behavior microbatch does not match the normalized receipt')
    source = _sampler_rows(weights, lengths, receipt, trace['outcomes'][first:first+2])
    selected = []
    for lane, length in enumerate(lengths):
        i = first + lane
        if ids[:length, lane, 0].tolist() != trace['outcomes'][i]['tokens']:
            raise ValueError('Behavior token/length mismatch')
        selected.append(_points(trace, seed, i, length, 'ht1') if detailed else [])
    prefix = torch.tensor([trace['prompt']] * 2, dtype=torch.long, device=device)
    ids = ids.to(device)
    q = weights.to(device)
    outputs = accelerated_learner.replay(model, prefix, ids, q, None, 'B', trace=True)
    sites = [(t, lane) for lane, samples in enumerate(selected) for t, _ in samples]
    behavior = source.to(device) if source is not weights else q
    metrics, vectors = distributions(initial, model, prefix, ids, behavior, outputs, sites, False, cache=cache)
    del behavior
    sc, raw, records = [], [], []
    repeat_s = 0.
    for lane, length in enumerate(lengths):
        index = first + lane
        scores = [outputs[t][0][lane] for t in range(length)]
        sc.append(_host_gradient(scores, params))
        row = metrics[:length, lane]
        record = dict(response=index, kl_qp=row[:, 2].mean().item(), kl_p0p=row[:, 3].mean().item(),
                      tv_qp=row[:, 8].mean().item(), log_ratios=row[:, 4].tolist(),
                      policy_change=row[:, 1].max().item(), max_numerical_error=row[:, 0].max().item(),
                      proxy=row[:, 5].sum().item(), positions=[], repeat_positions=[])
        if detailed:
            raw_scores = [objective(outputs[t][1][lane], ids[t, lane], None, 'A') for t in range(length)]
            raw.append(_host_gradient(raw_scores, params))
            for t, weight in selected[lane]:
                logits = outputs[t][1][lane]
                p0, p, replayed = vectors[t, lane]
                point = _conditional(logits, source[t, lane], weights[t, lane], p0, p, params,
                                     t, weight, scores[t], replayed)
                point['response'] = index
                record['positions'].append(point)
            if repeat:
                start = perf_counter()
                second = _points(trace, seed, index, length, 'ht2')
                record['repeat_positions'] = _repeat(scores, params, second)
                repeat_s += perf_counter() - start
        records.append(record)
    return sc, raw, records, repeat_s


class DualReplay:
    """Independent models and cache for odd microbatches on process-local NPU 0."""
    def __init__(self, model, initial, replica, frozen, cache=None):
        from recovery_gate import tensor_digest
        models = (model, initial, replica, frozen)
        devices = [next(m.parameters()).device for m in models]
        if not all(d.type == 'cpu' for d in devices):
            if any(d.type != 'npu' for d in devices) or [d.index for d in devices] != [1, 1, 0, 0]:
                raise ValueError('Diagnostics require the independent 1/0 device pair')
        seen = set()
        for i, branch in enumerate(models):
            if branch.training or any(p.requires_grad != (i % 2 == 0) for p in branch.parameters()):
                raise ValueError('Invalid gradient mode on diagnostic replica')
            locations = {(p.device, p.untyped_storage().data_ptr()) for p in branch.parameters()}
            if not seen.isdisjoint(locations) or any(device != devices[i] for device, _ in locations):
                raise ValueError('Aliased or mixed-device diagnostic weights')
            seen.update(locations)
        for left, right in ((model, replica), (initial, frozen)):
            if tensor_digest(dict(left.named_parameters())) != tensor_digest(dict(right.named_parameters())):
                raise ValueError('Diagnostic replica weight mismatch')
        self.replica = replica
        self.frozen = frozen
        self.cache = FrozenLogits(frozen) if cache is None else cache
        self.cache.check(frozen)
        self.signatures = tuple(fingerprint(m) for m in models)

    def check(self, model, initial):
        if self.signatures != tuple(fingerprint(m) for m in (model, initial, self.replica, self.frozen)):
            raise ValueError('Diagnostic replica changed during measurement')

    def original(self, model, initial):
        from policy import load
        from runtime11 import MODEL
        return DualReplay(model, initial, load(MODEL, 0, learner=True), self.frozen, self.cache)


def parallel_replay(model, initial, case, identity, seed, step):
    import runtime11
    if not runtime11.dual():
        return None
    from policy import load
    from train11 import restore_arm
    replica = restore_arm(case, identity, seed, 'A', step, device=0)
    return DualReplay(model, initial, replica, load(runtime11.MODEL, 0, learner=False))


def cache_totals(cache, parallel):
    if parallel is None:
        return cache.hits, cache.misses, cache.size
    return (cache.hits + parallel.cache.hits, cache.misses + parallel.cache.misses,
            cache.size + parallel.cache.size)


def _warm_decoder(model, prompt, ids):
    # The first graph capture can affect other threads. Complete it serially on the
    # bound device before either branch enters its differentiated forward context.
    from graph_sampling import _bind
    from policy import incremental
    device = next(model.parameters()).device
    session = _bind(model, 2)
    if not session.decoder.ready:
        with torch.npu.device(device.index), session.activate() as decoder:
            prefix = torch.tensor([prompt, prompt], device=device)
            _, past = incremental(decoder, prefix, None)
            incremental(decoder, ids[0].to(device), past)


def _critical_repeat(branches):
    return max(b['end_s'] for b in branches) - max(b['end_s']-b['repeat_s'] for b in branches)


def _parallel_pairs(model, initial, trace, parts, seed, detailed, repeat, cache, parallel, timings):
    parallel.check(model, initial)
    if next(model.parameters()).device.type == 'npu':
        for current, frozen in ((model, initial), (parallel.replica, parallel.frozen)):
            _warm_decoder(frozen, trace['prompt'], parts[0][0])
            if detailed:
                _warm_decoder(current, trace['prompt'], parts[0][0])

    origin = perf_counter()

    def branch(current, frozen, local_cache, start):
        device = next(current.parameters()).device
        if device.type == 'npu':
            torch.npu.set_device(device.index)
        pairs = [_pair(current, frozen, trace, parts[i], 2*i, seed=seed, detailed=detailed,
                       repeat=repeat, cache=local_cache) for i in (start, start+2)]
        return pairs, dict(device=str(device), end_s=perf_counter()-origin, repeat_s=sum(p[3] for p in pairs))

    other_cache = parallel.cache if cache is not None else None
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='gram-npu0') as pool:
        future = pool.submit(branch, parallel.replica, parallel.frozen, other_cache, 1)
        even, primary = branch(model, initial, cache, 0)
        odd, secondary = future.result()
    parallel.check(model, initial)
    branches = [primary, secondary]
    if timings is not None:
        timings['branches'] = branches
    return [even[0], odd[0], even[1], odd[1]], _critical_repeat(branches)


def measure(model, initial, trace, parts, *, seed, detailed, repeat, batch=None, cache=None,
            verify=False, parallel=None, timings=None):
    """Measure exactly one 8-response prompt. The caller retains its original trace."""
    if repeat and not detailed:
        raise ValueError('HT2 requires detailed diagnostics')
    if (model.training or initial.training or next(model.parameters()).device != next(initial.parameters()).device
            or not all(p.requires_grad for p in model.parameters()) or any(p.requires_grad for p in initial.parameters())):
        raise ValueError('Expected independent full-parameter learner and frozen initial on one device')
    accelerated_learner._check_group(parts, model.config.vocab_size)
    lengths = [n for _, _, pair in parts for n in pair]
    rewards = trace['rewards']
    if (len(rewards) != 8 or not set(rewards).issubset({0, 1}) or sum(lengths) != trace['valid_tokens']
            or [o['reward'] for o in trace['outcomes']] != rewards or len(trace['normalization']) != 4):
        raise ValueError('Group size, token count or reward mismatch')
    centered, raw, trajectories = [], [], []
    if parallel is None:
        pairs = [_pair(model, initial, trace, part, 2*i, seed=seed, detailed=detailed,
                       repeat=repeat, cache=cache) for i, part in enumerate(parts)]
        extra = sum(pair[3] for pair in pairs)
    else:
        pairs, extra = _parallel_pairs(model, initial, trace, parts, seed, detailed, repeat,
                                       cache, parallel, timings)
    for sc, normal, records, _ in pairs:
        centered.extend(sc)
        raw.extend(normal)
        trajectories.extend(records)
    if [row['response'] for row in trajectories] != list(range(8)):
        raise ValueError('Reordered diagnostic responses')
    start = perf_counter()
    joint = gram_matrix(centered + raw)
    h = joint[:8, :8]
    proxy = [record['proxy'] for record in trajectories]
    if (joint.diagonal() <= 0).any() or min(proxy) < 0:
        raise ValueError('Zero sequence gradient or invalid proxy')
    local = [_ht(record['positions']) for record in trajectories] if detailed else None
    local2 = [_ht(record['repeat_positions']) for record in trajectories] if repeat else None
    if batch is not None:
        batch.add(centered, rewards, proxy, sum(lengths))
    gram_s = perf_counter() - start
    return dict(semantic_id=trace['semantic_id'], gram=h.tolist(), lengths=lengths, rewards=rewards,
                proxy=proxy, local=local, local2=local2, raw_gram=joint[8:, 8:].tolist() if detailed else None,
                cross_gram=joint[:8, 8:].tolist() if detailed else None,
                points=[p for row in trajectories for p in row['positions']], trajectories=trajectories,
                repeat_s=extra, gram_s=gram_s,
                verification=_verification(centered, h, rewards) if verify else None)
