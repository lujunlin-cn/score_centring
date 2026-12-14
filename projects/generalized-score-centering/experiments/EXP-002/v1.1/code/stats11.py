"""EXP-002 v1.1. Paired prompt statistics from detached full-parameter Gram records."""
import csv
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path
import random
from xml.sax.saxutils import escape

import numpy as np

from runtime11 import SEEDS, digest

DRAWS = 5000
MIN_DRAWS = 4750
METHODS = ('U', 'P', 'P_D', 'P_half', 'T')
GAIN = tuple('gain_' + ref for ref in METHODS)
POINTS = ('initial', 'A32', 'B32')


def ratio(x, y):
    """An undefined ratio stays missing until JSON export, including in resamples."""
    return np.divide(x, y, where=y > 0, out=np.full(np.broadcast(x, y).shape, np.nan))


def check_gram(matrix, k):
    h = np.asarray(matrix, dtype=float)
    if h.shape[-2:] != (k, k) or not np.isfinite(h).all() or not np.allclose(h, h.swapaxes(-1, -2), rtol=1e-12, atol=1e-14):
        raise ValueError('Invalid full-parameter Gram matrix')
    diag = h.diagonal(axis1=-2, axis2=-1)
    if np.any(diag < 0):
        raise ValueError('Negative Gram diagonal')
    # Scale to unit diagonal before the eigensolve. All parameter dot products
    # are accumulated in FP64, including nearly collinear raw and SC vectors.
    norms = np.sqrt(diag)
    scale = norms[..., None, :] * norms[..., :, None]
    if np.any((scale == 0) & (h != 0)):
        raise ValueError('Nonzero inner product with a zero-energy vector')
    corr = np.divide(h, scale, out=np.zeros_like(h), where=scale > 0)
    if np.any(np.linalg.eigvalsh(corr)[..., 0] < -1e-11 * k):
        raise ValueError('Gram matrix is not positive semidefinite')
    return h


def coefficients(rewards, weights):
    """Build coefficients with an explicit exclusion mask, also for extreme weights."""
    rewards = np.asarray(rewards, dtype=float)
    weights = np.asarray(weights, dtype=float)
    k = rewards.shape[-1]
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError('Invalid leave-one-out weights')
    peers = weights[..., None, :] * (1 - np.eye(k))
    denom = peers.sum(-1)
    uniform = (rewards.sum(-1, keepdims=True) - rewards) / (k - 1)
    baseline = np.divide((peers * rewards[..., None, :]).sum(-1), denom,
                         out=uniform.copy(), where=denom > 0)
    # Equal nonzero weights must reproduce U exactly, even after rescaling.
    baseline = np.where(np.ptp(weights, axis=-1, keepdims=True) == 0, uniform, baseline)
    return (rewards - baseline) / k, denom


def inner(x, h, y):
    return np.einsum('...i,...ij,...j->...', x, h, y)


def k4(rewards, gram):
    """One prompt is one observation, also when averaging all 35 partitions."""
    left = np.array([(0,) + other for other in combinations(range(1, 8), 3)])
    right = np.array([[i for i in range(8) if i not in half] for half in left])
    energy = gram.diagonal(axis1=-2, axis2=-1)
    result = {}
    for name, weight in [('U', np.ones_like(rewards)), ('F', energy)]:
        a, b = [coefficients(rewards[..., half], weight[..., half])[0] for half in (left, right)]
        aa = inner(a, gram[..., left[:, :, None], left[:, None, :]], a)
        bb = inner(b, gram[..., right[:, :, None], right[:, None, :]], b)
        ab = inner(a, gram[..., left[:, :, None], right[:, None, :]], b)
        moment = (aa + bb) / 2
        result['M4_' + name] = moment.mean(-1)
        result['V4_' + name] = (moment - ab).mean(-1)
        result['halves_M_' + name] = moment[..., 0]
        result['halves_D_' + name] = ((a**2 * energy[..., left] + b**2 * energy[..., right]).sum(-1) / 2)[..., 0]
    for key in ('M4', 'V4', 'halves_M', 'halves_D'):
        result[key + '_gap'] = result[key + '_F'] - result[key + '_U']
    return result


def terms(rows, *, detailed=False):
    """Shape [prompt]. Store M,D at U and the two polynomial coefficients per method."""
    r = np.asarray([row['rewards'] for row in rows], dtype=float)
    if r.shape != (len(rows), 8) or not np.isin(r, [0, 1]).all():
        raise ValueError('Incomplete or nonbinary group')
    h = check_gram([row['gram'] for row in rows], 8)
    energy = h.diagonal(axis1=-2, axis2=-1)
    weights = {'F': energy, 'P': np.array([row['proxy'] for row in rows]),
               'T': np.array([row['lengths'] for row in rows])}
    if detailed:
        weights['L'] = np.array([row['local'] for row in rows])
    if any(w.shape != r.shape for w in weights.values()) or np.any((weights['T'] < 1) | (weights['T'] > 1024)):
        raise ValueError('Invalid trajectory dimensions')
    u, _ = coefficients(r, np.ones_like(r))
    np.testing.assert_allclose(u, (r - r.mean(-1, keepdims=True)) / 7, rtol=1e-12)
    np.testing.assert_allclose(coefficients(r, np.full_like(r, 3.))[0], u, rtol=1e-12)
    out = dict(M_U=inner(u, h, u), D_U=(u**2 * energy).sum(-1),
               correct=r.sum(-1), mean_energy=energy.mean(-1), mean_score_squared=h.mean((-1, -2)))
    constant = np.ptp(r, axis=-1) == 0
    for key, w in weights.items():
        c, denom = coefficients(r, w)
        pairs = r.reshape(-1, 2)
        np.testing.assert_array_equal(coefficients(pairs, w.reshape(-1, 2))[0], (pairs - pairs[:, ::-1]) / 2)
        reverse, _ = coefficients(r[:, ::-1], w[:, ::-1])
        np.testing.assert_allclose(c, reverse[:, ::-1], atol=1e-14)
        if np.any(c[constant] != 0):
            raise ValueError('Constant rewards must yield zero gradient')
        delta = c - u
        out['fallback_' + key] = (denom == 0).sum(-1)
        out['fallback_rate_' + key] = out['fallback_' + key] / r.shape[-1]
        out['denominator_' + key] = denom.mean(-1)
        out['ess_' + key] = ratio(w.sum(-1)**2, (w**2).sum(-1))
        for metric, linear, quadratic in [('M', inner(u, h, delta), inner(delta, h, delta)),
                                          ('D', (u * delta * energy).sum(-1), (delta**2 * energy).sum(-1))]:
            out[metric + '_' + key + '_uv'] = linear
            out[metric + '_' + key + '_vv'] = np.maximum(quadratic, 0)
            out[metric + '_' + key] = out[metric + '_U'] + 2 * linear + quadratic
    return out


def calibration(averages):
    fitted = {}
    for method in ('F', 'P'):
        for kind, metric in [('H', 'M'), ('D', 'D')]:
            prefix = metric + '_' + method
            denom = averages[prefix + '_vv']
            value = ratio(-averages[prefix + '_uv'], denom)
            fitted[method + '_' + kind] = np.clip(value, 0, 1)
    return fitted


def fit(rows):
    """Pure calibration-only receipt. Missing fits explicitly fall back to zero."""
    table = terms(rows)
    observed = [dict(semantic_id=r['semantic_id'], **{k: r[k] for k in ('gram', 'lengths', 'proxy', 'rewards')})
                for r in rows]
    averages = {key: col.mean() for key, col in table.items()}
    values = calibration(averages)
    return dict(count=len(rows), mixed=int(np.sum((table['correct'] > 0) & (table['correct'] < 8))),
                ids_sha256=digest([r['semantic_id'] for r in rows]), evidence_sha256=digest(observed),
                lambdas={k: float(v) if np.isfinite(v) else 0. for k, v in values.items()},
                degenerate=[k for k, v in values.items() if not np.isfinite(v)],
                coefficients={k: float(v) for k, v in averages.items() if k.endswith(('_uv', '_vv'))})


def weights_for(seed, split, n, index_hashes, deleted=()):
    """First row is the original statistic, then paired bootstrap and jackknife rows."""
    rng_seed = int(digest(['v1.0', seed, 'bootstrap', split, 0])[:16], 16) & ((1 << 63) - 1)
    rng = random.Random(rng_seed)
    raw = np.fromiter((rng.randrange(n) for _ in range(DRAWS * n)), dtype='<u4').reshape(DRAWS, n)
    index_hashes[split] = dict(sha256=hashlib.sha256(raw.tobytes()).hexdigest(), seed=rng_seed, n=n)
    weights = np.full((1 + DRAWS + len(deleted), n), 1. / n)
    counts = np.bincount((raw + n * np.arange(DRAWS)[:, None]).ravel(), minlength=DRAWS * n)
    weights[1:1+DRAWS] = counts.reshape(DRAWS, n) / n
    for j, item in enumerate(deleted, 1 + DRAWS):
        if item['seed'] == seed and item['split'] == split:
            weights[j] = 1. / (n-1)
            weights[j, item['index']] = 0
    return weights


def averages(table, weights):
    result = {}
    for name, values in table.items():
        valid = np.isfinite(values)
        numerator = np.einsum('ij,j->i', weights, np.where(valid, values, 0.))
        result[name] = numerator if valid.all() else ratio(numerator, np.einsum('ij,j->i', weights, valid))
    return result


def polynomial(table, metric, method, amount):
    prefix = metric + '_' + method
    return table[metric + '_U'] + amount * (2 * table[prefix + '_uv'] + amount * table[prefix + '_vv'])


def contrasts(cal, hold):
    """Refit in each draw. F and P fits have separate degeneracy masks."""
    fitted = calibration(cal)
    out = {k: v for k, v in hold.items() if not k.endswith(('_uv', '_vv'))}
    for method in ('P', 'F'):
        fits = {kind: fitted[method + '_' + kind] for kind in ('H', 'D')}
        for kind, value in fits.items():
            label = method + '_' + kind
            out['lambda_' + label] = np.where(np.isfinite(value), value, 0.)
            out['degenerate_' + label] = (~np.isfinite(value)).astype(float)
            out['boundary_' + label] = np.where(np.isnan(value), np.nan, (value == 0) | (value == 1))
        for kind, amount in dict(fits, half=0.5).items():
            for metric in ('D', 'M'):
                out[f'{metric}_{method}_{kind}'] = polynomial(hold, metric, method, amount)
    out['delta_D'] = out['D_F'] - out['D_U']
    out['delta_M'] = out['M_F'] - out['M_U']
    out['delta_peer'] = out['delta_M'] - out['delta_D']
    for method in ('P', 'F'):
        names = [ref.replace('P', method) for ref in METHODS]
        contrasts = [out['M_' + ref] - out['M_' + method + '_H'] for ref in names]
        valid = np.isfinite(contrasts).all(axis=0)
        prefix = 'gain_' if method == 'P' else 'F_gain_'
        for ref, value in zip(names, contrasts, strict=True):
            out[prefix + ref + '_raw'] = np.where(valid, value, np.nan)
    return out


RATIOS = {'d': 'delta_D', 'g': 'delta_M', 'r': 'delta_peer'}
F_GAIN = ('F_gain_U', 'F_gain_F', 'F_gain_F_D', 'F_gain_F_half', 'F_gain_T')
for _name in GAIN + F_GAIN:
    RATIOS[_name] = _name + '_raw'


def normalize(records, good):
    base = np.where(good & np.isfinite(records['M_U']), records['M_U'], 0.)
    for name, key in RATIOS.items():
        records[name] = ratio(records[key], base)
    # The primary pair and each calibration family have separate joint draws.
    # Enforce that rule after division, including when a tiny denominator overflows.
    for names in (('d', 'g'), GAIN, F_GAIN):
        valid = np.isfinite([records[name] for name in names]).all(axis=0)
        for name in names:
            records[name] = np.where(valid, records[name], np.nan)
    records['r'] = np.where(np.isfinite(records['d']), records['r'], np.nan)


def combine(by_seed, deleted):
    """Pool raw moments with equal mass per retained seed before taking the ratio."""
    active = np.ones((len(by_seed), 1 + DRAWS + len(deleted)), bool)
    for j, item in enumerate(deleted, 1 + DRAWS):
        if item['split'] == 'seed':
            active[SEEDS.index(item['seed']), j] = False
    joint = {}
    for name in by_seed[0]:
        if name in RATIOS:
            continue
        values = np.stack([record[name] for record in by_seed])
        use = active[:, :values.shape[1]]
        joint[name] = np.where(use, values, 0.).sum(axis=0) / use.sum(axis=0)
    denom = np.stack([record['M_U'] for record in by_seed])
    normalize(joint, ((denom > 0) | ~active).all(axis=0))
    return joint


def batch_metrics(batches, fits, weights):
    """Use exact cross-prompt inner products, including when a bootstrap changes lambda."""
    h = check_gram([b['gram'] for b in batches], 2)
    tokens = np.asarray([b['tokens'] for b in batches], dtype=float)
    uu, uv, vv = h[:, 0, 0], h[:, 0, 1], h[:, 1, 1]
    methods = {'U': 0., 'P': 1., 'P_half': .5, 'P_H': fits['P_H'], 'P_D': fits['P_D']}
    result, originals = {}, {}
    for method, coefficient in methods.items():
        lam = np.broadcast_to(coefficient, (len(weights),))[:, None]
        energy = np.maximum(0., uu + lam * (2 * uv + lam * vv))
        product = uu + lam * uv
        cos = np.clip(ratio(product, np.sqrt(uu * energy)), -1., 1.)
        for mode, scale in [('token', 14 / tokens), ('count', 14 / 64), ('raw', 1 / 8)]:
            norm = scale * np.sqrt(energy)
            # Match clip_grad_norm_ with max_norm=1 and SGD lr=0.01 before FP32 projection.
            clip = np.minimum(1., 1. / (norm + 1e-6))
            ref = np.minimum(1., 1. / (scale * np.sqrt(uu) + 1e-6))
            change = (clip-ref)**2 * uu + 2 * (clip-ref) * clip * lam * uv + (clip * lam)**2 * vv
            observed = dict(norm=norm, clipped_norm=norm * clip, step=.01 * norm * clip,
                            clipped=np.where(np.isfinite(norm), (clip < 1.).astype(float), np.nan),
                            cosine=cos, delta_step=.01 * scale * np.sqrt(np.maximum(0., change)),
                            delta_step_squared=.0001 * scale**2 * (energy * clip**2 - uu * ref**2))
            for metric, values in observed.items():
                key = f'batch_{mode}_{method}_{metric}'
                valid = np.isfinite(values)
                result[key] = ratio((weights * np.where(valid, values, 0.)).sum(-1), (weights * valid).sum(-1))
                originals[key] = as_list(values[0])
    return result, originals


def eval_metric(trace):
    outcomes = trace['outcomes']
    rewards = [item['reward'] for item in outcomes]
    reasons = [item['reason'] for item in outcomes]
    if (len(outcomes) != 8 or rewards != trace['rewards'] or any(r not in (0, 1) for r in rewards)
            or any((r == 1) != (reason == 'correct') for r, reason in zip(rewards, reasons))):
        raise ValueError('Corrupt self-evaluation group')
    errors = {reason: reasons.count(reason) / 8 for reason in ('format', 'expression', 'numbers', 'math', 'correct')}
    if sum(errors.values()) != 1:
        raise ValueError('Unknown reward outcome')
    return dict(pass1=sum(rewards)/8, any_correct=int(any(rewards)), valid=errors['math']+errors['correct'],
                truncated=sum(item['truncated'] for item in outcomes)/8,
                length=sum(len(item['tokens']) for item in outcomes)/8,
                collapse=int(len({item['token_sha256'] for item in outcomes}) == 1), **errors)


def evaluation(records, shared):
    out, rows = {}, []
    for point in POINTS:
        scores = [eval_metric(t) for t in records[point]]
        rows.extend(dict(point=point, semantic_id=t['semantic_id'], **s)
                    for t, s in zip(records[point], scores, strict=True))
        for key in scores[0]:
            out[f'eval_{point}_{key}'] = shared @ np.asarray([s[key] for s in scores])
    for a, b in [('A32', 'initial'), ('B32', 'initial'), ('B32', 'A32')]:
        for key in scores[0]:
            out[f'eval_{a}_minus_{b}_{key}'] = out[f'eval_{a}_{key}'] - out[f'eval_{b}_{key}']
    return out, rows


def detailed_metrics(cal, hold, initial, cal_weights, hold_weights):
    """Separate HT strata. Constant baselines are fitted on the first stratum only."""
    rows = cal + hold
    weights = np.column_stack((cal_weights, hold_weights)) / 2
    rewards = np.array([r['rewards'] for r in rows], float)
    energy = np.array([np.diag(r['gram']) for r in rows])
    local = np.array([r['local'] for r in rows], float)
    table = terms(rows, detailed=True)
    out = {}
    for name in ('M_L', 'D_L', 'ess_L', 'fallback_L', 'fallback_rate_L', 'M_U', 'D_U', 'M_F', 'D_F'):
        out['detail_' + name] = weights @ table[name]
    cross = energy - local
    stats = dict(F=energy, L=local, C=cross, RC=rewards * cross, RF=rewards * energy,
                 RL=rewards * local, R=rewards)
    grouped = {k: v.mean(-1) for k, v in stats.items()}
    overall = averages(grouped, weights)
    fit_set = averages({k: v[:len(cal)] for k, v in grouped.items()}, cal_weights)
    test = averages({k: v[len(cal):] for k, v in grouped.items()}, hold_weights)
    out.update({'detail_' + k: v for k, v in overall.items()})
    out['reward_weighted_cross'] = ratio(overall['RC'], overall['F'])
    out['cross_control'] = ratio(overall['C'], overall['F'])
    usable = np.ones(len(weights), bool)
    for split in (fit_set, test):
        usable &= (split['R'] > 0) & (split['R'] < 1) & (split['F'] > 0) & (split['L'] > 0)
    baselines = dict(local=ratio(fit_set['RL'], fit_set['L']), full=ratio(fit_set['RF'], fit_set['F']),
                     mean=fit_set['R'], zero=np.zeros(len(weights)))
    for name, baseline in baselines.items():
        b = np.where(usable, baseline, np.nan)
        out['b_' + name] = b
        for label in ('F', 'L'):
            out[f'cost_{label}_{name}'] = (1 - 2*b) * test['R' + label] + b*b * test[label]
    for label in ('F', 'L'):
        out[f'cost_{label}_gap'] = out[f'cost_{label}_local'] - out[f'cost_{label}_full']
    # Repeat draws only measure noise. Each row remains a single prompt.
    repeat = [r for r in rows if r.get('local2') is not None]
    if len(repeat) != 4:
        raise ValueError('Expected four repeated HT groups per seed')
    delta = np.array([r['local2'] for r in repeat]) - np.array([r['local'] for r in repeat])
    if delta.shape != (4, 8) or not np.isfinite(delta).all():
        raise ValueError('Invalid second HT draw')
    summary = dict(mean_difference=float(delta.mean()), rms_difference=float(np.sqrt((delta**2).mean())))
    out.update(drift_metrics(rows, weights))
    # Initial and corresponding A32 prompts reuse the same stratified draws.
    selected = np.r_[0:4, 8:12]
    paired = weights[:, selected]
    mass = paired.sum(axis=1, keepdims=True)
    paired = np.divide(paired, mass, out=np.zeros_like(paired), where=mass > 0)
    for stage, subset in [('initial', initial), ('matched', [rows[i] for i in selected])]:
        checks = drift_metrics(subset, paired)
        if stage == 'initial' and any(checks[f'policy_{space}_rms'][0] != 0 for space in ('parameter', 'logit')):
            raise ValueError('Initial policy drift must be zero')
        for key, values in checks.items():
            out[f'{stage}_{key}'] = np.where(mass[:, 0] > 0, values, np.nan)
        sub = terms(subset)
        for metric in ('D','M'):
            out[f'{stage}_delta_{metric}'] = np.where(mass[:, 0] > 0,
                                                        paired @ (sub[metric+'_F'] - sub[metric+'_U']), np.nan)
    return out, summary


def probability_summary(rows, weights):
    trajectories = [r['trajectories'] for r in rows]
    if any(len(group) != 8 for group in trajectories):
        raise ValueError('Incomplete probabilities')
    summary = {}
    for field in ('kl_qp', 'kl_p0p', 'tv_qp', 'max_numerical_error', 'policy_change'):
        values = np.array([[t[field] for t in group] for group in trajectories])
        summary[field] = weights @ values.mean(-1)
    for key, func in [('log_ratio', np.mean), ('mean_abs_log_ratio', lambda a: np.mean(np.abs(a)))]:
        values = np.array([[func(t['log_ratios']) for t in group] for group in trajectories])
        summary[key] = weights @ values.mean(-1)
    if not all(np.isfinite(v).all() for v in summary.values()):
        raise ValueError('Nonfinite probability summaries')
    return summary


def drift_metrics(rows, weights):
    for row in rows:
        verify_diagnostic(row)
    groups = [r['points'] for r in rows]
    if any(len(group) != sum(min(4, n) for n in row['lengths']) for row, group in zip(rows, groups)):
        raise ValueError('Missing HT positions')
    size = weights @ np.array([len(group) for group in groups])
    result = {}
    result.update(probability_summary(rows, weights))
    fields = [f'{component}_{space}' for component in ('policy', 'numerical', 'replay')
              for space in ('parameter', 'logit')]
    for field in fields + ['raw_conditional', 'raw_logit', 'centered_residual', 'centered_logit']:
        sums = np.array([sum(p[field + '_norm']**2 for p in group) for group in groups])
        result[field + '_rms'] = np.sqrt(ratio(weights @ sums, size))
    for space in ('parameter', 'logit'):
        key = space + '_inner'
        if key in groups[0][0]:
            values = np.array([sum(p[key] for p in group) for group in groups])
            mean = ratio(weights @ values, size)
            product = result[f'policy_{space}_rms'] * result[f'numerical_{space}_rms']
            result[key] = mean
            result[space + '_cosine'] = np.clip(ratio(mean, product), -1, 1)
    raw = check_gram([row['raw_gram'] for row in rows], 8)
    sc = np.array([row['gram'] for row in rows])
    joint = np.array([row['cross_gram'] for row in rows])
    if joint.shape != sc.shape or not np.isfinite(joint).all():
        raise ValueError('Missing raw / centered inner products')
    result['raw_full'] = weights @ raw.diagonal(axis1=1, axis2=2).mean(-1)
    differences = (raw + sc - 2*joint).diagonal(axis1=1, axis2=2)
    result['score_difference_energy'] = weights @ np.maximum(differences, 0.).mean(-1)
    # Increasing each uniform leave-one-out baseline by one shifts G by -mean(S).
    reward = np.asarray([r['rewards'] for r in rows], dtype=float)
    uniform = coefficients(reward, np.ones_like(reward))[0]
    shifted = (reward - (reward.sum(-1, keepdims=True)-reward)/7 - 1.)/8
    difference = shifted - uniform
    np.testing.assert_allclose(difference, -np.ones_like(uniform)/8, atol=1e-14)
    for name, h in [('raw', raw), ('sc', sc)]:
        shift_squared = inner(difference, h, difference)
        np.testing.assert_allclose(shift_squared, h.mean((-1, -2)), rtol=1e-9, atol=1e-12)
        result['shift_squared_' + name] = weights @ shift_squared
        result['mean_square_unbiased_' + name] = weights @ ((h.sum((-1,-2)) - h.trace(axis1=1, axis2=2))/56)
    return result


def identifiable(record):
    return all(record[f'policy_{space}_rms'][0] > max(record[f'numerical_{space}_rms'][0],
                                                      record[f'replay_{space}_rms'][0])
               for space in ('logit', 'parameter'))


def scalar(value):
    return float(value) if np.isfinite(value) else None


def as_list(values):
    return np.where(np.isfinite(values), values.astype(object), None).tolist()


def interval(series, simultaneous=False):
    point, draws = scalar(series[0]), series[1:1+DRAWS]
    samples = draws[np.isfinite(draws)]
    res = dict(value=point, valid=len(samples), bootstrap_sd=None, ci95=None)
    if point is not None and len(samples):
        if len(samples) > 1:
            res['bootstrap_sd'] = float(samples.std(ddof=1))
        res['ci95'] = np.quantile(samples, [.025, .975], method='linear').tolist()
        if simultaneous:
            res['ci975'] = np.quantile(samples, [.0125, .9875], method='linear').tolist()
    return res


def summarize(records, joint):
    metrics = {}
    for key, values in joint.items():
        row = interval(values, key in ('d', 'g'))
        row['seeds'] = {str(seed): interval(r[key], key in ('d', 'g')) for seed, r in zip(SEEDS, records)}
        points = np.array([r[key][0] for r in records])
        row['seed_mean'] = scalar(points.mean())
        row['seed_sd'] = scalar(points.std(ddof=1))
        metrics[key] = row
    return metrics


def valid_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def verify_ht(points, length, expected, rng_key):
    """Recreate the frozen stratified draw and the response-level HT estimate."""
    if expected is None:
        if points:
            raise ValueError('Unexpected HT sample')
        return
    bins = min(4, length)
    if len(points) != bins:
        raise ValueError('Missing HT stratum')
    if rng_key is not None:
        rng = random.Random(int(digest(rng_key)[:16], 16) & ((1 << 63) - 1))
    for j, point in enumerate(points):
        lo, hi = j * length // bins, (j + 1) * length // bins
        pos, weight, energy = point['position'], point['ht_weight'], point['local_energy']
        if (type(pos) is not int or not lo <= pos < hi or type(weight) is not int or weight != hi - lo
                or not math.isfinite(energy) or energy < 0):
            raise ValueError('Invalid HT position, weight or energy')
        if rng_key is not None and pos != rng.randrange(lo, hi):
            raise ValueError('HT position disagrees with the frozen RNG')
    if expected != math.fsum(p['ht_weight'] * p['local_energy'] for p in points):
        raise ValueError('Incorrect HT local energy')


def verify_diagnostic(row, seed=None, *, initial=False):
    """Accept a raw gram11.measure output or a worker receipt with seed binding."""
    lengths = row['lengths']
    if (len(lengths) != 8 or len(row['trajectories']) != 8 or len(row['proxy']) != 8
            or any(type(n) is not int or not 1 <= n <= 1024 for n in lengths)):
        raise ValueError('Invalid trajectory dimensions')
    if seed is not None:
        flags = row.get('truncated', [])
        if (len(flags) != 8 or any(type(t) is not bool or t and n < 1024 for n, t in zip(lengths, flags))
                or not valid_hash(row.get('trace_sha256'))):
            raise ValueError('Missing or invalid trajectory or truncation receipt')
    detailed = row['local'] is not None
    if detailed:
        sc, raw, cross = (np.asarray(row[k], dtype=float) for k in ('gram', 'raw_gram', 'cross_gram'))
        if any(x.shape != (8, 8) for x in (sc, raw, cross)):
            raise ValueError('Incomplete raw/centered joint Gram')
        check_gram(np.block([[sc, cross], [cross.T, raw]]), 16)
    elif any(row[k] is not None for k in ('raw_gram', 'cross_gram', 'local2')):
        raise ValueError('Unexpected detailed fields')
    if any(row[k] is not None and len(row[k]) != 8 for k in ('local', 'local2')):
        raise ValueError('Incorrect HT energy dimensions')
    grouped = []
    for i, trace in enumerate(row['trajectories']):
        if (trace['response'] != i or len(trace['log_ratios']) != lengths[i]
                or not np.isfinite(trace['log_ratios']).all() or trace['proxy'] != row['proxy'][i]
                or not 0 <= trace['max_numerical_error'] <= 2e-6 or not 0 <= trace['policy_change'] <= 1):
            raise ValueError('Trajectory shape, proxy or probability mismatch')
        if initial and trace['policy_change'] != 0:
            raise ValueError('Initial policy drift must be zero across the trajectory')
        for key, label, field in [('ht1', 'positions', 'local'), ('ht2', 'repeat_positions', 'local2')]:
            key_values = None if seed is None else ['v1.0', seed, key, row['semantic_id'], i]
            expected = None if row[field] is None else row[field][i]
            verify_ht(trace[label], lengths[i], expected, key_values)
        for point in trace['positions']:
            if point['response'] != i or any(not valid_hash(point.get(k + '_sha256'))
                                               for k in ('source', 'q', 'p0', 'p', 'replay')):
                raise ValueError('HT response or probability receipt mismatch')
            if any(not math.isfinite(v) or v < 0 for k, v in point.items() if k.endswith('_norm')):
                raise ValueError('Invalid conditional norm')
            if initial and (point['p_sha256'] != point['p0_sha256'] or point['policy_logit_norm'] != 0
                            or point['policy_parameter_norm'] != 0):
                raise ValueError('Initial policy drift must be zero at selected positions')
        grouped.extend(trace['positions'])
    if grouped != row['points']:
        raise ValueError('Flattened HT records disagree with trajectories')


def verify_pair(row, initial, seed):
    verify_diagnostic(initial, seed, initial=True)
    if initial['local'] is None or initial['local2'] is not None:
        raise ValueError('Unexpected initial HT sample')
    if any(row[k] != initial[k] for k in ('semantic_id', 'trace_sha256', 'rewards', 'lengths', 'truncated', 'proxy')):
        raise ValueError('Initial pairing mismatch')
    # trace_sha256 binds all four width-two raw and normalized microbatch receipts.
    # Compare the actual sampled positions independently of the overall trace.
    for a, b in zip(row['points'], initial['points'], strict=True):
        if any(a[k] != b[k] for k in ('response', 'position', 'ht_weight', 'source_sha256', 'q_sha256', 'p0_sha256')):
            raise ValueError('Initial and A32 paired probability mismatch')


def validate_data(data):
    if [s['seed'] for s in data] != list(SEEDS):
        raise ValueError('Incorrect or reordered seeds')
    n = len(data[0]['cal'])
    if n not in (24, 32):
        raise ValueError('Unregistered tier')
    training_rows(data)
    seen = set()
    eval_ids = [row['semantic_id'] for row in data[0]['eval']['initial']]
    if len(set(eval_ids)) != 32 or len(eval_ids) != 32:
        raise ValueError('Expected 32 independent self-evaluation prompts')
    for case in data:
        cal, hold = case['cal'], case['hold']
        if len(cal) != n or len(hold) != 2*n or len(case['batches']) * 8 != len(hold):
            raise ValueError('Incomplete diagnostic or batch journal')
        for split in (cal, hold):
            for i, row in enumerate(split):
                sid = row['semantic_id']
                if sid in seen or sid in eval_ids:
                    raise ValueError('Diagnostic split collision')
                seen.add(sid)
                verify_diagnostic(row, case['seed'])
                if (row.get('local') is not None) != (i < 8) or (row.get('local2') is not None) != (i < 2):
                    raise ValueError('Unexpected detailed or repeat sample')
        for row, initial in zip(cal[:4] + hold[:4], case['initial'], strict=True):
            verify_pair(row, initial, case['seed'])
        for index, batch in enumerate(case['batches']):
            if batch['tokens'] != sum(sum(row['lengths']) for row in hold[index*8:index*8+8]):
                raise ValueError('Batch token denominator mismatch')
        for point in POINTS:
            if [row['semantic_id'] for row in case['eval'][point]] != eval_ids:
                raise ValueError('Unequal paired self-evaluation IDs')
        if case['calibration'] != fit(cal):
            raise ValueError('Calibration receipt mismatch')


def influence_plan(data):
    plan = [dict(split='seed', seed=seed) for seed in SEEDS]
    for case in data:
        for split in ('cal', 'hold'):
            for i, row in enumerate(case[split]):
                plan.append(dict(split=split, seed=case['seed'], index=i, semantic_id=row['semantic_id']))
    return plan


def has_truncation(row):
    if 'truncated' in row:
        return bool(np.any(row['truncated']))
    if 'trace' in row:
        return any(t['truncated'] for t in row['trace']['outcomes'])
    if all('truncated' in t for t in row['trajectories']):
        return any(t['truncated'] for t in row['trajectories'])
    if max(row['lengths']) < 1024:
        return False
    raise ValueError('Missing EOS/truncation flag at length 1024')


def strata(hold, table):
    counts = table['correct']
    longest = np.array([max(r['lengths']) for r in hold])
    truncated = np.array([has_truncation(row) for row in hold], bool)
    masks = {'0': counts == 0, '1': counts == 1, '2-6': (counts >= 2) & (counts <= 6),
             '7': counts == 7, '8': counts == 8, 'longest': longest == longest.max(), 'truncated': truncated}
    out = {}
    for name, mask in masks.items():
        d = (table['D_F'] - table['D_U'])[mask].sum() / len(hold)
        g = (table['M_F'] - table['M_U'])[mask].sum() / len(hold)
        out[name] = dict(count=int(mask.sum()), delta_D=float(d), delta_M=float(g), delta_peer=float(g-d),
                         share_base=float(table['M_U'][mask].sum() / len(hold)))
    return out


def seed_statistics(case, shared_eval, deleted):
    seed, cal, hold = case['seed'], case['cal'], case['hold']
    cal_table, held_table = terms(cal), terms(hold)
    rewards = np.array([r['rewards'] for r in hold], float)
    held_table.update(k4(rewards, np.array([r['gram'] for r in hold])))
    index_hashes = {}
    fit_w = weights_for(seed, 'cal', len(cal), index_hashes, deleted)
    held_w = weights_for(seed, 'hold', len(hold), index_hashes, deleted)
    cal_avg = averages(cal_table, fit_w)
    result = contrasts(cal_avg, averages(held_table, held_w))
    for method in ('F', 'P', 'T'):
        result['cal_fallback_rate_' + method] = cal_avg['fallback_rate_' + method]
    for metric in ('D', 'M'):
        result['cal_delta_' + metric] = cal_avg[metric + '_F'] - cal_avg[metric + '_U']
    result['cal_M_U'] = cal_avg['M_U']
    normalize(result, result['M_U'] > 0)
    detailed, repeat = detailed_metrics(cal[:8], hold[:8], case['initial'],
                                        weights_for(seed, 'detail_cal', 8, index_hashes),
                                        weights_for(seed, 'detail_hold', 8, index_hashes))
    result.update(detailed)
    result.update({'hold_' + k: v for k, v in probability_summary(hold, held_w[:1+DRAWS]).items()})
    result.update({'cal_' + k: v for k, v in probability_summary(cal, fit_w[:1+DRAWS]).items()})
    eval_stats, eval_rows = evaluation(case['eval'], shared_eval)
    result.update(eval_stats)
    bweights = weights_for(seed, 'batch', len(case['batches']), index_hashes)
    # H5 explicitly uses the frozen zero fallback. H4 still counts only identifiable fits.
    fits = {k: result['lambda_' + k][:1+DRAWS] for k in ('P_H', 'P_D')}
    batch_stats, original = batch_metrics(case['batches'], fits, bweights)
    result.update(batch_stats)
    all_rows = cal + hold
    # F requires one full SC score per response. P uses the already sampled rows.
    # These are operation counts, not additive wall times for the joint diagnostic.
    cost = dict(F_sequence_vjps=8*len(all_rows), P_sequence_vjps=0,
                P_probability_rows=sum(sum(row['lengths']) for row in all_rows),
                joint_gram_s=sum(row['gram_s'] for row in all_rows))
    nonzero = {arm: sum(u.get('update', u)['arms'][arm]['delta_l2'] > 0 for u in case['updates'])
               for arm in ('A', 'B')}
    info = dict(seed=seed, costs=cost, nonzero_updates=nonzero,
                mixed_cal=case['calibration']['mixed'], mixed_hold=int(np.sum(np.ptp(rewards, -1) > 0)),
                distinguishable=identifiable(result), index_hashes=index_hashes, ht_repeat=repeat,
                strata=strata(hold, held_table), batch=original, self_eval=eval_rows)
    return result, info


def decision(metrics, details, deleted, error_bounds=None):
    # Default to the pre-registered F-U validation limit in units of M_U.
    # Optional measured per-contrast bounds must use those same units.
    errors = dict(d=.005, g=.005)
    if error_bounds is not None:
        for k, error in error_bounds.items():
            if k not in ('d', 'g', *GAIN) or not math.isfinite(error) or error < 0:
                raise ValueError('Invalid relative numerical error bound')
            if k in ('d', 'g') and error > .005:
                raise ValueError('F-U numerical gate failed')
            errors[k] = error
    unresolved = [k for k, error in errors.items() if metrics[k]['value'] is not None
                  and abs(metrics[k]['value']) <= error]
    training_ok = all(min(d['nonzero_updates'].values()) > 0 for d in details)
    primary = training_ok and all(d['mixed_hold'] >= 8 for d in details)
    secondary = all(d['mixed_cal'] >= 4 for d in details)
    # A narrow interval near zero can rule out a practical effect even if the
    # sign of the point estimate is indistinguishable from numerical error.
    h3_interval = primary and all(metrics[k]['valid'] >= MIN_DRAWS and metrics[k]['value'] is not None
                                  for k in ('d', 'g'))
    h4_interval = primary and secondary and all(metrics[k]['valid'] >= MIN_DRAWS and metrics[k]['value'] is not None
                                                for k in GAIN)
    h3 = h3_interval and not any(k in unresolved for k in ('d', 'g'))
    h4 = h4_interval and not any(k in unresolved for k in GAIN)
    tim = training_ok and sum(d['distinguishable'] for d in details) >= 2
    stable3 = all(z['d'] is not None and z['d'] < 0 and z['g'] is not None and z['g'] > 0 for z in deleted)
    stable4 = all(z[k] is not None and z[k] > 0 for z in deleted for k in GAIN)
    reverse_votes, method_votes = 0, 0
    for seed in map(str, SEEDS):
        d, g, effect = (metrics[k]['seeds'][seed]['value'] for k in ('d', 'g', 'gain_U'))
        reverse_votes += int(d is not None and g is not None and d < 0 < g)
        method_votes += int(effect is not None and effect > 0)
    reverse = h3 and metrics['d']['value'] < 0 < metrics['g']['value']
    strong = reverse and metrics['d']['ci975'][1] < 0 < metrics['g']['ci975'][0]
    practical = reverse and metrics['g']['value'] >= .05 and reverse_votes >= 2 and stable3
    method = (h4 and metrics['gain_U']['value'] >= .05 and stable4 and method_votes >= 2
              and all(metrics[k]['value'] > 0 for k in GAIN[1:]))
    small = (h3_interval and h4_interval and metrics['g']['ci975'][1] < .05
             and metrics['gain_U']['ci95'][1] < .05)
    h2 = metrics['cost_F_gap']['value']
    return dict(training_signal=training_ok, relative_error=errors, noise_limited=unresolved,
                H1='distinguishable' if tim else 'unresolved',
                H2='unresolved' if h2 is None else 'exploratory',
                H3='unresolved' if not h3 else ('screened' if practical else 'criteria_unmet'),
                H4='unresolved' if not h4 else ('screened' if method else 'criteria_unmet'),
                H5='descriptive', reversal=reverse, strong_intervals=strong, reversal_seeds=reverse_votes,
                improved_seeds=method_votes, stable_h3_direction=stable3, stable_h4_direction=stable4,
                h3_interval_eligible=h3_interval, h4_interval_eligible=h4_interval,
                both_upper_bounds_below_threshold=small)


def analyze(data, *, error_bounds=None):
    """All summaries, per-draw estimates and predeclared sensitivity checks."""
    validate_data(data)
    deleted = influence_plan(data)
    indices = {}
    shared = weights_for(SEEDS[0], 'eval_shared', 32, indices)
    stats, details = zip(*(seed_statistics(s, shared, deleted) for s in data))
    joint = combine(stats, deleted)
    metrics = summarize(stats, joint)
    for i, item in enumerate(deleted, 1+DRAWS):
        item.update({key: scalar(joint[key][i]) for key in ('d', 'g', 'r', *GAIN)})
    verdict = decision(metrics, details, deleted, error_bounds)
    draws = {name: as_list(col[1:1+DRAWS]) for name, col in joint.items()}
    seed_draws = {str(seed): {name: as_list(col[1:1+DRAWS]) for name, col in raw.items()}
                  for seed, raw in zip(SEEDS, stats)}
    return dict(metrics=metrics, verdict=verdict, seeds=list(details), deleted=deleted,
                bootstrap=dict(draws=DRAWS, index_dtype='row-major uint32 little endian', shared=indices,
                               seeds=seed_draws, pooled=draws))


def number(x):
    return 'NA' if x is None else f'{x:.5g}'


def chart(path, title, subtitle, rows):
    """Horizontal point/interval plot. Missing estimates are labelled explicitly."""
    height = 126 + 32 * len(rows)
    values = [0.] + [x for _, v, ci in rows for x in [v, *(ci or [])] if x is not None]
    lo, hi = min(values), max(values)
    span = hi-lo if hi != lo else 1.
    lo -= span * .07
    hi += span * .07

    def x(value):
        return 240 + 500 * (value-lo) / (hi-lo)

    def label(left, y, text, color='#1b3445', size=14, align='start'):
        return (f'<text x="{left}" y="{y}" text-anchor="{align}" fill="{color}" '
                f'font-size="{size}">{escape(text)}</text>')

    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 {height}" '
           f'width="900" height="{height}" font-family="Arial, sans-serif">',
           '<rect width="100%" height="100%" fill="white"/>', label(22, 33, title, size=21),
           label(22, 57, subtitle, '#466776')]
    for i in range(5):
        value = lo + (hi-lo)*i/4
        axis = x(value)
        svg.append(f'<path stroke="#dce5e8" d="M{axis} 74 V{height-38}"/>')
        svg.append(label(axis, height-14, number(value), size=12, align='middle'))
    svg.append(f'<path stroke="#354d60" d="M{x(0.)} 74 V{height-38}"/>')
    for i, (name, value, ci) in enumerate(rows):
        y = 90 + 32*i
        svg.append(label(22, y+5, name))
        svg.append(label(860, y+5, number(value), align='end'))
        if value is None:
            continue
        color = '#117565' if value >= 0 else '#b54824'
        if ci:
            svg.append(f'<path stroke="{color}" stroke-width="3" d="M{x(ci[0])} {y} H{x(ci[1])}"/>')
        svg.append(f'<circle cx="{x(value)}" cy="{y}" r="5" fill="{color}"/>')
    with path.open('x', encoding='utf-8') as stream:
        stream.write('\n'.join(svg + ['</svg>']))


def csv_file(path, rows):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, obj):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(obj, stream, allow_nan=False, ensure_ascii=False, separators=(',', ':'))
        stream.write('\n')


def training_rows(data):
    rows = []
    if [s.get('seed') for s in data] != list(SEEDS):
        raise ValueError('Expected all three ordered training seeds')
    for case in data:
        if len(case.get('updates', [])) != 32:
            raise ValueError('Incomplete A/B training receipts')
        for step, entry in enumerate(case['updates'], 1):
            item = entry.get('update', entry)
            if (item.get('seed') != case['seed'] or type(item.get('step')) is not int or item['step'] != step
                    or set(item.get('arms', {})) != {'A', 'B'}):
                raise ValueError('Training receipt identity mismatch')
            if (not 64 <= item['valid_tokens'] <= 64*1024 or not 0 <= item['mixed_groups'] <= 8
                    or not 0 <= item['positive_rate'] <= 1 or not 0 <= item['collapse_rate'] <= 1
                    or not math.isfinite(item['compute_s']) or item['compute_s'] < 0):
                raise ValueError('Invalid training summary')
            for arm, value in item['arms'].items():
                norm = value['norm']
                if (not math.isfinite(norm) or norm < 0 or not math.isfinite(value['delta_l2'])
                        or value['delta_l2'] < 0 or not 0 <= value['bf16_changes'] <= 596049920
                        or value['valid_tokens'] != item['valid_tokens']):
                    raise ValueError('Invalid SGD receipt')
                scale = min(1., 1. / (norm + 1e-6))
                if value['clipped'] != (scale < 1.) or value['post_clip_norm'] != norm * scale:
                    raise ValueError('Incorrect SGD clipping receipt')
                if bool(item['mixed_groups']) != bool(norm) or bool(norm) != bool(value['delta_l2']):
                    raise ValueError('SGD update does not match reward variation')
                rows.append(dict(seed=case['seed'], step=item['step'], arm=arm,
                                 valid_tokens=item['valid_tokens'], reward=item['positive_rate'],
                                 collapse=item['collapse_rate'], mixed=item['mixed_groups'],
                                 norm=value['norm'], clipped=value['clipped'],
                                 post_clip_norm=value['post_clip_norm'], delta_l2=value['delta_l2'],
                                 bf16_changes=value['bf16_changes'], compute_s=item['compute_s']))
    return rows


def report_markdown(data, result):
    metrics = result['metrics']
    verdict = result['verdict']
    lines = ['# EXP-002 v1.1 · 三种子配对梯度诊断', '',
             f'每种子 {len(data[0]["cal"])} 道校准题、{len(data[0]["hold"])} 道留出题。'
             '主比较使用同一 A32 权重、同一批八条回答和完整参数内积。区间条件于这三条训练轨迹。', '',
             '## 预注册筛选', '', '| 假说 | 结果 | 判读 |', '|---|---|---|']
    descriptions = dict(H1='概率与参数空间同时可辨的种子数 ' + str(sum(s['distinguishable'] for s in result['seeds'])),
                        H2='局部常数基线相对完整常数基线的留出代价 ' + number(metrics['cost_F_gap']['value']),
                        H3=f"种子反转 {verdict['reversal_seeds']}/3，删题删种子方向稳定 {verdict['stable_h3_direction']}，"
                           f"联合区间方向成立 {verdict['strong_intervals']}",
                        H4=f"相对 U 改善 {verdict['improved_seeds']}/3，五个对照的方向稳定 {verdict['stable_h4_direction']}",
                        H5='按八题批合成裁剪与归一化，实际 FP32 变化以 A/B 训练收据为准。')
    for claim, explanation in descriptions.items():
        lines.append(f'| {claim} | {verdict[claim]} | {explanation} |')
    lines += ['', '## 效应与区间', '',
              'd、g、r 及 gain 采用跨种子等权原始矩的比值。分母是均匀留一整组二阶矩。'
              '相同目标和独立采样成立时，g 的分子才解释为整组方差差。gain 为对照减去 P 的完整校准。', '',
              '| 统计量 | 跨种子估计 | 逐种子平均 ± 样本标准差 | 区间 | 有效重抽 |',
              '|---|---:|---:|---:|---:|']
    for key in ('d', 'g', 'r', 'M_U', 'delta_D', 'delta_M', 'delta_peer', *GAIN,
                'reward_weighted_cross', 'cross_control', 'b_full', 'b_local', 'cost_F_gap',
                'lambda_P_H', 'lambda_P_D', 'lambda_F_H', 'lambda_F_D',
                'policy_logit_rms', 'policy_parameter_rms', 'raw_conditional_rms', 'centered_residual_rms',
                'hold_kl_qp', 'hold_tv_qp', 'hold_log_ratio', 'hold_mean_abs_log_ratio',
                'batch_token_P_H_cosine', 'batch_token_P_H_delta_step_squared',
                'eval_initial_pass1', 'eval_A32_pass1', 'eval_B32_pass1', 'eval_B32_minus_A32_pass1'):
        row = metrics[key]
        ci = row.get('ci975', row['ci95'])
        text = 'NA' if ci is None else ' – '.join(map(number, ci))
        lines.append(f"| {key} | {number(row['value'])} | {number(row['seed_mean'])} ± {number(row['seed_sd'])} "
                     f"| {text} | {row['valid']} / {DRAWS} |")
    lines += ['', 'd 与 g 各取双侧 97.5% 边际区间，其余各取 95%。所有重抽都保留配对，校准随重抽重新拟合。', '',
              '## 局部与完整代价、抽样噪声及计算开销', '',
              'H2 的 0.05 仅是奖励加权跨 token 项的参考量级。不同常数基线采用相同详细留出题。', '',
              '| 校准常数 | 局部代价 | 完整代价 |', '|---|---:|---:|']
    for name in ('local', 'full', 'mean', 'zero'):
        lines.append(f"| {name} | {number(metrics['cost_L_'+name]['value'])} | {number(metrics['cost_F_'+name]['value'])} |")
    lines += ['', '| 种子 | HT2−HT1 均差 | HT2−HT1 RMS | F 逐回答全参 VJP 数 | P 额外 VJP 数 | P 概率行数 | 共同 Gram 秒 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for item in result['seeds']:
        ht, cost = item['ht_repeat'], item['costs']
        lines.append(f"| {item['seed']} | {number(ht['mean_difference'])} | {number(ht['rms_difference'])} | "
                     f"{cost['F_sequence_vjps']} | {cost['P_sequence_vjps']} | {cost['P_probability_rows']} | "
                     f"{number(cost['joint_gram_s'])} |")
    lines += ['', '计数覆盖 A32 校准及留出。F 使用逐回答全参数反向，P 使用既有采样概率。'
              '整组校准需要完整内积，两种权重共用的计时包含归约和批向量合成。', '',
              '留出区回退率按所有回答的基线次数计算。' + '，'.join(
                  f"{w} {number(metrics['fallback_rate_'+w]['value'])}" for w in ('F','P','T')) + '。', '',
              '![主效应](figures/primary.svg)', '', '![贡献](figures/strata.svg)', '',
              '![校准](figures/calibration.svg)', '', '![计算开销](figures/cost.svg)', '',
              '## 决策边界', '']
    limits = '，'.join(f'{k} {number(v)}' for k, v in verdict['relative_error'].items())
    lines += [f"双臂有效训练信号 {verdict['training_signal']}。误差可解释的效应 "
              + ('、'.join(verdict['noise_limited']) or '无') + '。', '',
              f'误差上界以均匀留一参考二阶矩为分母，{limits}。', '',
              f"H3 区间判定资格 {verdict['h3_interval_eligible']}，H4 区间判定资格 {verdict['h4_interval_eligible']}。", '']
    if verdict['both_upper_bounds_below_threshold']:
        lines.append('g 的 97.5% 区间与相对 U 收益的 95% 区间上界均低于 0.05。'
                     '即使方向未决，仍建议暂停这两条路线。H2 另行判读。')
    elif verdict['H3'] == 'screened':
        lines.append('建议独立审查后考虑 1.7B 机制复核。候选训练需结合 H4、裁剪影响和实际开销由研究者决定。')
    elif verdict['H3'] == 'unresolved':
        lines.append('主检验精度或样本充分性未满足，保留未决。')
    else:
        lines.append('主反转筛选条件未满足，其他机制和方法的证据单列。')
    actual = training_rows(data)
    if actual:
        lines += ['', '## 实际 SGD 收据', '',
                  '| 种子 | 训练臂 | 非零更新次数 | 平均梯度范数 | 平均真实位移 L2 | 裁剪率 |',
                  '|---|---|---:|---:|---:|---:|']
        for seed in SEEDS:
            for arm in ('A', 'B'):
                sub = [r for r in actual if r['seed'] == seed and r['arm'] == arm]
                count = sum(r['delta_l2'] > 0 for r in sub)
                values = ' | '.join(number(np.mean([r[k] for r in sub]))
                                    for k in ('norm', 'delta_l2', 'clipped'))
                lines.append(f'| {seed} | {arm} | {count} | {values} |')
    lines += ['', '本轮测量目标为固定行为分布下的协方差。策略失配归因、独立学习收益和跨规模推广均需进一步证据。'
              '原始收据、完整参数梯度数值门禁及结果仍须独立审查。']
    return '\n'.join(lines) + '\n'


def write_report(data, result, folder):
    """Write a fresh attempt. The caller publishes its manifest only after success."""
    folder = Path(folder)
    logs, figures = folder / 'logs', folder / 'figures'
    logs.mkdir(parents=True, exist_ok=True)
    figures.mkdir(exist_ok=True)
    metrics = result['metrics']
    save_json(logs / 'bootstrap.json', result['bootstrap'])
    save_json(logs / 'statistics.json', {k: v for k, v in result.items() if k != 'bootstrap'})
    save_json(logs / 'calibration.json', {str(case['seed']): case['calibration'] for case in data})
    save_json(logs / 'influence.json', result['deleted'])
    eval_rows = [dict(seed=s['seed'], **row) for s in result['seeds'] for row in s['self_eval']]
    csv_file(logs / 'self_eval.csv', eval_rows)
    updates = training_rows(data)
    csv_file(logs / 'updates.csv', updates)
    rows = []
    for key, entry in metrics.items():
        for group, row in [('pooled', entry), *entry['seeds'].items()]:
            lower, upper = row['ci95'] or [None, None]
            lo, hi = row.get('ci975') or [None, None]
            rows.append(dict(metric=key, group=group, estimate=row['value'], seed_mean=row.get('seed_mean'),
                             seed_sd=row.get('seed_sd'), bootstrap_sd=row['bootstrap_sd'], valid=row['valid'],
                             ci95_low=lower, ci95_high=upper, ci975_low=lo, ci975_high=hi))
    csv_file(folder / 'metrics.csv', rows)
    primary = []
    for label in ('d', 'g', 'r'):
        for name, row in [*metrics[label]['seeds'].items(), ('Pooled', metrics[label])]:
            primary.append((f'{label}   {name}', row['value'], row.get('ci975', row['ci95'])))
    chart(figures/'primary.svg', 'A32 paired effects', 'F minus U, scaled by M(U). Marginal intervals 97.5% for d and g, 95% for r.', primary)
    counts = []
    for name in ('0', '1', '2-6', '7', '8'):
        parts = [s['strata'][name] for s in result['seeds']]
        label = f"{name} correct, n={sum(p['count'] for p in parts)}"
        counts.append((label, sum(p['delta_peer'] for p in parts) / len(parts), None))
    chart(figures/'strata.svg', 'Cross-response contribution', 'F minus U in M - D, raw units. Each point includes its stratum frequency.', counts)
    chart(figures/'calibration.svg', 'Calibrated proxy on held-out prompts', 'Control minus P(H), scaled by M(U). Paired 95% intervals.',
          [(key, metrics[key]['value'], metrics[key]['ci95']) for key in GAIN])
    costs = []
    for s in data:
        for key in ('gram_s', 'repeat_s'):
            costs.append((f"{s['seed']}  {key}", sum(r[key] for r in s['cal']+s['hold']+s['initial']), None))
    chart(figures/'cost.svg', 'Diagnostic costs by seed', 'Seconds per seed. Block aggregation and extra HT draws only. Concurrent lanes overlap.', costs)
    with (folder/'report.md').open('x', encoding='utf-8') as stream:
        stream.write(report_markdown(data, result))
