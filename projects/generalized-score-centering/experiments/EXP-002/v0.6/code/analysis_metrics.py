"""Prompt-cluster estimates for the local and full gradient objectives."""
import math
import random
from statistics import mean, stdev

import numpy as np


BASELINE_KEYS = [f'{metric}_{name}' for name in ('local', 'full', 'reward_mean')
                 for metric in ('baseline', 'local_objective', 'full_variance')]
BASELINE_KEYS.extend(['variance_gap_absolute', 'variance_gap_relative', 'baseline_difference'])


def population_cross(rows):
    total_energy = sum(row["full_energy"] for row in rows)
    if total_energy == 0:
        return None
    return sum(row["reward"] * row["cross_energy_ht"] for row in rows) / total_energy


def estimate(calibration, evaluation, gram, calibration_indices, evaluation_indices):
    cal = [row for group in calibration_indices for row in calibration[group]]
    held_out = [row for group in evaluation_indices for row in evaluation[group]]
    local_total = sum(row["local_energy_ht"] for row in cal)
    full_total = sum(row["full_energy"] for row in cal)
    identifiable = len({row["reward"] for row in cal}) > 1 and min(local_total, full_total) > 0
    results = {"reward_weighted_cross": population_cross(cal + held_out)}
    if not identifiable or len({row["reward"] for row in held_out}) < 2:
        results.update(dict.fromkeys(BASELINE_KEYS))
        return results
    baselines = {
        "local": sum(row["reward"] * row["local_energy_ht"] for row in cal) / local_total,
        "full": sum(row["reward"] * row["full_energy"] for row in cal) / full_total,
        "reward_mean": mean(row["reward"] for row in cal),
    }
    mean_square = math.fsum(gram[i][j] for i in evaluation_indices for j in evaluation_indices) / len(held_out) ** 2
    for name, baseline in baselines.items():
        results[f"baseline_{name}"] = baseline
        results[f"local_objective_{name}"] = mean(
            (row["reward"] - baseline) ** 2 * row["local_energy_ht"] for row in held_out
        )
        results[f"full_variance_{name}"] = mean(
            (row["reward"] - baseline) ** 2 * row["full_energy"] for row in held_out
        ) - mean_square
    absolute = results["full_variance_local"] - results["full_variance_full"]
    denominator = results["full_variance_full"]
    results["variance_gap_absolute"] = absolute
    results["variance_gap_relative"] = absolute / denominator if denominator > 0 else None
    results["baseline_difference"] = baselines["full"] - baselines["local"]
    return results


def percentile(sorted_values, quantile):
    position = (len(sorted_values) - 1) * quantile
    lower, upper = math.floor(position), math.ceil(position)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (position - lower)


def interval(value, samples, reason=None):
    samples = sorted(x for x in samples if x is not None)
    defined = value is not None
    return dict(value=value, valid_resamples=len(samples), reason=None if defined else reason,
                sample_sd=stdev(samples) if defined and len(samples) > 1 else None,
                ci95=[percentile(samples, p) for p in (.025, .975)] if defined and samples else None)


def missing_reason(point, key):
    if key == 'reward_weighted_cross':
        return 'zero_full_energy'
    if point['baseline_local'] is None:
        return 'no_reward_variation_or_degenerate_energy'
    return 'nonpositive_held_out_denominator'


def clustered(groups, values, seed, collapse):
    """Resample prompt clusters. Reuse each draw for all paired conditions."""
    local = sum('positions' in g['metrics'][0] for g in groups)
    full = ('full_energy', 'raw_full_energy', 'paired_energy_delta', 'logit_local_energy', 'tv_qp', 'kl_qp', 'kl_p0p', 'mean_abs_log_ratio',
            'raw_logit_mean_norm', 'centered_logit_residual', 'reward', 'response_tokens',
            'max_numerical_error', 'policy_change')
    sites = ('replay_logit_norm', 'replay_parameter_norm', 'numerical_logit_norm', 'policy_logit_norm', 'numerical_parameter_norm',
             'policy_parameter_norm', 'parameter_inner', 'raw_conditional_norm',
             'centered_residual_norm', 'raw_logit_norm', 'centered_logit_norm')
    series = {'accuracy': [[x] for x in values], 'collapse_rate': [[x] for x in collapse]}
    for key in full:
        series[key] = [[r[key] for r in g['metrics']] for g in groups]
    series['log_ratio'] = [[mean(r['log_ratios']) for r in g['metrics']] for g in groups]
    for key in sites:
        series[key] = [[p[key] for r in g['metrics'] for p in r['positions']] for g in groups[:local]]
    for key in ('local_energy_ht', 'cross_energy_ht'):
        series[key] = [[r[key] for r in g['metrics']] for g in groups[:local]]
    series['reward_cross'] = [[r['reward']*r['cross_energy_ht'] for r in g['metrics']] for g in groups[:local]]
    draws = {}
    for count in (len(values), len(groups), local):
        rng = random.Random(seed)
        strata = [range(count)]
        if count == local:
            strata = [range(local//2), range(local//2, local)]
        draws[count] = np.array([[i for part in strata for i in rng.choices(part, k=len(part))]
                                 for _ in range(1000)])
    results = {}
    for key, observations in series.items():
        indices = draws[len(observations)]
        totals = np.array([math.fsum(row) for row in observations])
        sizes = np.array([len(row) for row in observations])
        samples = totals[indices].sum(1) / sizes[indices].sum(1)
        results[key] = (float(totals.sum()/sizes.sum()), samples, len(observations) == local)
    return results


def summarize(calibration, evaluation, gram, seed):
    cal_ids, eval_ids = range(len(calibration)), range(len(evaluation))
    point = estimate(calibration, evaluation, gram, cal_ids, eval_ids)
    randomizer = random.Random(seed)
    samples = {name: [] for name in point}
    for _ in range(1000):
        resampled = estimate(calibration, evaluation, gram,
                             randomizer.choices(cal_ids, k=len(cal_ids)),
                             randomizer.choices(eval_ids, k=len(eval_ids)))
        for name, series in samples.items():
            value = resampled.get(name)
            if value is not None:
                series.append(value)
    results = {}
    for name, value in point.items():
        results[name] = interval(value, samples[name], missing_reason(point, name))
        results[name]['exploratory'] = True
    return {"status": "exploratory" if point['baseline_local'] is not None else "no_reward_variation_or_degenerate_energy",
            "metrics": results}
