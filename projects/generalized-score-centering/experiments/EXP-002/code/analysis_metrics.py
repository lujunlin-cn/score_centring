"""Prompt-cluster estimates for the local and full gradient objectives."""
import math
import random
from statistics import mean, stdev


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
        values = sorted(samples[name])
        results[name] = {"value": value, "valid_resamples": len(values),
                         "sample_sd": stdev(values) if len(values) > 1 else None,
                         "ci95": [percentile(values, .025), percentile(values, .975)] if values else None}
    return {"status": "exploratory" if "baseline_local" in point else "no_reward_variation_or_degenerate_energy",
            "metrics": results}
