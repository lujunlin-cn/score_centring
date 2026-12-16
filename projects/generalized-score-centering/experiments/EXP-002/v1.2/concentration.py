"""Lower bounds on probability concentration from the existing Score Centering receipts.

Only the emitted-action log ratio and the sum of squared logit residuals enter
the calculation. A threshold bound is an integer knapsack with unit rewards.
The continuous bound uses a feasible Lagrange multiplier, with no solver error
subtracted from a claimed optimum.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from check_geometry import ARCHIVE, SEEDS, digest, group_coefficients, rows_from_git


HERE = Path(__file__).resolve().parent
VOCAB = 151936
THRESHOLDS = np.array([.01, .05, .1, .25, .5, .75, .9])
LOG_ALLOWANCE = 1e-8
NORM_ALLOWANCE_PER_TOKEN = 1e-8


def summarize_response(record):
    # Simultaneously lower bound p(y)/q(y) and upper bound q(y).
    log_ratio = np.array(record["log_ratios"])
    assert np.isfinite(log_ratio).all()
    size = len(log_ratio)
    ratio_low = np.exp(-log_ratio - LOG_ALLOWANCE)
    cap = np.minimum(1., 1. / ratio_low)
    squared_min = (1 - cap)**2
    budget = (record["proxy"] + NORM_ALLOWANCE_PER_TOKEN * size) * (1 - 1 / VOCAB)
    slack = budget - squared_min.sum()
    assert slack >= 0
    records = {}
    for name, ratio in (("p", ratio_low), ("q", np.ones(size))):
        small_cap = np.minimum(cap[:, None], THRESHOLDS / ratio[:, None])
        increments = (1. - small_cap)**2 - squared_min[:, None]
        cumulative = np.cumsum(np.sort(increments, axis=0), axis=0)
        paid = np.count_nonzero(cumulative <= slack + 1e-9, axis=0)
        weights = ratio**2
        # Minimize sum (ratio*x)^2 subject to sum (1-x)^2 <= budget
        # and 0 <= x <= cap. Every nonnegative dual multiplier gives a
        # valid lower bound, even far from the optimal multiplier.
        low, high = 0., 1.
        if budget < size:
            while ((1 - np.minimum(cap, high / (high + weights)))**2).sum() > budget:
                high *= 2
                if high > 2**200:
                    break
            for _ in range(46):
                trial = (low + high) / 2
                x = np.minimum(cap, trial / (trial + weights))
                if ((1 - x)**2).sum() > budget:
                    low = trial
                else:
                    high = trial
        lam = low
        minimizer = np.minimum(cap, lam / (lam + weights))
        score = (weights * minimizer**2).sum()
        penalty = ((1 - minimizer)**2).sum() - budget
        bound = max(0., score + lam * penalty - 1e-9 * (1 + lam) * size)
        assert bound <= size
        records[name] = np.concatenate(([bound], size - paid))
    return records


def gather(entries):
    totals = {}
    for seed in SEEDS:
        data = rows_from_git(seed, entries)
        for label in ("cal", "hold"):
            for (split, _), row in data.items():
                if split != label:
                    continue
                for weight, record in zip(group_coefficients(row), row["trajectories"], strict=True):
                    if weight == 0:
                        continue
                    bounds = summarize_response(record)
                    for grouping in (str(seed), "pooled"):
                        for mode, factor in (("active", 1.), ("abs", abs(weight)), ("squared", weight**2)):
                            cell = totals.setdefault((label, grouping, mode), np.zeros((2, 2 + len(THRESHOLDS))))
                            cell[:, 0] += factor * len(record["log_ratios"])
                            for i, distribution in enumerate(("p", "q")):
                                cell[i, 1:] += factor * bounds[distribution]
    return totals


def readout():
    raw = (ARCHIVE / "hashes.json").read_bytes()
    manifest_hash = digest(raw)
    prior = json.loads((HERE / "weighted_tv.json").read_bytes())
    assert manifest_hash == prior["source_manifest"]
    entries = {row["path"]: row["sha256"] for row in json.loads(raw)["files"]}
    result = {"manifest": manifest_hash, "scope": "emitted actions, positive weight visits only",
              "thresholds": THRESHOLDS.tolist(), "allowance_log_ratio": LOG_ALLOWANCE,
              "allowance_proxy_per_position": NORM_ALLOWANCE_PER_TOKEN, "splits": {}}
    for (label, group, mode), cell in gather(entries).items():
        check = prior["summaries"][label][group]
        if mode != "abs":
            key = "weight_sum" if mode == "squared" else "active_tokens"
            np.testing.assert_allclose(cell[:, 0], check[key], rtol=1e-12)
        view = result["splits"].setdefault(label, {}).setdefault(group, {})
        summaries = {}
        for law, data in zip(("p", "q"), cell, strict=True):
            mass, square, *above = data
            assert mass > 0 and 0 <= square <= mass
            assert sorted(above, reverse=True) == above
            summaries[law] = {
                "mass": round(mass, 9),
                "mean_sum_prob_squared_lower": math.floor(1e7 * square / mass) / 1e7,
                "fraction_max_strictly_above_lower": [math.floor(1e7 * x / mass) / 1e7 for x in above],
            }
            if mode == "active":
                summaries[law]["guaranteed_counts"] = list(map(int, above))
        view[mode] = summaries
    return result


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Enable Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = readout()
    if args.check:
        assert json.loads(HERE.joinpath("concentration.json").read_bytes()) == result
    print(json.dumps(result, indent=2, allow_nan=False))
