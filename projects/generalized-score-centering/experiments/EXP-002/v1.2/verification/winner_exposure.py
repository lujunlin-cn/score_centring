"""Descriptive communication check from sealed heads, without any model or gradient proxy."""
import json
from fractions import Fraction as F

import numpy as np
from scipy.special import betainc

from scale_budget import tail_rows
from winner_bit import marginal


def marker_variance(n, probabilities):
    """Per-coordinate count variance under the analytic interpolation rule."""
    z = n*probabilities
    ordinary = z*(1-probabilities)
    active = z >= 8
    if not active.any():
        return ordinary, np.zeros_like(active)
    values = z[active]
    low = np.floor(values/4)
    high = np.ceil((values+2)/4)
    q = probabilities[active]
    lower = 4*low*betainc(low, n-low+1, q)
    upper = 4*high*betainc(high, n-high+1, q)
    if np.any(lower > values) or np.any(upper <= values):
        raise ValueError("Bad survival probabilities")
    mix = (values-lower)/(upper-lower)
    candidate = (1-mix)*4*low*lower + mix*4*high*upper - values**2
    if candidate.min() < -1e-9 or candidate.max() > 26:
        raise ValueError("Variance out of bounds")
    variance = ordinary.copy()
    variance[active] = np.maximum(0, np.minimum(candidate, ordinary[active]))
    return variance, variance < ordinary


def rates(head, factors, budget):
    """Sums average over the independently randomized assignment of leftover draws."""
    rows = len(head)
    total_calls = 8*budget*rows//19
    base, leftovers = divmod(total_calls, rows)
    if (base+1)*head[:, -1].max() >= 8:
        raise ValueError("Unseen coordinates might use marker mode")
    f = leftovers/rows
    weights = factors**2
    results = np.zeros(10)
    for n, p in ((base, 1-f), (base+1, f)):
        if p == 0:
            continue
        variance, mode = marker_variance(n, head)
        eligible = n*head >= 8
        selected_mass = (head*mode).sum(axis=1)
        row_active = mode.any(axis=1)
        ordinary = n*head*(1-head)
        results += p*np.array([
            n*rows, eligible.any(axis=1).sum(), row_active.sum(),
            mode.sum(), selected_mass.sum(), weights@row_active,
            weights@selected_mass, ordinary.sum()/n**2, variance.sum()/n**2,
            ((ordinary-variance)/n**2).sum(axis=1)@weights,
        ])
    return results


def summary(groups, budget):
    totals = sum(rates(head, weights, budget) for head, weights in groups)
    calls, eligible, active, coordinates, mass, active_w, mass_w, base, new, reduction = totals
    size = sum(len(head) for head, _ in groups)
    weight = sum(weights@weights for _, weights in groups)
    return dict(bytes_per_position=budget, calls=round(calls), calls_per_position=calls/size,
                fraction_rows_eligible=eligible/size, fraction_rows_marker=active/size,
                mean_number_marker_coordinates=coordinates/size, mean_selected_mass=mass/size,
                coefficient_squared_fraction_rows_marker=active_w/weight,
                coefficient_squared_mean_selected_mass=mass_w/weight,
                relative_top32_marginal_variance_drop_same_calls=1-new/base,
                weighted_absolute_drop_per_unit_coefficient_squared=reduction/weight)


def run():
    rows = tail_rows()
    max_diff = 0
    checks = 0
    for n in [5, 107, 108, 161, 162]:
        for p in [F(1, 41), F(1, 8), F(1, 3), F(13, 16), F(39, 40), F(999999, 1000000)]:
            truth, flag = marginal(n, p)
            var, mode = marker_variance(n, np.array([float(p)]))
            max_diff = max(max_diff, abs(float(truth)-var[0]))
            if flag != mode[0] or max_diff > 1e-10:
                raise ValueError("Marginal survival check disagrees")
            checks += 1
    return dict(scope="Archived 45 mixed groups. Eligibility and coordinate variances only. "
                      "New draws are hypothetical. No gradient or timing measurement.",
                positions=sum(len(head) for head, _ in rows),
                max_rank_32=float(max(head[:, -1].max() for head, _ in rows)),
                numerical_cross_checks=checks, max_abs_error=max_diff,
                budget_table=[summary(rows, b) for b in (12, 256, 384)])


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
