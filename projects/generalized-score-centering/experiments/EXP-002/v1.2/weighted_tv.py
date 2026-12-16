"""Exact TV moment limits and post-hoc one-winner risk envelopes for RUN-002.

Uses only sealed historical summaries. No model, sampling or gradient execution.
The historical actions are never treated as fresh auxiliary draws.
"""

import argparse
import json
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from archive_access import (
    ARCHIVE, HASHES_SHA, K, RUN, SEEDS, VOCAB, draw, estimate, records, row_digest,
    sha, trace_check, verify,
)


def f64_sum_tolerance():
    # A standard positive-sum bound for reconstructing the FP32 weight total.
    ru = (VOCAB - 1) * 2.**-53
    return ru / (1.0 - ru)


def second_moment_extremes(length, average):
    """Extrema of sum(t_j^2) for 0 <= t_j <= 1 and the given mean."""
    total = length * Fraction(average)
    whole = math.floor(total)
    minimum = total**2 / length
    maximum = whole + (total - whole) ** 2
    assert 0 <= minimum <= maximum <= total <= length
    return total, minimum, maximum


def inspect(row, trace, policies, label, index):
    lengths = trace_check(trace, row["binding"], policies, label, index)
    assert row_digest(trace) == row["trace_sha256"]
    assert row["lengths"] == lengths and row["rewards"] == trace["rewards"]
    assert [t["response"] for t in row["trajectories"]] == list(range(K))
    rewards = row["rewards"]
    correct = sum(rewards)
    total = dict(
        mixed=int(0 < correct < K), tokens=sum(lengths), active_tokens=0,
        mass=Fraction(0), tv=Fraction(0), lower=Fraction(0), upper=Fraction(0),
        unweighted_tv=Fraction(0), raw_weights_variance=0., raw_weights_bias=0.,
    )
    max_error = 0.
    for i, item in enumerate(row["trajectories"]):
        length = lengths[i]
        assert length == len(item["log_ratios"]) and 0 <= item["tv_qp"] <= 1
        weight = Fraction(K * rewards[i] - correct, K * (K - 1))
        if weight:
            total["active_tokens"] += length
        mass, lower, upper = second_moment_extremes(length, item["tv_qp"])
        total["mass"] += weight**2 * length
        total["tv"] += weight**2 * mass
        total["lower"] += weight**2 * lower
        total["upper"] += weight**2 * upper
        total["unweighted_tv"] += mass
        pair = trace["normalization"][i // 2]
        assert pair["lengths"][i % 2] == length
        errors = np.asarray(pair["normalization_error"], dtype=float)
        assert errors.shape == (max(pair["lengths"]), 2) and np.isfinite(errors).all()
        lane = errors[:length, i % 2]
        max_error = max(max_error, float(np.max(np.abs(lane))))
        assert max_error <= 2e-6
        eta = (np.abs(lane) + f64_sum_tolerance()) / (1.0 + lane)
        total["raw_weights_variance"] += float(weight**2) * (eta + 13 * eta**2).sum()
        total["raw_weights_bias"] += 3 * abs(float(weight)) * eta.sum()
    total["raw_weights_bias"] **= 2
    total["max_error"] = max_error
    return total


def envelope(tv, tv2, gamma):
    # Equivalent to 1 - 2*gamma*(1-tv) + gamma**2*(1+tv2).
    return (1 - gamma)**2 + 2 * gamma * tv + gamma**2 * tv2


def summarize(groups, calibrated):
    mass = sum(g["mass"] for g in groups)
    tokens = sum(g["tokens"] for g in groups)
    active = sum(g["active_tokens"] for g in groups)
    tv, low, high = [sum(g[k] for g in groups) / mass for k in ("tv", "lower", "upper")]
    variance = math.fsum(g["raw_weights_variance"] for g in groups) / float(mass)
    bias_sq = math.fsum(g["raw_weights_bias"] for g in groups) / float(mass)
    maximum = max(g["max_error"] for g in groups)
    assert tv**2 <= low <= high <= tv and 0 < mass
    result = dict(
        groups=len(groups), mixed=sum(g["mixed"] for g in groups), tokens=tokens,
        active_tokens=active, weight_sum_rational=str(mass), weight_sum=float(mass),
        weight_per_group=float(mass / len(groups)),
        tv_unweighted_by_token=float(sum(g["unweighted_tv"] for g in groups) / tokens),
        tv_weighted=float(tv), tv2_min=float(low), tv2_max=float(high),
        max_abs_row_sum_error=maximum,
        perturbation_variance_per_weight_at_gamma_one=variance,
        perturbation_bias_sq_per_weight_at_gamma_one=bias_sq,
        envelope={},
    )
    for name, gamma in (("unit", Fraction(1)), ("calibrated", calibrated)):
        minimum = envelope(tv, low, gamma)
        maximum = envelope(tv, high, gamma)
        coarse = envelope(tv, tv, gamma)
        assert 0 <= minimum <= maximum <= coarse
        scale = float(gamma)
        noisy = (math.sqrt(float(maximum)) + scale * math.sqrt(variance))**2 + scale**2 * bias_sq
        result["envelope"][name] = dict(
            gamma=scale, min_possible_rhs_per_weight=float(minimum),
            max_possible_rhs_per_weight=float(maximum), coarse_rhs_per_weight=float(coarse),
            max_possible_rhs_per_group=float(maximum * mass / len(groups)),
            raw_weight_packet_rhs_per_weight=noisy,
            raw_weight_packet_rhs_per_group=noisy * float(mass / len(groups)),
            raw_weight_packet_bias_sq_per_weight=scale**2 * bias_sq,
            exact_continuous_cost_threshold=float(1 / maximum),
            comparison_ratios_to_mc_upper={str(n): n * float(maximum) for n in range(1, 5)},
            raw_weight_8b_to_two_mc_upper_ratio=2 * noisy,
        )
    return result


def resample(groups, indices):
    return {key: np.array([float(g[key]) for g in groups])[indices].mean(axis=1)
            for key in ("mass", "tv", "lower", "upper")}


def uncertainty(draws, calibrated):
    """Stratified bootstrap, reporting both fixed and re-fitted calibration rules."""
    pooled = {}
    for label, blocks in draws.items():
        values = {k: np.mean([b[k] for b in blocks], axis=0) for k in blocks[0]}
        assert (values["mass"] > 0).all()
        pooled[label] = {k: values[k] / values["mass"] for k in ("tv", "lower", "upper")}
    fit = pooled["cal"]["tv"]
    fitted = (1 - fit) / (1 + fit)
    result = {"refitted_gamma": estimate(fitted)}
    np.testing.assert_allclose(fitted[0], float(calibrated), rtol=1e-13)
    for label, values in pooled.items():
        tv, high = values["tv"], values["upper"]
        result[label] = {k: estimate(v) for k, v in values.items()}
        for name, gamma in (("unit", 1.), ("fixed", float(calibrated)), ("refit", fitted)):
            result[label][name + "_rhs"] = estimate(envelope(tv, high, gamma))
    return result


def check_perturbation():
    """Check the one-row conditional moment integral identities algebraically."""
    # E[1{Z<x}(1+x-Z)^j] for Z~Exp(1). Integrate the polynomial term by term.
    for x in [0., 1e-6, .1, .5, 1., 3., 10.]:
        power = math.exp(-x)
        m0 = 1 - power
        m1 = m0 - x * power
        m2 = 2 * m1 - x**2 * power
        first = (1 + x) * m0 - m1
        second = (1 + x)**2 * m0 - 2 * (1 + x) * m1 + m2
        assert abs(first - x) < 1e-12 and abs(second - x*x - (1 - power)) < 1e-12
    for length in range(1, 25):
        for num in range(4 * length + 1):
            mean = Fraction(num, 4 * length)
            _, low, high = second_moment_extremes(length, mean)
            # One configuration spreads the mass and the other packs it.
            packed = [max(0, min(1, length * mean - i)) for i in range(length)]
            assert low == length * mean**2 and high == sum(v*v for v in packed)


def analyze(folder):
    check_perturbation()
    manifest_bytes = (ARCHIVE / "hashes.json").read_bytes()
    assert sha(manifest_bytes) == HASHES_SHA
    catalog = {r["path"]: r for r in json.loads(manifest_bytes)["files"]}
    stats = verify((RUN / "logs/statistics.json").read_bytes(), catalog["RUN-002/result/logs/statistics.json"])
    kinds = Counter(Path(s).suffix for s in catalog if s.startswith("RUN-002/"))
    cases, draws = {"cal": {}, "hold": {}}, {"cal": [], "hold": []}
    ids = set()
    for seed, frozen in zip(SEEDS, stats["seeds"], strict=True):
        data = records(folder, seed, catalog)
        policies = data["policies.json"]
        assert policies["seed"] == seed == frozen["seed"]
        for label, count in (("cal", 32), ("hold", 64)):
            rows = []
            for index in range(count):
                row = data[f"diagnostics/{label}/row_{index:03d}.json"]
                sid = row["semantic_id"]
                assert sid not in ids
                ids.add(sid)
                trace = data["diagnostics/traces/" + sid + ".json"]
                rows.append(inspect(row, trace, policies, label, index))
            hashes = {}
            indices = draw(seed, label, count, hashes)
            assert hashes[label] == frozen["index_hashes"][label]
            cases[label][str(seed)] = rows
            draws[label].append(resample(rows, indices))
    calibration = [row for block in cases["cal"].values() for row in block]
    t = sum(g["tv"] for g in calibration) / sum(g["mass"] for g in calibration)
    calibrated = (1 - t) / (1 + t)
    output = dict(
        scope="Post hoc envelopes, unit-bounded score tables, per-visit auxiliary randomness",
        source_manifest=HASHES_SHA, run_file_kinds=dict(sorted(kinds.items())),
        diagnostic_groups=len(ids), calibration_gamma=float(calibrated),
        sum_rounding_gamma=f64_sum_tolerance(), grouped_resamples=5000,
        summaries={}, costs={}, bootstrap=uncertainty(draws, calibrated),
    )
    for label, part in cases.items():
        combined = [g for block in part.values() for g in block]
        summary = summarize(combined, calibrated)
        output["summaries"][label] = {key: summarize(rows, calibrated) for key, rows in part.items()}
        output["summaries"][label]["pooled"] = summary
        estimates = output["bootstrap"][label]
        np.testing.assert_allclose(estimates["tv"]["value"], summary["tv_weighted"], rtol=1e-13)
        for key, rule in (("unit_rhs", "unit"), ("refit_rhs", "calibrated")):
            exact = summary["envelope"][rule]["max_possible_rhs_per_weight"]
            np.testing.assert_allclose(estimates[key]["value"], exact, rtol=1e-13)
        payloads = {}
        for name, positions in (("eager", summary["tokens"]), ("deferred_mixed", summary["active_tokens"])):
            payloads[name] = dict(
                valid_positions=positions, clocks_per_side=positions * VOCAB,
                one_id_u32=4 * positions, id_raw_fp32=8 * positions,
                id_normalized_fp64=12 * positions, id_raw_fp32_sum_fp64=16 * positions,
                full_raw_fp32=4 * positions * VOCAB,
            )
        output["costs"][label] = payloads
    return output


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for archived consistency checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_folder", type=Path, nargs="?")
    parser.add_argument("--write", action="store_true", help="Create the companion JSON if absent")
    args = parser.parse_args()
    wire = json.dumps(analyze(args.run_folder), indent=2, allow_nan=False)
    if args.write:
        with Path(__file__).with_suffix(".json").open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(wire + "\n")
    else:
        print(wire)
