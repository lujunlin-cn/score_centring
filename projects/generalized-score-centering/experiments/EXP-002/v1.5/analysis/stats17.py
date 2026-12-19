"""EXP-002 v1.5 statistics for verified, sealed confirmation receipts.

The worker binds semantic IDs, source files and replay hashes. Here each seed
contributes equally after averaging its questions. The two error replicas
stay paired across methods, numerical paths, deletions and resampling.
Null JSON values and blank CSV cells denote undefined or unavailable values.
"""

from __future__ import annotations

import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


SEEDS = (2026121401, 2026121402, 2026121403)
GROUPS_PER_SEED = 48
LABELS = (
    "L0", "MC6.0", "MC6.1", "Ptail.0", "Ptail.1", "C23.0", "C23.1",
    "TOP32.0", "DMC6.0", "DMC6.1", "DC23.0", "DC23.1",
)
WIDTHS = {"L0": 151936 * 4, "MC6": 12, "Ptail": 12, "C23": 12, "TOP32": 256}
CALLS = {"L0": 0, "MC6": 6, "Ptail": 1, "C23": 6, "TOP32": 0}
METHODS = (*WIDTHS, "DMC6", "DC23")
PAIRS = (("C23", "MC6"), ("MC6", "Ptail"), ("DC23", "DMC6"))
NAMES = tuple(f"{left}_vs_{right}" for left, right in PAIRS)
IDENTITY = ("phase", "seed", "index", "split_index", "semantic_id")
TIMES = ("elapsed_s", "sample_s", "gram_s")
EXTRA_COSTS = ("conditional_resamples", "wire_bytes", "audit_replica_bytes",
               "audit_json_bytes", "serialization_s")
RISK = ("reference_norm2", "mse", "bias2", "variance", "mse_over_l0_energy")
DRAWS = 5000
RNG_SEED = 20261217
# Numerical guard for the frozen strict 5% gate. The protocol threshold stays
# exactly 0.05. Values within one ulp-scale neighborhood are treated as the
# boundary and cannot be promoted by percentile rounding.
PRIMARY_BOUNDARY_EPS = 1e-12
MANIFEST_DIGEST = "2648d035ab94ec32118fefab0c2fc38ce8a819e55d525f98fcf53928008920c4"
_MANIFEST_PATH = Path(__file__).resolve().parents[1] / "diagnostics" / "confirmation_inputs.json"
_CONFIRMATION_IDS = tuple(
    row["semantic_id"] for row in json.loads(_MANIFEST_PATH.read_bytes())["questions"]
) if _MANIFEST_PATH.is_file() else ()


def _check_costs(row):
    n = row["valid_tokens"]
    required = row.get("phase") == "confirmation"
    for key in TIMES + ("serialization_s",):
        if key == "serialization_s" and key not in row:
            if required:
                raise ValueError("Missing serialization_s")
            continue
        value = row.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid timing {key}")
    for key, rates in (("payload_bytes", WIDTHS), ("auxiliary_calls", CALLS)):
        if key == "auxiliary_calls" and key not in row:
            if required:
                raise ValueError("Missing auxiliary_calls")
            continue
        counts = row.get(key)
        if not isinstance(counts, dict) or counts.keys() != rates.keys():
            raise ValueError(f"Unexpected methods in {key}")
        for method, rate in rates.items():
            if type(counts[method]) is not int or counts[method] != rate * n:
                raise ValueError(f"Invalid single-replica {key} for {method}")
    # The simulation stores two copies of the three randomized messages.
    # The second copy is already included in the measured wire total.
    replica = sum(row["payload_bytes"][m] for m in ("MC6", "Ptail", "C23"))
    for key, expected in (("conditional_resamples", 23 * n), ("audit_replica_bytes", replica),
                          ("wire_bytes", 2 * replica + row["payload_bytes"]["TOP32"])):
        if key in row and (type(row[key]) is not int or row[key] != expected):
            raise ValueError(f"Incorrect {key}")
    if "audit_json_bytes" in row:
        if type(row["audit_json_bytes"]) is not int or row["audit_json_bytes"] < 0:
            raise ValueError("Invalid audit_json_bytes")
    elif required:
        raise ValueError("Missing audit_json_bytes")


def _check_metadata(row):
    if not isinstance(row, dict) or row.get("phase") not in ("confirmation", "smoke"):
        raise ValueError("Unknown phase")
    seed, index = row.get("seed"), row.get("index")
    smoke = row["phase"] == "smoke"
    size = 1 if smoke else GROUPS_PER_SEED
    if type(seed) is not int or seed not in SEEDS or type(index) is not int or not 0 <= index < size:
        raise ValueError("Unexpected seed or index")
    split_index = 0 if smoke else 761 + GROUPS_PER_SEED * SEEDS.index(seed) + index
    if type(row.get("split_index")) is not int or row["split_index"] != split_index:
        raise ValueError("Unexpected split_index")
    sid = row.get("semantic_id")
    if not isinstance(sid, str) or not sid.strip() or sid != sid.strip():
        raise ValueError("Invalid semantic_id")
    if not smoke:
        if row.get("manifest_digest") != MANIFEST_DIGEST:
            raise ValueError("Confirmation manifest digest mismatch")
        expected = _CONFIRMATION_IDS[SEEDS.index(seed) * GROUPS_PER_SEED + index]
        if sid != expected:
            raise ValueError("Confirmation semantic_id does not match frozen manifest")

    rewards, lengths = row.get("rewards"), row.get("lengths")
    if (not isinstance(rewards, list) or len(rewards) != 8
            or any(type(r) is not int or r not in (0, 1) for r in rewards)):
        raise ValueError("Expected eight binary rewards")
    synthetic = smoke and len(set(rewards)) == 1
    if row.get("smoke_coefficients", False) is not synthetic:
        raise ValueError("Invalid smoke_coefficients flag")
    if synthetic or "coefficients" in row:
        scoring = [1] + [0] * 7 if synthetic else rewards
        expected = [(r - sum(scoring) / 8) / 7 for r in scoring]
        coefficients = row.get("coefficients")
        if (not isinstance(coefficients, list)
                or any(type(c) not in (int, float) for c in coefficients)
                or coefficients != expected):
            raise ValueError("Incorrect group coefficients")
    elif not smoke:
        raise ValueError("Missing coefficients")
    if (not isinstance(lengths, list) or len(lengths) != 8
            or any(type(n) is not int or not 1 <= n <= 1024 for n in lengths)
            or type(row.get("valid_tokens")) is not int or sum(lengths) != row["valid_tokens"]):
        raise ValueError("Invalid response lengths or valid_tokens")
    _check_costs(row)


def _check_gram(row):
    labels = row.get("labels")
    if not isinstance(labels, (list, tuple)) or tuple(labels) != LABELS:
        raise ValueError("Gram labels must follow the frozen order")
    raw = np.asarray(row.get("gram"), dtype=object)
    if raw.shape != (len(LABELS), len(LABELS)) or any(
        type(x) not in (int, float) for x in raw.flat
    ):
        raise ValueError("Expected a numeric 12 by 12 Gram")
    gram = raw.astype(np.float64)
    diag = gram.diagonal()
    if not np.isfinite(gram).all() or (diag < 0).any():
        raise ValueError("Non-finite Gram or negative diagonal")
    if len(set(row["rewards"])) == 1 and not row.get("smoke_coefficients"):
        if np.any(gram):
            raise ValueError("Constant rewards require a zero Gram")
        return gram
    if diag[0] <= 0:
        raise ValueError("Nonzero coefficients require positive reference energy")
    zero = diag == 0
    if np.any(gram[zero]) or np.any(gram[:, zero]):
        raise ValueError("Nonzero inner product with a zero vector")
    # Check on unit diagonals so a large L0 cannot hide a malformed small
    # direction. Keep the v1.3 relative Gram roundoff tolerance.
    norms = np.sqrt(diag[~zero])
    corr = gram[np.ix_(~zero, ~zero)] / norms[:, None] / norms[None, :]
    if (np.max(np.abs(corr - corr.T)) > 1e-9
            or np.linalg.eigvalsh((corr + corr.T) / 2)[0] < -1e-9):
        raise ValueError("Asymmetric or indefinite Gram")
    return gram


def _distance2(gram, first, second):
    value = gram[first, first] + gram[second, second] - 2 * gram[first, second]
    if value < 0:
        raise ValueError("Negative squared distance in Gram")
    return value


def _measure(gram):
    # Verify the identity exactly on the archived binary64 inner products.
    # Only 12 x 12 entries per question are converted. This also avoids
    # rounding cancellation when two direct gradients share a large L0.
    exact = np.array([[Fraction(float(x)) for x in line] for line in gram])
    exact = (exact + exact.T) / 2
    errors = exact.copy()
    direct = slice(1, LABELS.index("DMC6.0"))
    errors[direct, :] -= errors[0, :]
    errors[:, direct] -= errors[:, 0:1]

    risks = np.zeros((len(METHODS), 3))
    replicas = [(0.0, None)]
    for i, name in enumerate(METHODS[1:], start=1):
        first = LABELS.index(f"{name}.0")
        second = first if name == "TOP32" else LABELS.index(f"{name}.1")
        a, b = errors[first, first], errors[second, second]
        if min(a, b) < 0:
            raise ValueError(f"Negative error energy for {name}")
        mse = (a + b) / 2
        # TOP32 has one deterministic error. Its entire MSE is squared bias.
        bias2 = errors[first, second]
        risks[i] = mse, bias2, _distance2(errors, first, second) / 2
        replicas.append((float(a), None if first == second else float(b)))

    diagnostics = []
    for replica in range(2):
        m = LABELS.index(f"MC6.{replica}")
        c = LABELS.index(f"C23.{replica}")
        dm = LABELS.index(f"DMC6.{replica}")
        dc = LABELS.index(f"DC23.{replica}")
        for path, left, right in (("direct", m, c), ("difference", dm, dc)):
            decrease = errors[left, left] - errors[right, right]
            distance = _distance2(exact, left, right)
            cross = exact[left, right] - exact[right, right]
            if path == "direct":
                cross += exact[right, 0] - exact[left, 0]
            if decrease != distance + 2 * cross:
                raise ValueError("Gram cross-term identity failed")
            residual = math.fsum((float(decrease), -float(distance), -float(2 * cross)))
            diagnostics.append((
                replica, path, float(decrease), float(distance), float(cross),
                float(2 * cross), residual,
                float(_distance2(errors, m, dm)) if path == "direct" else None,
                float(_distance2(errors, c, dc)) if path == "direct" else None,
            ))
    return risks, replicas, diagnostics


def validate_row(row):
    """Check a single receipt and return risks, replica errors and Gram diagnostics."""
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            _check_metadata(row)
            return _measure(_check_gram(row))
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        raise ValueError("Invalid numerical receipt") from exc


def _payload_totals(rows):
    return {name: sum(r["payload_bytes"][name] for r in rows) for name in WIDTHS}


def _coverage(phase, seed, rows):
    count = 1 if phase == "smoke" else GROUPS_PER_SEED
    observed = {r["index"] for r in rows}
    correct = sum(sum(r["rewards"]) for r in rows)
    if phase == "confirmation" and len(rows) == count and correct == 0:
        raise ValueError(f"All-zero rewards for entire confirmation seed {seed}")
    return {
        "phase": phase, "seed": seed, "planned": count, "observed": len(rows),
        "complete": len(rows) == count,
        "missing": [i for i in range(count) if i not in observed],
        "mixed": sum(len(set(r["rewards"])) > 1 for r in rows),
        "correct": correct, "responses": 8 * len(rows),
        "valid_tokens": sum(r["valid_tokens"] for r in rows),
        "payload_totals": _payload_totals(rows),
        **{key: math.fsum(r[key] for r in rows) for key in TIMES},
    }


def _number(value):
    """NaN marks a missing stratum or a zero denominator inside the reductions."""
    if np.isnan(value):
        return None
    if not np.isfinite(value):
        raise ValueError("Non-finite statistic")
    return float(value)


def _risk_fields(norm, triple):
    relative = _number(triple[0] / norm) if norm > 0 else None
    return norm, *map(float, triple), relative


def _gains(mse):
    candidate = mse[..., [METHODS.index(left) for left, _ in PAIRS]]
    baseline = mse[..., [METHODS.index(right) for _, right in PAIRS]]
    # Evaluate 1 - candidate/baseline without subtracting two near-unit
    # numbers. In particular 1 - 19/20 rounds above the strict 5% threshold.
    gain = np.full_like(candidate, np.nan)
    np.divide(baseline - candidate, baseline, out=gain, where=baseline > 0)
    return gain


def _bootstrap(mse):
    rng = np.random.Generator(np.random.PCG64(RNG_SEED))
    size = (DRAWS, len(SEEDS), GROUPS_PER_SEED)
    indices = rng.integers(GROUPS_PER_SEED, size=size, dtype=np.int64)
    digest = hashlib.sha256(indices.astype("<i8", copy=False).tobytes()).hexdigest()
    # For every draw resample entire paired questions within their own seed.
    seed_means = mse[np.arange(len(SEEDS))[:, None], indices].mean(axis=2)
    return _gains(seed_means.mean(axis=1)), digest


def _sensitivity(mse, strata):
    means = mse.mean(axis=1)
    for i, seed in enumerate(SEEDS):
        other = np.delete(means, i, axis=0)
        yield ("seed", seed, None, None, None), _gains(other.mean(axis=0))
        for j, row in enumerate(strata[i]):
            # The reduced seed still has the same weight as each other seed.
            retained = means.copy()
            retained[i] = np.delete(mse[i], j, axis=0).mean(axis=0)
            key = ("group", seed, row["index"], row["split_index"], row["semantic_id"])
            yield key, _gains(retained.mean(axis=0))


def _comparison(estimate, seed_gains, draws, deletions):
    valid = draws[np.isfinite(draws)]
    leave_seed = [_number(g) for kind, g in deletions if kind == "seed"]
    leave_group = [_number(g) for kind, g in deletions if kind == "group"]
    available = [g for g in leave_group if g is not None]
    return {
        "gain": _number(estimate),
        "seed_gains": list(map(_number, seed_gains)),
        "seed_sd": (float(seed_gains.std(ddof=1))
                    if len(draws) and np.isfinite(seed_gains).all() else None),
        "ci95": np.percentile(valid, [2.5, 97.5], method="linear").tolist() if valid.size else None,
        "valid_resamples": int(valid.size),
        "invalid_resamples": int(draws.size - valid.size),
        "leave_one_seed": leave_seed,
        "leave_one_group_range": [min(available), max(available)] if available else None,
        "invalid_group_deletions": len(leave_group) - len(available),
    }


def _worst(mse, rows):
    """Smallest paired MSE reductions, with ties in frozen seed/index order."""
    gains = _gains(mse)
    for j, (left, right) in enumerate(PAIRS):
        candidate = mse[:, METHODS.index(left)]
        baseline = mse[:, METHODS.index(right)]
        reduction = baseline - candidate
        for rank, i in enumerate(np.argsort(reduction, kind="stable")[:5], start=1):
            identity = tuple(rows[i][k] for k in IDENTITY)
            yield (NAMES[j], rank, *identity, candidate[i], baseline[i], reduction[i],
                   _number(gains[i, j]))


def _path_decision(comparison):
    """Apply the frozen interval and seed rules on one numerical path."""
    gains = comparison["seed_gains"]
    deletions = comparison["leave_one_seed"]
    if (comparison["gain"] is None or None in gains or None in deletions
            or comparison["invalid_group_deletions"]):
        return "UNRESOLVED", ["invalid_denominator"]
    if comparison["valid_resamples"] < 4750 or comparison["ci95"] is None:
        return "UNRESOLVED", ["too_few_valid_bootstrap_resamples"]
    lower, upper = comparison["ci95"]
    if upper < 0:
        return "REVERSED", []
    if upper < 0.05:
        return "BELOW_TARGET", []
    reasons = []
    if lower <= 0.05 + PRIMARY_BOUNDARY_EPS:
        reasons.append("primary_ci_below_five_percent")
    if sum(value > 0 for value in gains) < 2:
        reasons.append("fewer_than_two_positive_seeds")
    if len(deletions) != len(SEEDS) or any(value <= 0 for value in deletions):
        reasons.append("leave_one_seed_not_positive")
    return ("UNRESOLVED" if reasons else "PASS_PRIMARY"), reasons


def _primary(phase, complete, comparisons, coverage):
    reasons = []
    flip = None
    paths = {}
    if not complete:
        reasons.append("incomplete_coverage")
    if phase == "smoke":
        reasons.append("engineering_smoke")
    elif phase != "confirmation":
        reasons.append("unexpected_phase")
    elif complete:
        if any(seed["mixed"] < 8 for seed in coverage):
            reasons.append("too_few_mixed_groups")
        direct = comparisons["C23_vs_MC6"]["gain"]
        difference = comparisons["DC23_vs_DMC6"]["gain"]
        if direct is not None and difference is not None:
            flip = direct < 0 < difference or difference < 0 < direct
            if flip:
                reasons.append("path_flip")
        for name in ("C23_vs_MC6", "DC23_vs_DMC6"):
            paths[name], issues = _path_decision(comparisons[name])
            reasons.extend(issue for issue in issues if issue not in reasons)
        if paths["C23_vs_MC6"] != paths["DC23_vs_DMC6"]:
            reasons.append("numerical_path_changes_decision")
    return {
        "decision": "UNRESOLVED" if reasons else paths["C23_vs_MC6"],
        "path_decisions": paths,
        "reasons": reasons, "path_flip": flip, "descriptive_target": 0.05,
    }


def _write_csv(folder, name, columns, records):
    with (folder / name).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(records)


def _collect(rows):
    records = {}
    seen_ids = set()
    phase = None
    for row in rows:
        measurements = validate_row(row)
        if phase is not None and row["phase"] != phase:
            raise ValueError("Smoke and confirmation need separate summaries")
        phase = row["phase"]
        key = row["seed"], row["index"]
        if key in records:
            raise ValueError("Duplicate seed and index")
        sid = row["semantic_id"]
        if phase == "confirmation" and sid in seen_ids:
            raise ValueError("Duplicate confirmation semantic_id")
        if phase == "smoke" and seen_ids and sid not in seen_ids:
            raise ValueError("Smoke seeds must use the same engineering question")
        seen_ids.add(sid)
        records[key] = row, measurements

    ordered = [records[key][0] for key in sorted(records)]
    return phase or "confirmation", ordered, records


def summarize(rows, out):
    """Publish one analysis directory atomically, refusing existing destinations."""
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    phase, ordered, records = _collect(rows)
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return _summarize(phase, ordered, records, out)
    except ArithmeticError as exc:
        raise ValueError("Non-finite aggregate statistic") from exc


def _summarize(phase, ordered, records, out):
    strata = [[row for row in ordered if row["seed"] == seed] for seed in SEEDS]
    coverage = [_coverage(phase, seed, rows) for seed, rows in zip(SEEDS, strata)]
    complete = all(c["complete"] for c in coverage)
    analyze = complete and phase == "confirmation"
    groups, costs, metrics, diagnostics = [], [], [], []
    values = []
    means = np.full((len(SEEDS), len(METHODS), 3), np.nan)
    norms = np.full(len(SEEDS), np.nan)
    for i, (seed, selected) in enumerate(zip(SEEDS, strata)):
        if not selected:
            continue
        seed_risks, seed_norms = [], []
        for row in selected:
            identity = tuple(row[k] for k in IDENTITY)
            risks, replicas, checks = records[seed, row["index"]][1]
            norm = float(row["gram"][0][0])
            seed_risks.append(risks)
            seed_norms.append(norm)
            for method, triple, pair in zip(METHODS, risks, replicas):
                groups.append((*identity, method, *_risk_fields(norm, triple), *pair))
            costs.append((
                *identity, sum(row["rewards"]), row.get("smoke_coefficients", False),
                row["valid_tokens"], *(row[key] for key in TIMES),
                *(row["payload_bytes"][m] for m in WIDTHS),
                *(row.get("auxiliary_calls", {}).get(m) for m in CALLS),
                *(row.get(key) for key in EXTRA_COSTS),
            ))
            diagnostics.extend((*identity, *check) for check in checks)
        values.append(np.asarray(seed_risks)[:, :, 0])
        means[i] = np.mean(seed_risks, axis=0)
        norms[i] = np.mean(seed_norms)
        for method, risk in zip(METHODS, means[i]):
            metrics.append((phase, seed, method, len(selected), *_risk_fields(norms[i], risk)))

    draws = np.empty((0, len(NAMES)))
    checksum = None
    sensitivity, worst, deletions = [], [], []
    estimate = np.full(len(NAMES), np.nan)
    if analyze:
        aggregate = means.mean(axis=0)
        for method, risk in zip(METHODS, aggregate):
            metrics.append((phase, "all", method, len(ordered), *_risk_fields(norms.mean(), risk)))
        estimate = _gains(aggregate[:, 0])
        mse = np.stack(values)
        draws, checksum = _bootstrap(mse)
        deletions = list(_sensitivity(mse, strata))
        for key, gains in deletions:
            sensitivity.extend((*key, name, _number(gain)) for name, gain in zip(NAMES, gains))
        worst = list(_worst(mse.reshape(-1, len(METHODS)), ordered))

    comparisons = {}
    if phase == "confirmation":
        by_seed = _gains(means[:, :, 0])
        for i, name in enumerate(NAMES):
            comparisons[name] = _comparison(
                estimate[i], by_seed[:, i], draws[:, i],
                [(key[0], gains[i]) for key, gains in deletions],
            )
    totals = _payload_totals(ordered)
    summary = {
        "phase": phase, "status": "COMPLETE" if complete else "PARTIAL",
        "groups": len(ordered), "planned_groups": sum(c["planned"] for c in coverage),
        "coverage": coverage, "seed_order": list(SEEDS),
        "comparisons": {phase: comparisons},
        "primary": _primary(phase, complete, comparisons, coverage),
        "bootstrap": {
            "generator": "PCG64", "seed": RNG_SEED, "draws": len(draws),
            "indices_sha256": checksum,
        },
        "worst_order": "ascending baseline MSE minus candidate MSE, then seed and index",
        "identity_checks": len(diagnostics),
        "payload_totals": totals, "full_row_equivalent_bytes": totals["L0"],
        "total_valid_tokens": sum(c["valid_tokens"] for c in coverage),
        "cost_scope": ("Bytes and calls per method cover one replica. L0 counts full FP32 rows. "
                       "Wire bytes include the audit replica. Times sum within each seed."),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as staging:
        folder = Path(staging) / "analysis"
        folder.mkdir()
        _write_csv(folder, "groups.csv", (*IDENTITY, "method", *RISK,
                   "error0_norm2", "error1_norm2"), groups)
        _write_csv(folder, "metrics.csv", ("phase", "seed", "method", "groups", *RISK), metrics)
        _write_csv(folder, "costs.csv", (*IDENTITY, "correct", "smoke_coefficients", "valid_tokens",
                   *TIMES, *(f"{m}_bytes" for m in WIDTHS), *(f"{m}_calls" for m in CALLS),
                   *EXTRA_COSTS), costs)
        _write_csv(folder, "diagnostics.csv", (*IDENTITY, "replica", "path", "mse_reduction",
                   "mc6_minus_c23_norm2", "cross", "twice_cross", "identity_roundoff",
                   "mc6_path_distance2", "c23_path_distance2"), diagnostics)
        _write_csv(folder, "sensitivity.csv", ("delete", "seed", "index", "split_index",
                   "semantic_id", "comparison", "gain"), sensitivity)
        _write_csv(folder, "worst.csv", ("comparison", "rank", *IDENTITY, "candidate_mse",
                   "baseline_mse", "mse_reduction", "gain"), worst)
        _write_csv(folder, "bootstrap.csv", ("draw", *NAMES),
                   ((i, *map(_number, gains)) for i, gains in enumerate(draws)))
        data = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)
        (folder / "summary.json").write_text(data + "\n", encoding="utf-8", newline="\n")
        folder.rename(out)
    return summary
