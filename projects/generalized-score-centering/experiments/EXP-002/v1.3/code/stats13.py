"""Auditable statistics adapter for EXP-002 v1.3 development rows."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from job13 import GROUPS_PER_SEED, SEEDS


METHODS = ("L0", "MC6", "Ptail", "C23", "TOP32")
LABELS = (
    "L0", "MC6.0", "MC6.1", "Ptail.0", "Ptail.1", "C23.0", "C23.1",
    "TOP32.0", "DMC6.0", "DMC6.1", "DC23.0", "DC23.1",
)
PAIRS = (("C23", "MC6"), ("MC6", "Ptail"))
NAMES = tuple(f"{left}_vs_{right}" for left, right in PAIRS)
PHASE = "development"
DRAWS = 5000
RNG_SEED = 20261217
TIMES = ("elapsed_s", "sample_s", "gram_s")
PAYLOAD_NAMES = ("MC6", "Ptail", "C23", "TOP32", "DMC6", "DC23")


def _number(value):
    return float(value) if np.isfinite(value) else None


def _interval(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    return np.percentile(values, [2.5, 97.5], method="linear").tolist()


def _risk_pair(gram, name):
    """Return MSE, replica cross term and residual variance."""
    if name in ("MC6", "C23"):
        prefix = "D" + name
        first = LABELS.index(f"{prefix}.0")
        second = LABELS.index(f"{prefix}.1")
        mse = 0.5 * (gram[first, first] + gram[second, second])
        bias2 = 0.5 * (gram[first, second] + gram[second, first])
        return float(mse), float(bias2), float(mse - bias2)

    first = LABELS.index(f"{name}.0")
    second = LABELS.index(f"{name}.1")
    truth = LABELS.index("L0")
    mse = 0.5 * (
        gram[first, first] + gram[truth, truth] - 2.0 * gram[first, truth]
        + gram[second, second] + gram[truth, truth] - 2.0 * gram[second, truth]
    )
    # Replica covariance is computed after subtracting the L0 reference.
    bias2 = 0.5 * (
        gram[first, second] - gram[first, truth] - gram[truth, second]
        + gram[truth, truth]
        + gram[second, first] - gram[second, truth] - gram[truth, first]
        + gram[truth, truth]
    )
    return float(mse), float(bias2), float(mse - bias2)


def _measure(row):
    rewards = row.get("rewards")
    lengths = row.get("lengths")
    if (not isinstance(rewards, list) or len(rewards) != 8
            or any(type(value) is not int or value not in (0, 1) for value in rewards)):
        raise ValueError("Expected eight binary rewards")
    if (not isinstance(lengths, list) or len(lengths) != 8
            or any(type(value) is not int or not 1 <= value <= 1024 for value in lengths)
            or type(row.get("valid_tokens")) is not int
            or sum(lengths) != row["valid_tokens"]):
        raise ValueError("Invalid response lengths or token count")
    for key in TIMES:
        if not math.isfinite(row.get(key, math.nan)) or row[key] < 0:
            raise ValueError(f"Invalid group timing {key}")

    labels = row.get("labels")
    gram = np.asarray(row.get("gram"), dtype=np.float64)
    if (sorted(labels or []) != sorted(LABELS)
            or gram.shape != (len(LABELS), len(LABELS))
            or not np.isfinite(gram).all()):
        raise ValueError("Invalid v1.3 Gram matrix or labels")
    scale = float(np.abs(gram).max())
    if scale:
        normalized = gram / scale
        if (np.max(np.abs(normalized - normalized.T)) > 1e-9
                or np.linalg.eigvalsh(normalized)[0] < -1e-9):
            raise ValueError("Gram is asymmetric or indefinite")

    truth = LABELS.index("L0")
    reference = float(gram[truth, truth])
    if len(set(rewards)) == 1 and np.any(gram):
        raise ValueError("Constant-reward groups require an exactly zero Gram")

    risk = np.zeros((len(METHODS), 3), dtype=np.float64)
    risk[0] = 0.0, 0.0, 0.0
    for index, method in enumerate(METHODS[1:], start=1):
        if method == "TOP32":
            top = LABELS.index("TOP32.0")
            error = gram[top, top] + gram[truth, truth] - 2.0 * gram[top, truth]
            risk[index] = float(error), 0.0, float(error)
        else:
            risk[index] = _risk_pair(gram, method)

    differences = {}
    for name in ("DMC6", "DC23"):
        positions = [LABELS.index(f"{name}.{index}") for index in range(2)]
        differences[name] = (
            float(np.mean([gram[position, position] for position in positions])),
            float(np.mean([gram[position, truth] for position in positions])),
        )
    return risk, reference, differences


def _gains(mse):
    candidate = mse[..., [METHODS.index(left) for left, _ in PAIRS]]
    baseline = mse[..., [METHODS.index(right) for _, right in PAIRS]]
    result = np.full_like(candidate, np.nan)
    np.divide(candidate, baseline, out=result, where=baseline > 0)
    return 1.0 - result


def _bootstrap(values):
    rng = np.random.Generator(np.random.PCG64(RNG_SEED))
    indices = rng.integers(
        GROUPS_PER_SEED, size=(DRAWS, len(SEEDS), GROUPS_PER_SEED), dtype=np.int64
    )
    checksum = hashlib.sha256(indices.astype("<i8", copy=False).tobytes()).hexdigest()
    average = sum(
        value[indices[:, index]].mean(axis=1)
        for index, value in enumerate(values)
    ) / len(SEEDS)
    return average, checksum


def _write_csv(path, columns, records):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(records)


def _payload_sums(rows):
    return {
        name: sum(row.get("payload_bytes", {}).get(name, 0) for row in rows)
        for name in PAYLOAD_NAMES
    }


def _decision(endpoint, coverage, margin):
    reasons = []
    if not all(item["complete"] for item in coverage):
        reasons.append("incomplete_coverage")
    if any(item["mixed"] < 1 for item in coverage):
        reasons.append("insufficient_mixed_groups")
    if endpoint["gain"] is None or endpoint["valid_resamples"] < 4750:
        reasons.append("invalid_denominator")
    if margin is None:
        reasons.append("numerical_review_pending")
    elif endpoint["ci95"] and endpoint["ci95"][0] - margin > 0.05:
        if all(value is not None and value > margin for value in endpoint["seed_gains"]):
            return {"decision": "SUPPORTED", "reasons": reasons}
    if endpoint["ci95"] and endpoint["ci95"][1] + (margin or 0.0) < 0:
        return {"decision": "REVERSE", "reasons": reasons}
    return {"decision": "UNRESOLVED", "reasons": reasons}


def _sensitivity(values):
    """Compute delete-one-seed and delete-one-group gain diagnostics."""
    seed_means = [value.mean(axis=0) if len(value) else None for value in values]
    leave_seed = {name: [] for name in NAMES}
    leave_group = {name: [] for name in NAMES}
    for omitted_seed in range(len(SEEDS)):
        retained = [seed_means[i] for i in range(len(SEEDS)) if i != omitted_seed
                    and seed_means[i] is not None]
        if len(retained) == len(SEEDS) - 1:
            gains = _gains(np.mean(retained, axis=0)[:, 0])
            for index, name in enumerate(NAMES):
                leave_seed[name].append(_number(gains[index]))
        else:
            for name in NAMES:
                leave_seed[name].append(None)
        for group_index in range(GROUPS_PER_SEED):
            retained = []
            valid = True
            for seed_index, value in enumerate(values):
                if not len(value):
                    valid = False
                    break
                if seed_index == omitted_seed:
                    if len(value) <= 1:
                        valid = False
                        break
                    retained.append(np.delete(value, group_index, axis=0).mean(axis=0))
                else:
                    retained.append(value.mean(axis=0))
            if valid:
                gains = _gains(np.mean(retained, axis=0)[:, 0])
                for index, name in enumerate(NAMES):
                    leave_group[name].append(_number(gains[index]))
    return leave_seed, leave_group


def summarize(rows, out, *, numerical_margin=None):
    """Summarize rows while keeping the v1.2 output file contract."""
    if numerical_margin is not None and (
            not math.isfinite(numerical_margin) or numerical_margin < 0):
        raise ValueError("Invalid numerical margin")
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)

    records = {}
    for row in rows:
        key = (row.get("phase", PHASE), row.get("seed"), row.get("index"))
        if key[0] != PHASE or type(key[1]) is not int or key[1] not in SEEDS:
            raise ValueError("Unexpected development row identity")
        if type(key[2]) is not int or not 0 <= key[2] < GROUPS_PER_SEED or key in records:
            raise ValueError("Duplicate or unexpected development row")
        if row.get("semantic_id") is None:
            raise ValueError("Missing semantic identity")
        records[key] = row

    groups, costs, diagnostics = [], [], []
    strata, values = [], []
    coverage = []
    for seed in SEEDS:
        selected = [
            records[(PHASE, seed, index)]
            for index in range(GROUPS_PER_SEED)
            if (PHASE, seed, index) in records
        ]
        strata.append(selected)
        coverage.append({
            "phase": PHASE,
            "seed": seed,
            "planned": GROUPS_PER_SEED,
            "observed": len(selected),
            "complete": len(selected) == GROUPS_PER_SEED,
            "missing": [
                index for index in range(GROUPS_PER_SEED)
                if (PHASE, seed, index) not in records
            ],
            "mixed": sum(len(set(row["rewards"])) > 1 for row in selected),
            "correct": sum(sum(row["rewards"]) for row in selected),
            "responses": 8 * len(selected),
            "valid_tokens": sum(row["valid_tokens"] for row in selected),
            "payload_totals": _payload_sums(selected),
            **{key: math.fsum(row[key] for row in selected) for key in TIMES},
        })
        seed_risks = []
        for row in selected:
            risk, reference, difference = _measure(row)
            seed_risks.append(risk)
            identity = (PHASE, seed, row["index"], row["semantic_id"])
            for index, method in enumerate(METHODS):
                value = risk[index]
                groups.append((
                    *identity, method, reference, *value,
                    float(value[0] / reference) if reference > 0 else None,
                ))
            for name, (energy, cross) in difference.items():
                diagnostics.append((*identity, name, energy, cross))
            payload = row.get("payload_bytes", {})
            costs.append((
                *identity, sum(row["rewards"]), row["valid_tokens"],
                *(row[key] for key in TIMES),
                *(payload.get(name, 0) for name in PAYLOAD_NAMES),
            ))
        values.append(np.asarray(seed_risks, dtype=np.float64))

    complete = all(len(item) == GROUPS_PER_SEED for item in strata)
    bootstrap = None
    bootstrap_checksum = None
    if complete:
        bootstrap, bootstrap_checksum = _bootstrap(values)
    seed_means = np.array([
        value.mean(axis=0) if len(value)
        else np.full((len(METHODS), 3), np.nan)
        for value in values
    ])
    aggregate = seed_means.mean(axis=0)
    estimate = _gains(aggregate[:, 0])
    seed_gains = _gains(seed_means[:, :, 0])
    boot_gains = (
        _gains(bootstrap[:, :, 0])
        if bootstrap is not None else np.empty((0, len(PAIRS)))
    )
    comparisons = {}
    leave_seed, leave_group = _sensitivity(values)
    for index, name in enumerate(NAMES):
        comparisons[name] = {
            "gain": _number(estimate[index]),
            "seed_gains": list(map(_number, seed_gains[:, index])),
            "seed_sd": _number(seed_gains[:, index].std(ddof=1)) if complete else None,
            "ci95": _interval(boot_gains[:, index]),
            "valid_resamples": int(np.isfinite(boot_gains[:, index]).sum()),
            "leave_one_seed": leave_seed[name],
            "leave_one_group_range": (
                [min(v for v in leave_group[name] if v is not None),
                 max(v for v in leave_group[name] if v is not None)]
                if any(v is not None for v in leave_group[name]) else None
            ),
            "invalid_group_deletions": sum(v is None for v in leave_group[name]),
        }

    method_rows = []
    for seed_index, seed in enumerate(SEEDS):
        if not len(strata[seed_index]):
            continue
        seed_norm = float(np.mean([_measure(row)[1] for row in strata[seed_index]]))
        for method_index, method in enumerate(METHODS):
            mean = seed_means[seed_index, method_index]
            method_rows.append((
                PHASE, seed, method, len(strata[seed_index]), seed_norm,
                *map(float, mean),
                float(mean[0] / seed_norm) if seed_norm > 0 else None,
            ))
    if complete:
        all_norm = float(np.mean([
            _measure(row)[1] for seed_rows in strata for row in seed_rows
        ]))
        for method_index, method in enumerate(METHODS):
            mean = aggregate[method_index]
            method_rows.append((
                PHASE, "all", method, len(records), all_norm,
                *map(float, mean),
                float(mean[0] / all_norm) if all_norm > 0 else None,
            ))

    summary = {
        "status": "COMPLETE" if len(records) == len(SEEDS) * GROUPS_PER_SEED else "PARTIAL",
        "groups": len(records),
        "planned_groups": len(SEEDS) * GROUPS_PER_SEED,
        "coverage": coverage,
        "comparisons": {PHASE: comparisons},
        "equal_wall_clock": "UNRESOLVED",
        "seed_order": list(SEEDS),
        "bootstrap": {
            "generator": "PCG64",
            "seed": RNG_SEED,
            "draws": DRAWS if complete else 0,
            "indices_sha256": bootstrap_checksum,
        },
        "payload_totals": _payload_sums(list(records.values())),
        "total_valid_tokens": sum(row["valid_tokens"] for row in rows),
        "c23_integration": "STATS_ONLY_PENDING_WORKER13",
    }
    summary["primary"] = _decision(
        comparisons["C23_vs_MC6"], coverage, numerical_margin
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as stage:
        folder = Path(stage) / "analysis"
        folder.mkdir()
        identity = ("phase", "seed", "index", "semantic_id")
        _write_csv(
            folder / "groups.csv",
            (*identity, "method", "reference_norm2", "mse", "bias2",
             "variance", "mse_over_l0_energy"),
            groups,
        )
        _write_csv(
            folder / "costs.csv",
            (*identity, "correct", "valid_tokens", *TIMES,
             *(name + "_bytes" for name in PAYLOAD_NAMES)),
            costs,
        )
        _write_csv(
            folder / "diagnostics.csv",
            (*identity, "direction", "energy", "cross_with_reference"),
            diagnostics,
        )
        _write_csv(
            folder / "metrics.csv",
            ("phase", "seed", "method", "groups", "reference_norm2",
             "mse", "bias2", "variance", "mse_over_l0_energy"),
            method_rows,
        )
        sensitivity_rows = []
        for name in NAMES:
            for seed_index, seed in enumerate(SEEDS):
                sensitivity_rows.append(("seed", seed, None, None,
                                         name, leave_seed[name][seed_index]))
            for group_index, gain in enumerate(leave_group[name]):
                seed = SEEDS[group_index // GROUPS_PER_SEED]
                sensitivity_rows.append(("group", seed, group_index % GROUPS_PER_SEED,
                                         None, name, gain))
        _write_csv(
            folder / "sensitivity.csv",
            ("delete", "seed", "index", "semantic_id", "comparison", "gain"),
            sensitivity_rows,
        )
        draws = []
        if bootstrap is not None:
            draws = [
                (index, *map(_number, values))
                for index, values in enumerate(boot_gains)
            ]
        _write_csv(folder / "bootstrap.csv", ("draw", *NAMES), draws)
        (folder / "summary.json").write_text(
            json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        folder.rename(out)
    return summary


if __name__ == "__main__":
    raise SystemExit("Use summarize(rows, out) from the reviewed runner")
