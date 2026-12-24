"""Reproducible v0.6 aggregation and paired question bootstrap.

The runner stores one record per frozen question group.  This module deliberately
accepts those records as plain dictionaries so the statistical output can be
regenerated independently of the NPU code and without importing the runner.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


SEEDS = (2026121401, 2026121402, 2026121403)
PREFIXES = (0, 1, 2, 5, 11, 23)
BOOTSTRAP_DRAWS = 5000
BOOTSTRAP_SEED = 20261224
METHODS = ("MC6", "C1", "C2", "C5", "C11", "C23", "U")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _write_csv(path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    return _sha256_bytes(path.read_bytes())


def _finite(value: Any, name: str) -> float:
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"Non-finite {name}")
    return number


def _validate_input(by_seed: Mapping[int, Sequence[Mapping[str, Any]]]) -> dict[int, list[Mapping[str, Any]]]:
    if set(by_seed) != set(SEEDS):
        raise ValueError("Expected exactly the three frozen seeds")
    normalized: dict[int, list[Mapping[str, Any]]] = {}
    seen = set()
    for seed in SEEDS:
        records = list(by_seed[seed])
        if len(records) != 24:
            raise ValueError(f"Seed {seed} has {len(records)} records, expected 24")
        records.sort(key=lambda item: item["index"])
        if [item["index"] for item in records] != list(range(24)):
            raise ValueError(f"Seed {seed} question indices are not contiguous")
        for record in records:
            if record.get("seed") != seed:
                raise ValueError(f"Record seed mismatch in {seed}")
            semantic_id = record.get("semantic_id")
            if not semantic_id or semantic_id in seen:
                raise ValueError("Missing or repeated question ID")
            seen.add(semantic_id)
            if not isinstance(record.get("cost"), Mapping):
                raise ValueError("Missing cost data")
        normalized[seed] = records
    return normalized


def _question_metrics(record: Mapping[str, Any]) -> dict[str, float]:
    summary = record["summary"]
    result = {f"R_{method}": _finite(summary["risk"][method], f"R_{method}")
              for method in METHODS}
    result["B"] = _finite(summary["B"], "B")
    for m in PREFIXES:
        result[f"W_{m}"] = _finite(summary["within"][str(m)], f"W_{m}")
        result[f"cross_{m}"] = _finite(summary["cross"][str(m)], f"cross_{m}")
    if any(value < 0 for key, value in result.items() if not key.startswith("cross_")):
        raise ValueError("Negative squared distance")
    if result["B"] != result["R_U"]:
        raise ValueError("Inconsistent conditional-mean risk")
    return result


def _metric_names() -> list[str]:
    return ([f"R_{method}" for method in METHODS] + ["B"]
            + [f"W_{m}" for m in PREFIXES]
            + [f"cross_{m}" for m in PREFIXES])


def _ratio(numerator, denominator):
    return np.divide(numerator, denominator, where=denominator > 0,
                     out=np.full_like(numerator, np.nan))


def _bootstrap(seed_values):
    """Use row 0 for point estimates, then one row per paired bootstrap draw.

    Each column is a seed block. The last column pools the three mean risks
    before division, so that a zero-reward group contributes its zero vector.
    """
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    draws = rng.integers(0, 24, size=(BOOTSTRAP_DRAWS, 3, 24), dtype=np.int64)
    seed_index = np.arange(len(SEEDS))[None, :, None]
    estimates = {}
    for name in _metric_names():
        groups = np.stack([seed_values[seed][name] for seed in SEEDS])
        sampled = groups[seed_index, draws].mean(axis=2)
        means = np.vstack((groups.mean(axis=1), sampled))
        estimates[name] = np.column_stack((means, means.mean(axis=1)))
    for m in PREFIXES:
        ratio = _ratio(estimates[f"W_{m}"], estimates["W_0"])
        estimates[f"ratio_{m}"] = ratio
        estimates[f"deviation_{m}"] = ratio - 1.0 / (m + 1)
    for m in PREFIXES[1:]:
        estimates[f"reduction_C{m}_vs_MC6"] = 1.0 - _ratio(
            estimates[f"R_C{m}"], estimates["R_MC6"])
    return estimates, draws


def _bootstrap_rows(estimates):
    columns = [f"seed_{seed}" for seed in SEEDS] + ["pooled"]
    for draw in range(BOOTSTRAP_DRAWS):
        for name, values in estimates.items():
            row = {"draw": draw, "metric": name}
            for column, value in zip(columns, values[draw + 1].tolist(), strict=True):
                row[column] = None if np.isnan(value) else value
            yield row


def _metric_rows(estimates):
    for name, values in estimates.items():
        reference = None
        if name.startswith("ratio_"):
            reference = 1.0 / (int(name.split("_")[1]) + 1)
        elif name.startswith("deviation_"):
            reference = 0.0
        points = values[0, :3]
        sd = float(np.std(points, ddof=1)) if np.isfinite(points).all() else None
        pooled = values[0, -1]
        for col, seed in enumerate((*SEEDS, "POOLED")):
            samples = values[1:, col]
            samples = samples[np.isfinite(samples)]
            low = high = None
            if len(samples):
                low, high = np.quantile(samples, [0.025, 0.975], method="linear")
            estimate = values[0, col]
            yield dict(metric=name, seed=seed, estimate=estimate if np.isfinite(estimate) else None,
                       pooled_equal_seed=pooled if np.isfinite(pooled) else None,
                       across_seed_sd=sd if seed == "POOLED" else None,
                       ci_low=low, ci_high=high, bootstrap_valid=len(samples), reference=reference)


def _cost_rows(normalized: Mapping[int, Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    keys: set[str] = set()
    for records in normalized.values():
        for record in records:
            keys.update(record.get("cost", {}).keys())
    ordered = sorted(keys)
    rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        for record in normalized[seed]:
            row: dict[str, Any] = {
                "seed": seed, "group": int(record["index"]),
                "semantic_id": record.get("semantic_id"),
                "valid_tokens": record.get("valid_tokens"),
            }
            row.update({key: record.get("cost", {}).get(key) for key in ordered})
            rows.append(row)
    return rows


def _report(metric_rows: Sequence[Mapping[str, Any]], manifest: Mapping[str, Any]) -> str:
    lines = ["# EXP-003 v0.6 nested conditional-resampling analysis", "",
             "**Computational status: COMPLETE**", "",
             "This report is generated from sealed question-level Gram summaries. "
             "The model remains fixed and no new rollout is sampled.", "",
             "## Equal-seed estimates", "", "| Metric | Estimate | 95% CI | Valid |",
             "|---|---:|---:|---:|"]
    for row in metric_rows:
        if row["seed"] != "POOLED":
            continue
        low = "undefined" if row["ci_low"] is None else f"[{row['ci_low']:.8g}, {row['ci_high']:.8g}]"
        estimate = "undefined" if row["estimate"] is None else f"{row['estimate']:.8g}"
        lines.append(f"| {row['metric']} | {estimate} | {low} | {row['bootstrap_valid']} |")
    lines.extend(["", "The ratio profile is descriptive. The protocol defines no equivalence margin, "
                  "so interval overlap with 1/(m+1) is not an equivalence test.", "",
                  "## Bootstrap receipt", "",
                  f"PCG64 seed: `{manifest['bootstrap_seed']}`.",
                  f"Draw shape: `{manifest['bootstrap_shape']}`.",
                  f"Bootstrap index SHA-256: `{manifest['bootstrap_indices_sha256']}`.", ""])
    return "\n".join(lines)


def write_analysis(output: Path, by_seed: Mapping[int, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Write the v0.6 CSV/report bundle and return its immutable receipt.

    ``by_seed`` must contain exactly 24 sealed question records for each of the
    three frozen seeds. The function creates ``screening_results.csv``,
    ``metrics.csv``, ``bootstrap.csv``, ``costs.csv`` and ``report.md``.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    normalized = _validate_input(by_seed)
    metric_names = _metric_names()
    question_values = {
        seed: [_question_metrics(record) for record in normalized[seed]]
        for seed in SEEDS
    }
    seed_values = {
        seed: {name: np.asarray([row[name] for row in question_values[seed]], dtype=np.float64)
               for name in metric_names}
        for seed in SEEDS
    }

    screening_rows = []
    for seed in SEEDS:
        for record, values in zip(normalized[seed], question_values[seed], strict=True):
            row = {"seed": seed, "group": int(record["index"]),
                   "semantic_id": record.get("semantic_id"),
                   "mixed_rewards": record.get("mixed_rewards"),
                   "valid_tokens": record.get("valid_tokens")}
            row.update(values)
            screening_rows.append(row)
    screening_fields = ["seed", "group", "semantic_id", "mixed_rewards", "valid_tokens"] + metric_names
    hashes = {"screening_results.csv": _write_csv(output / "screening_results.csv",
                                                    screening_fields, screening_rows)}

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        estimates, draws = _bootstrap(seed_values)
        metric_rows = list(_metric_rows(estimates))
    bootstrap_fields = ["draw", "metric"] + [f"seed_{seed}" for seed in SEEDS] + ["pooled"]
    hashes["bootstrap.csv"] = _write_csv(output / "bootstrap.csv", bootstrap_fields,
                                         _bootstrap_rows(estimates))
    metric_fields = ["metric", "seed", "estimate", "pooled_equal_seed", "across_seed_sd",
                     "ci_low", "ci_high", "bootstrap_valid", "reference"]
    hashes["metrics.csv"] = _write_csv(output / "metrics.csv", metric_fields, metric_rows)

    cost_rows = _cost_rows(normalized)
    cost_fields = sorted({key for row in cost_rows for key in row})
    hashes["costs.csv"] = _write_csv(output / "costs.csv", cost_fields, cost_rows)

    manifest = {
        "state": "COMPLETE", "protocol": "EXP-003/v0.6", "seeds": list(SEEDS),
        "groups_per_seed": 24, "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_shape": list(draws.shape),
        "bootstrap_indices_sha256": _sha256_bytes(np.ascontiguousarray(draws).astype("<i8").tobytes()),
        "files": hashes,
    }
    report = _report(metric_rows, manifest)
    (output / "report.md").write_text(report, encoding="utf-8", newline="\n")
    manifest["files"]["report.md"] = _sha256_bytes((output / "report.md").read_bytes())
    return manifest


__all__ = ["write_analysis", "SEEDS", "PREFIXES", "BOOTSTRAP_DRAWS", "BOOTSTRAP_SEED"]
