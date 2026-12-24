"""Reproducible v0.6 aggregation and paired question bootstrap.

The runner stores one record per frozen question group.  This module deliberately
accepts those records as plain dictionaries so the statistical output can be
regenerated independently of the NPU code and without importing the runner.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


SEEDS = (2026121401, 2026121402, 2026121403)
PREFIXES = (0, 1, 2, 5, 11, 23)
BOOTSTRAP_DRAWS = 5000
BOOTSTRAP_SEED = 20261224
METHODS = ("MC6", "C1", "C2", "C5", "C11", "C23", "U")


def _json(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False,
                       allow_nan=False, separators=(",", ":")) + "\n").encode()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _write_csv(path: Path, fields: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> str:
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
    normalized: dict[int, list[Mapping[str, Any]]] = {}
    for seed in SEEDS:
        if seed not in by_seed:
            raise ValueError(f"Missing frozen seed {seed}")
        records = list(by_seed[seed])
        if len(records) != 24:
            raise ValueError(f"Seed {seed} has {len(records)} records, expected 24")
        records.sort(key=lambda item: int(item["index"]))
        if [int(item["index"]) for item in records] != list(range(24)):
            raise ValueError(f"Seed {seed} question indices are not contiguous")
        for record in records:
            if int(record.get("seed", seed)) != seed:
                raise ValueError(f"Record seed mismatch in {seed}")
            summary = record.get("summary")
            if not isinstance(summary, Mapping):
                raise ValueError("Record is missing summary")
            risk = summary.get("risk")
            within = summary.get("within")
            if not isinstance(risk, Mapping) or not isinstance(within, Mapping):
                raise ValueError("Record summary is missing risk or within fields")
            for method in METHODS:
                _finite(risk[method], f"R_{method}")
            for m in PREFIXES:
                _finite(within[str(m)], f"W_{m}")
            for key in ("B",):
                _finite(summary[key], key)
            if record.get("cost") is not None and not isinstance(record["cost"], Mapping):
                raise ValueError("Record cost must be a mapping")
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
    baseline = result["R_MC6"]
    for m in PREFIXES[1:]:
        result[f"reduction_C{m}_vs_MC6"] = (
            1.0 - result[f"R_C{m}"] / baseline if baseline > 0 else np.nan)
    return result


def _metric_names() -> list[str]:
    return ([f"R_{method}" for method in METHODS] + ["B"]
            + [f"W_{m}" for m in PREFIXES]
            + [f"cross_{m}" for m in PREFIXES]
            + [f"reduction_C{m}_vs_MC6" for m in PREFIXES[1:]])


def _mean_ci(values: Sequence[float]) -> tuple[float | None, float | None, int]:
    array = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(array)
    array = array[valid]
    if not len(array):
        return None, None, 0
    low, high = np.quantile(array, [0.025, 0.975], method="linear")
    return float(low), float(high), int(len(array))


def _bootstrap(metrics: dict[int, np.ndarray], seed_values: dict[int, np.ndarray],
               metric_names: Sequence[str]) -> tuple[list[dict[str, Any]], dict[str, dict[Any, list[float]]], np.ndarray]:
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    draws = rng.integers(0, 24, size=(BOOTSTRAP_DRAWS, 3, 24), dtype=np.int64)
    values: dict[str, dict[Any, list[float]]] = {
        name: {seed: [] for seed in SEEDS} | {"POOLED": []}
        for name in metric_names
    }
    rows: list[dict[str, Any]] = []
    for draw_index, picks in enumerate(draws):
        selected: dict[int, dict[str, float]] = {}
        for seed_index, seed in enumerate(SEEDS):
            selected[seed] = {}
            for name in metric_names:
                value = float(np.mean(seed_values[seed][name][picks[seed_index]]))
                if np.isfinite(value):
                    values[name][seed].append(value)
                selected[seed][name] = value
        pooled = {name: float(np.mean([selected[seed][name] for seed in SEEDS]))
                  for name in metric_names}
        w0 = pooled["W_0"]
        for m in PREFIXES:
            ratio = pooled[f"W_{m}"] / w0 if w0 > 0 else np.nan
            pooled[f"ratio_{m}"] = ratio
            pooled[f"deviation_{m}"] = ratio - 1.0 / (m + 1) if np.isfinite(ratio) else np.nan
        for m in PREFIXES:
            for seed in SEEDS:
                seed_w0 = selected[seed]["W_0"]
                ratio = selected[seed][f"W_{m}"] / seed_w0 if seed_w0 > 0 else np.nan
                selected[seed][f"ratio_{m}"] = ratio
                selected[seed][f"deviation_{m}"] = (
                    ratio - 1.0 / (m + 1) if np.isfinite(ratio) else np.nan)
        # ``ratio_*`` and ``deviation_*`` are derived within each paired draw.
        for name, value in pooled.items():
            if name not in values:
                values[name] = {seed: [] for seed in SEEDS} | {"POOLED": []}
            if np.isfinite(value):
                values[name]["POOLED"].append(float(value))
        for m in PREFIXES:
            for seed in SEEDS:
                for suffix in ("ratio", "deviation"):
                    name = f"{suffix}_{m}"
                    value = selected[seed][name]
                    if name not in values:
                        values[name] = {s: [] for s in SEEDS} | {"POOLED": []}
                    if np.isfinite(value):
                        values[name][seed].append(float(value))
        rows.extend(
            dict(draw=draw_index, metric=name,
                 **{f"seed_{seed}": selected[seed].get(name) for seed in SEEDS},
                 pooled=pooled.get(name))
            for name in list(metric_names) +
            [f"ratio_{m}" for m in PREFIXES] +
            [f"deviation_{m}" for m in PREFIXES]
        )
    return rows, values, draws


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

    bootstrap_rows, bootstrap_values, draws = _bootstrap(seed_values, seed_values, metric_names)
    bootstrap_fields = ["draw", "metric"] + [f"seed_{seed}" for seed in SEEDS] + ["pooled"]
    hashes["bootstrap.csv"] = _write_csv(output / "bootstrap.csv", bootstrap_fields, bootstrap_rows)

    point = {name: {seed: float(np.mean(seed_values[seed][name])) for seed in SEEDS}
             for name in metric_names}
    metric_rows = []
    all_names = metric_names + [f"ratio_{m}" for m in PREFIXES] + [f"deviation_{m}" for m in PREFIXES]
    pooled_values: dict[str, float | None] = {}
    for name in metric_names:
        pooled_values[name] = float(np.mean([point[name][seed] for seed in SEEDS]))
    for m in PREFIXES:
        w0 = pooled_values["W_0"]
        ratio = pooled_values[f"W_{m}"] / w0 if w0 > 0 else None
        pooled_values[f"ratio_{m}"] = ratio
        pooled_values[f"deviation_{m}"] = ratio - 1.0 / (m + 1) if ratio is not None else None
        for seed in SEEDS:
            sw0 = point["W_0"][seed]
            point.setdefault(f"ratio_{m}", {})[seed] = point[f"W_{m}"][seed] / sw0 if sw0 > 0 else None
            point.setdefault(f"deviation_{m}", {})[seed] = (
                point[f"ratio_{m}"][seed] - 1.0 / (m + 1)
                if point[f"ratio_{m}"][seed] is not None else None)

    for name in all_names:
        for seed in (*SEEDS, "POOLED"):
            samples = np.asarray(bootstrap_values.get(name, {}).get(seed, []), dtype=np.float64)
            low, high, valid = _mean_ci(samples)
            estimate = pooled_values.get(name) if seed == "POOLED" else point.get(name, {}).get(seed)
            sd = None
            if seed == "POOLED" and name in point:
                values_for_sd = [point[name].get(s) for s in SEEDS]
                if all(value is not None and np.isfinite(value) for value in values_for_sd):
                    sd = float(np.std(values_for_sd, ddof=1))
            reference = (1.0 / (int(name.split("_")[1]) + 1)
                         if name.startswith("ratio_") else
                         0.0 if name.startswith("deviation_") else None)
            metric_rows.append(dict(metric=name, seed=seed, estimate=estimate,
                                    pooled_equal_seed=pooled_values.get(name),
                                    across_seed_sd=sd, ci_low=low, ci_high=high,
                                    bootstrap_valid=valid, reference=reference))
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
