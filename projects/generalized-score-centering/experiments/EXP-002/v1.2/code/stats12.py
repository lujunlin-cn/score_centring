"""EXP-002 v1.2 analysis of verified, sealed group receipts.

Reproduce by calling summarize(rows, Path("analysis")) on the verified rows
from all seeds and both phases. The output directory must be new. For a
numerically qualified verdict, numerical_margin must bound absolute gain
errors for the primary endpoint, its interval endpoints, seed and delete-one
gains. Shared end-to-end timings cannot establish matched wall-clock speed.

From code/ run python -m unittest -v test_stats12 for independent checks.
To replay bootstrap.csv, use NumPy PCG64(20261216) to draw 5000 x 3 x 32
int64 indices with replacement in [0, 32), in draw/seed/group order.
For each draw average complete paired rows within seed and average these
three means equally before taking each gain. The indices SHA uses C-order
little-endian signed 64-bit integers. Blank CSV fields and nulls denote
unavailable or undefined values. Costs are summed once per group, per-model
payloads are recorded per replica, and all constant-reward groups count.
"""

import csv
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from input12 import SEEDS, cases

METHODS = ("L0", "MC", "P", "G", "Ptail", "J", "C24", "C32", "MC24", "MC32", "TOP32")
LABELS = ("L0", *(f"{name}.{i}" for name in METHODS if name not in ("L0", "P", "TOP32")
                 for i in range(2)), "TOP32.0")
PAIRS = (("G", "MC"), ("C24", "MC24"), ("C32", "MC32"),
         ("P", "MC"), ("Ptail", "MC"), ("J", "MC"), ("TOP32", "MC"),
         ("MC24", "MC"), ("MC32", "MC"))
NAMES = tuple(f"{a}_vs_{b}" for a, b in PAIRS)
PHASES = {"cal": 8, "confirm": 32}
DRAWS = 5000
RNG_SEED = 20261216
TIMES = ("elapsed_s", "sample_s", "gram_s")


def _check_payload(actual, count):
    expected = {name: width * count for name, width in
                (("MC", 4), ("P", 12), ("G", 4), ("Ptail", 12), ("J", 12),
                 ("C24", 3), ("C32", 4), ("TOP32", 32 * 12))}
    for bits in (24, 32):
        ids = bits * count // 18
        expected[f"MC{bits}"] = (18 * ids + 7) // 8
    for name, size in expected.items():
        if type(actual.get(name)) is not int or actual[name] != size:
            raise ValueError(f"Unexpected single-replica payload for {name}")
    if "L0" in actual and (type(actual["L0"]) is not int or actual["L0"] < 0):
        raise ValueError("Invalid L0 byte count")


def _measure(row):
    rewards, lengths = row["rewards"], row["lengths"]
    if len(rewards) != 8 or any(type(r) is not int or r not in (0, 1) for r in rewards):
        raise ValueError("Expected eight binary rewards")
    if (len(lengths) != 8 or any(type(n) is not int or not 1 <= n <= 1024 for n in lengths)
            or type(row["valid_tokens"]) is not int or sum(lengths) != row["valid_tokens"]):
        raise ValueError("Invalid response lengths or token count")
    if any(not math.isfinite(row[k]) or row[k] < 0 for k in TIMES):
        raise ValueError("Invalid group timing")
    _check_payload(row["payload_bytes"], row["valid_tokens"])
    labels = row["labels"]
    gram = np.asarray(row["gram"], dtype=np.float64)
    if (sorted(labels) != sorted(LABELS) or gram.shape != (len(LABELS), len(LABELS))
            or not np.isfinite(gram).all() or np.any(gram.diagonal() < 0)):
        raise ValueError("Invalid full-parameter Gram matrix or labels")
    if len(set(rewards)) == 1 and np.any(gram):
        raise ValueError("Constant rewards require an exactly zero Gram")
    scale = float(np.abs(gram).max())
    if scale:
        normalized = gram / scale
        if (np.max(np.abs(normalized - normalized.T)) > 1e-9
                or np.linalg.eigvalsh(normalized)[0] < -1e-9):
            raise ValueError("Gram is asymmetric or indefinite")
    truth = labels.index("L0")
    metrics = np.zeros((len(METHODS), 3))
    for i, method in enumerate(METHODS[1:], start=1):
        name = "MC" if method == "P" else method
        first = labels.index(f"{name}.0")
        second = first if name == "TOP32" else labels.index(f"{name}.1")
        mse = 0.5 * gram[first, first] + 0.5 * gram[second, second]
        bias2 = 0.5 * gram[first, second] + 0.5 * gram[second, first]
        metrics[i] = mse, bias2, mse - bias2
    if not np.isfinite(metrics).all():
        raise ValueError("Non-finite per-group risk")
    return metrics, float(gram[truth, truth])


def _gains(mse):
    """Ratios of aggregated risks; the leading dimensions may include resamples."""
    candidate = mse[..., [METHODS.index(a) for a, _ in PAIRS]]
    baseline = mse[..., [METHODS.index(b) for _, b in PAIRS]]
    ratio = np.full_like(candidate, np.nan)
    with np.errstate(over="ignore"):
        np.divide(candidate, baseline, out=ratio, where=baseline > 0)
    return 1.0 - ratio


def _number(value):
    return float(value) if np.isfinite(value) else None


def _relative(mse, reference_norm2):
    # Divide the two means at the reporting level, even for zero-reward strata.
    return _number(float(mse) / float(reference_norm2)) if reference_norm2 > 0 else None


def _interval(values):
    valid = values[np.isfinite(values)]
    if not valid.size:
        return None
    return np.percentile(valid, [2.5, 97.5], method="linear").tolist()


def _bootstrap(values):
    # One paired index for all methods, replicas and the three risk components.
    rng = np.random.Generator(np.random.PCG64(RNG_SEED))
    n = PHASES["confirm"]
    indices = rng.integers(n, size=(DRAWS, len(SEEDS), n), dtype=np.int64)
    checksum = hashlib.sha256(indices.astype("<i8", copy=False).tobytes()).hexdigest()
    average = sum(seed_values[indices[:, i]].mean(axis=1)
                  for i, seed_values in enumerate(values)) / len(SEEDS)
    return average, checksum


def _sensitivity(values, rows):
    # Delete a group within its stratum. Each retained seed still has weight 1/3.
    seed_mse = np.array([v[:, :, 0].mean(axis=0) for v in values])
    excluded_seeds, excluded_groups = [], []
    for i, seed in enumerate(SEEDS):
        others = np.delete(seed_mse, i, axis=0)
        excluded_seeds.append((seed, _gains(others.mean(axis=0))))
        for j, row in enumerate(rows[i]):
            retained = np.delete(values[i][:, :, 0], j, axis=0).mean(axis=0)
            gains = _gains((others.sum(axis=0) + retained) / len(SEEDS))
            excluded_groups.append((seed, row, gains))
    return excluded_seeds, excluded_groups


def _classify(endpoint, margin):
    low, high = endpoint["ci95"]
    if high + margin < 0:
        return "REVERSE"
    if high - margin >= 0 and high + margin < .05:
        return "BELOW_TARGET"
    seed_gains = endpoint["seed_gains"]
    if (low - margin > .05 and sum(g > margin for g in seed_gains) >= 2
            and min(endpoint["leave_one_seed"]) > margin):
        return "SUPPORTED"
    return "UNRESOLVED"


def _decision(endpoint, coverage, margin):
    reasons = []
    if not all(record["complete"] for record in coverage):
        reasons.append("incomplete_coverage")
    if any(r["mixed"] < 8 for r in coverage if r["phase"] == "confirm"):
        reasons.append("insufficient_mixed_groups")
    if (endpoint["gain"] is None or None in endpoint["seed_gains"]
            or None in endpoint["leave_one_seed"] or endpoint["invalid_group_deletions"]):
        reasons.append("invalid_denominator")
    if endpoint["valid_resamples"] < 4750:
        reasons.append("insufficient_valid_resamples")
    nominal = "UNRESOLVED" if reasons else _classify(endpoint, 0.)
    decision = nominal
    if not reasons and nominal == "UNRESOLVED":
        reasons.append("interval_or_seed_criteria")
    if margin is None:
        decision = "UNRESOLVED"
        reasons.append("numerical_review_pending")
    elif nominal != "UNRESOLVED" and _classify(endpoint, margin) != nominal:
        decision = "UNRESOLVED"
        reasons.append("numerically_sensitive")
    return dict(statistical_decision=nominal, decision=decision, reasons=reasons,
                numerical_margin=margin)


def _write_csv(path, columns, records):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(records)


def _payload_sums(rows):
    return {name: sum(row["payload_bytes"][name] for row in rows)
            if rows and all(name in row["payload_bytes"] for row in rows) else None
            for name in METHODS}


def _method_rows(phase, strata, seed_means, seed_norms, bootstrap):
    for i, method in enumerate(METHODS):
        for j, seed in enumerate(SEEDS):
            if strata[j]:
                yield (phase, seed, method, len(strata[j]), seed_norms[j],
                       *seed_means[j, i], _relative(seed_means[j, i, 0], seed_norms[j]), *([None] * 9))
        if all(strata):
            spread = seed_means[:, i].std(axis=0, ddof=1)
            bounds = [None] * 6
            if bootstrap is not None:
                bounds = [x for k in range(3) for x in _interval(bootstrap[:, i, k])]
            norm = np.mean(seed_norms)
            risk = seed_means[:, i].mean(axis=0)
            yield (phase, "all", method, sum(map(len, strata)), norm,
                   *risk, _relative(risk[0], norm), *spread, *bounds)


def summarize(rows, out, *, numerical_margin=None):
    """Write auditable statistics into a new directory and return the JSON summary."""
    if numerical_margin is not None and (not math.isfinite(numerical_margin) or numerical_margin < 0):
        raise ValueError("Invalid absolute gain error bound")
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    expected = {(phase, seed, index): question["semantic_id"]
                for phase in PHASES for seed in SEEDS
                for index, question in enumerate(cases(seed, phase))}
    records = {}
    for row in rows:
        key = row["phase"], row["seed"], row["index"]
        if (type(row["index"]) is not int or type(row["seed"]) is not int or key not in expected
                or expected[key] != row["semantic_id"] or key in records):
            raise ValueError("Duplicate or unexpected question identity")
        records[key] = row
    coverage, groups, costs, methods, sensitivity, draws = [], [], [], [], [], []
    summary = dict(status="COMPLETE" if len(records) == len(expected) else "PARTIAL",
                   groups=len(records), planned_groups=len(expected), coverage=coverage,
                   comparisons={}, equal_wall_clock="UNRESOLVED",
                   cost_scope="Group times sum within each stratum. Payloads are per replica.",
                   seed_order=list(SEEDS),
                   bootstrap=dict(generator="PCG64", seed=RNG_SEED, draws=0, indices_sha256=None))
    for phase, count in PHASES.items():
        strata, values, norms = [], [], []
        for seed in SEEDS:
            selected = [records[phase, seed, i] for i in range(count) if (phase, seed, i) in records]
            strata.append(selected)
            coverage.append(dict(phase=phase, seed=seed, planned=count, observed=len(selected),
                                 complete=len(selected) == count,
                                 missing=[i for i in range(count) if (phase, seed, i) not in records],
                                 mixed=sum(len(set(r["rewards"])) > 1 for r in selected),
                                 correct=sum(sum(r["rewards"]) for r in selected),
                                 responses=8 * len(selected),
                                 valid_tokens=sum(r["valid_tokens"] for r in selected),
                                 payload_totals=_payload_sums(selected),
                                 **{k: math.fsum(r[k] for r in selected) for k in TIMES}))
            risks, truth_norms = [], []
            for row in selected:
                risk, norm = _measure(row)
                risks.append(risk)
                truth_norms.append(norm)
                identity = (phase, seed, row["index"], row["semantic_id"])
                costs.append((*identity, sum(row["rewards"]), row["valid_tokens"],
                              *(row[k] for k in TIMES), *(row["payload_bytes"].get(m) for m in METHODS)))
                for method, triple in zip(METHODS, risk):
                    groups.append((*identity, method, norm, *triple, _relative(triple[0], norm)))
            values.append(np.asarray(risks, dtype=np.float64))
            norms.append(truth_norms)

        full = all(len(s) == count for s in strata)
        bootstrap = None
        dropped_seeds, dropped_groups = [], []
        if full and phase == "confirm":
            bootstrap, checksum = _bootstrap(values)
            summary["bootstrap"].update(draws=DRAWS, indices_sha256=checksum)
            dropped_seeds, dropped_groups = _sensitivity(values, strata)
            for seed, gains in dropped_seeds:
                sensitivity.append(("seed", seed, None, None, *map(_number, gains)))
            for seed, row, gains in dropped_groups:
                sensitivity.append(("group", seed, row["index"], row["semantic_id"], *map(_number, gains)))
        seed_means = np.array([v.mean(axis=0) if len(v) else np.full((len(METHODS), 3), np.nan)
                               for v in values])
        aggregate = seed_means.mean(axis=0)
        seed_norms = [float(np.mean(n)) if n else math.nan for n in norms]
        methods.extend(_method_rows(phase, strata, seed_means, seed_norms, bootstrap))

        estimates = _gains(aggregate[:, 0])
        seed_gains = _gains(seed_means[:, :, 0])
        boot_gains = _gains(bootstrap[:, :, 0]) if bootstrap is not None else np.empty((0, len(PAIRS)))
        draws.extend((i, *map(_number, gains)) for i, gains in enumerate(boot_gains))
        comparisons = {}
        for j, name in enumerate(NAMES):
            delete_groups = [gains[j] for _, _, gains in dropped_groups]
            valid = [float(g) for g in delete_groups if np.isfinite(g)]
            comparisons[name] = dict(
                gain=_number(estimates[j]), seed_gains=list(map(_number, seed_gains[:, j])),
                seed_sd=_number(seed_gains[:, j].std(ddof=1)) if np.isfinite(seed_gains[:, j]).all() else None,
                ci95=_interval(boot_gains[:, j]), valid_resamples=int(np.isfinite(boot_gains[:, j]).sum()),
                leave_one_seed=[_number(gains[j]) for _, gains in dropped_seeds],
                leave_one_group_range=[min(valid), max(valid)] if valid else None,
                invalid_group_deletions=len(delete_groups) - len(valid))
        summary["comparisons"][phase] = comparisons

    summary["primary"] = _decision(summary["comparisons"]["confirm"]["G_vs_MC"], coverage,
                                   numerical_margin)
    summary["payload_totals"] = _payload_sums(list(records.values()))
    summary["total_valid_tokens"] = sum(c["valid_tokens"] for c in coverage)
    summary["full_row_equivalent_bytes"] = summary["total_valid_tokens"] * 151936 * 4
    summary["budget_comparisons"] = ["G_vs_MC", "C24_vs_MC24", "C32_vs_MC32"]
    identity = ("phase", "seed", "index", "semantic_id")
    risk_columns = ("reference_norm2", "mse", "bias2", "variance", "mse_over_l0_energy")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as stage:
        folder = Path(stage) / "analysis"
        folder.mkdir()
        _write_csv(folder / "groups.csv", (*identity, "method", *risk_columns), groups)
        _write_csv(folder / "costs.csv", (*identity, "correct", "valid_tokens", *TIMES,
                                         *(f"{m}_bytes" for m in METHODS)), costs)
        quantities = risk_columns[1:4]
        _write_csv(folder / "metrics.csv", ("phase", "seed", "method", "groups", *risk_columns,
                                           *(f"{q}_seed_sd" for q in quantities),
                                           *(f"{q}_ci_{end}" for q in quantities
                                             for end in ("low", "high"))), methods)
        _write_csv(folder / "sensitivity.csv", ("delete", "seed", "index", "semantic_id", *NAMES),
                   sensitivity)
        _write_csv(folder / "bootstrap.csv", ("draw", *NAMES), draws)
        data = json.dumps(summary, sort_keys=True, indent=2, allow_nan=False)
        (folder / "summary.json").write_text(data + "\n", encoding="utf-8", newline="\n")
        folder.rename(out)
    return summary
