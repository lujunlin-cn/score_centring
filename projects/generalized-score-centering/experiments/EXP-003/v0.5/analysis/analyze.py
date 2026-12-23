"""Offline readout of sealed EXP-003 v0.5 seeds, without model or accelerator access.

Run python -B analysis/analyze.py --input RUN --release SHA256 --output NEW.
RUN contains the three seed directories. SHA256 is the execution freeze's
manifest digest. Incomplete coverage yields only a PARTIAL inventory.
"""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from receipts import GROUPS, SEEDS, TIMES, WIDTHS, read_run
from stats17 import DRAWS, RNG_SEED, _comparison, _number, _primary


INDEX_SHA = "c0729baaca4e8baec535206dbd903cf4f8f348c8cb948343484c2ccbbc96bc57"
ID = ("seed", "index", "split_index", "semantic_id")
PATHS = {"direct": ("C23", "MC6"), "difference": ("DC23", "DMC6")}
METHODS = ("L0", "TOP32", "TOP128", "MC6", "C23", "U", "DMC6", "DC23")


def bootstrap_indices():
    indices = np.random.Generator(np.random.PCG64(RNG_SEED)).integers(
        GROUPS, size=(DRAWS, len(SEEDS), GROUPS), dtype=np.int64)
    if sha256(indices.astype("<i8", copy=False).tobytes()).hexdigest() != INDEX_SHA:
        raise ValueError("Frozen PCG64 bootstrap index digest mismatch")
    return indices


def _ratio(numerator, denominator):
    result = np.full_like(denominator, np.nan, dtype=np.float64)
    return np.divide(numerator, denominator, out=result, where=denominator > 0)


def _statistics(means):
    """Inputs are paired averages of squared errors over the selected sample."""
    fields = {name: means[..., i] for i, name in enumerate((*METHODS, "W_M", "W_C"))}
    for candidate, baseline in PATHS.values():
        fields[f"{candidate}_vs_{baseline}"] = _ratio(
            fields[baseline] - fields[candidate], fields[baseline])
    fields["d"] = fields["W_C"] - fields["W_M"] / 24
    fields["within_ratio"] = _ratio(fields["W_C"], fields["W_M"])
    fields["ratio_minus_target"] = fields["within_ratio"] - 1 / 24
    return fields


def _deletions(values, rows):
    means = values.mean(axis=1)
    for s, seed in enumerate(SEEDS):
        others = np.delete(means, s, axis=0)
        yield dict(delete="seed", seed=seed, index=None, split_index=None, semantic_id=None), others.mean(axis=0)
        for i in range(GROUPS):
            # Keep the remaining 23 questions at one full seed's weight.
            retained = means.copy()
            retained[s] = np.delete(values[s], i, axis=0).mean(axis=0)
            row = rows[s * GROUPS + i]
            yield dict(delete="group", **{key: row[key] for key in ID}), retained.mean(axis=0)


def _numbers(fields, i=None):
    return {name: _number(value if i is None else value[i]) for name, value in fields.items()}


def _write(folder, name, rows, columns=None):
    with (folder / name).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns or list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _worst(rows):
    for path, (candidate, baseline) in PATHS.items():
        errors = np.array([[r["mse"][baseline], r["mse"][candidate]] for r in rows])
        gains = _ratio(errors[:, 0] - errors[:, 1], errors[:, 0])
        for rank, i in enumerate(np.argsort(errors[:, 0] - errors[:, 1], kind="stable")[:5], 1):
            yield dict(path=path, rank=rank, **{k: rows[i][k] for k in ID},
                       baseline_mse=errors[i, 0], candidate_mse=errors[i, 1],
                       reduction=errors[i, 0] - errors[i, 1], gain=_number(gains[i]))


def _estimates(rows, coverage, folder):
    values = np.array([[*(r["mse"][k] for k in METHODS), r["W_M"], r["W_C"]] for r in rows])
    values = values.reshape(len(SEEDS), GROUPS, -1)
    seed_means = values.mean(axis=1)
    by_seed = _statistics(seed_means)
    observed = _statistics(seed_means.mean(axis=0))
    # One index array selects entire rows, including within-set and Top-k data.
    draws = values[np.arange(len(SEEDS))[:, None], bootstrap_indices()]
    bootstrap = _statistics(draws.mean(axis=2).mean(axis=1))
    keys, deleted = zip(*_deletions(values, rows))
    sensitivity = _statistics(np.stack(deleted))
    _write(folder, "bootstrap.csv", (dict(draw=i, **_numbers(bootstrap, i)) for i in range(DRAWS)),
           ("draw", *bootstrap))
    _write(folder, "sensitivity.csv", [{**k, **_numbers(sensitivity, i)} for i, k in enumerate(keys)])
    _write(folder, "worst.csv", list(_worst(rows)))

    comparisons, stats, metrics = {}, {}, []
    for name, estimate in observed.items():
        # Reuse the audited v1.5 estimator of seed SD, conditional percentile
        # intervals, valid draw counts, and deletion diagnostics.
        summary = _comparison(estimate, by_seed[name], bootstrap[name],
                              [(key["delete"], x) for key, x in zip(keys, sensitivity[name])])
        if "_vs_" in name:
            comparisons[name] = summary
        lo, hi = summary["ci95"] or (None, None)
        stats[name] = dict(estimate=_number(estimate), seeds=summary["seed_gains"],
                           seed_sd=summary["seed_sd"], ci95=summary["ci95"],
                           valid_resamples=summary["valid_resamples"],
                           invalid_resamples=summary["invalid_resamples"],
                           leave_one_seed=summary["leave_one_seed"],
                           leave_one_group_range=summary["leave_one_group_range"],
                           invalid_group_deletions=summary["invalid_group_deletions"])
        metrics.append(dict(metric=name, **{str(s): _number(x) for s, x in zip(SEEDS, by_seed[name])},
                            estimate=_number(estimate), seed_sd=summary["seed_sd"], lower95=lo, upper95=hi,
                            valid_resamples=summary["valid_resamples"], invalid_resamples=summary["invalid_resamples"]))
    _write(folder, "metrics.csv", metrics)
    primary = _primary("confirmation", True, comparisons, coverage)
    stability = {}
    for name in ("MC6", "DMC6", "W_M"):
        denominator = bootstrap[name]
        positive = denominator[denominator > 0]
        stability[name] = dict(minimum_seed=float(np.min(by_seed[name])),
                               minimum_deletion=float(np.min(sensitivity[name])),
                               minimum_positive_draw=float(positive.min()) if positive.size else None,
                               zero_draws=int(np.count_nonzero(denominator == 0)))
    return dict(statistics=stats, primary=primary, denominators=stability,
                bootstrap=dict(draws=DRAWS, seed=RNG_SEED, generator="PCG64", indices_sha256=INDEX_SHA))


def _diagnostics(rows, folder):
    groups, identities, costs = [], [], []
    for row in rows:
        key = {k: row[k] for k in ID}
        n = row["valid_tokens"]
        groups.append(dict(**key, valid_tokens=n, correct=row["correct"], mixed=row["mixed"],
                           max_probability_error=row["max_probability_error"], row_sha256=row["row_sha256"],
                           reference_norm2=row["reference_norm2"], **row["mse"],
                           W_M=row["W_M"], W_C=row["W_C"]))
        identities.extend({**key, **check} for check in row["diagnostics"])
        per_replica = {f"{name}_bytes": width*n for name, width in WIDTHS.items()}
        costs.append(dict(**key, valid_tokens=n, **per_replica, **row["cost"]))
    if len(identities) != 288:
        raise ValueError("Expected 288 Gram identities")
    _write(folder, "groups.csv", groups)
    _write(folder, "diagnostics_gram.csv", identities)
    _write(folder, "reversals.csv", [r for r in identities if r["mse_reduction"] < 0], list(identities[0]))
    _write(folder, "costs.csv", costs)
    cost_sums = {k: math.fsum(r[k] for r in costs) if k in TIMES else sum(r[k] for r in costs)
                 for k in costs[0] if k not in ID}
    path_mse = {k: math.fsum(r[k] for r in identities if r["path"] == "direct") / (2 * len(rows))
                for k in ("mc6_path_distance2", "c23_path_distance2")}
    return dict(identity_checks=len(identities),
                max_identity_roundoff=max(abs(r["identity_roundoff"]) for r in identities),
                max_probability_error=max(r["max_probability_error"] for r in rows),
                path_distance2=path_mse, cost_totals=cost_sums,
                reversals={p: sum(r["path"] == p and r["mse_reduction"] < 0 for r in identities)
                           for p in PATHS})


def _report(summary):
    lines = ["# Qwen3-14B · EXP-003 v0.5", "", f"Status **{summary['status']}**",
             f"Primary decision **{summary['primary']['decision']}**", "",
             "## Confirmation coverage", "",
             "| Seed | Observed | Mixed | Correct | Final seal |", "|---|---:|---:|---:|---|"]
    for c in summary["coverage"]:
        lines.append(f"| {c['seed']} | {c['observed']} | {c['mixed']} | {c['correct']} | {c['complete']} |")
    if summary["status"] == "PARTIAL":
        return "\n".join(lines + ["", "Inference requires three complete 24-question blocks."]) + "\n"
    lines.extend(["", "## Estimates", "",
                  "Three disjoint blocks share the same original weights. Intervals resample questions within blocks.",
                  "A gain is one minus the ratio of pooled to original MSE. Each MSE averages squared errors over replicas first.",
                  "The two Top-k errors are measured against the full-vocabulary gradient under equal model weights.",
                  "U uses additional information for diagnosis. The within-set ratio compares W_C with W_M.",
                  "The ideal residual fraction 1/24 provides a reference only. The interval does not establish equivalence.",
                  "", "| Quantity | Estimate | Seed SD | 95% interval | Valid draws |", "|---|---:|---:|---|---:|"])
    for name, values in summary["statistics"].items():
        lines.append(f"| {name} | {values['estimate']} | {values['seed_sd']} | {values['ci95']} | {values['valid_resamples']} |")
    lines.extend(["", "## Diagnostics and costs", "",
                  f"Direct and difference paths gave {summary['primary']['path_decisions']}.",
                  f"Decision flags {summary['primary']['reasons']}.",
                  f"Replica error increases {summary['reversals']}.",
                  f"Maximum absolute Gram identity residual {summary['max_identity_roundoff']}.",
                  f"Mean squared discrepancy between paths {summary['path_distance2']}.",
                  "Both paths may share rounding errors. An absolute numerical error bound remains unknown.",
                  "Each method's byte column counts one replica per valid token. Wire bytes include the audit replica.",
                  "The oracle and the dense FP32 equivalent are accounted separately. Decode, backward and Gram times sum workers.",
                  "These observations concern gradient reconstruction at fixed weights. Independent result review is pending."])
    return "\n".join(lines) + "\n"


def summarize(source, output, release):
    source, output = Path(source), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    (run, revision), coverage, records = read_run(source, release)
    complete = all(c["complete"] for c in coverage)
    summary = dict(protocol="EXP-003/v0.5", run=run, release=release, git_sha=revision, updates=0,
                   phase="confirmation", status="COMPLETE" if complete else "PARTIAL",
                   groups=len(records), coverage=coverage,
                   primary=dict(decision="UNRESOLVED", reasons=["incomplete_coverage"]), bootstrap=dict(draws=0))
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp) / "analysis"
        folder.mkdir()
        if complete:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                summary.update(_diagnostics(records, folder))
                summary.update(_estimates(records, coverage, folder))
        summary["analysis_sha256"] = {p.name: sha256(p.read_bytes()).hexdigest()
                                      for p in sorted(folder.glob("*.csv"))}
        (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", "utf-8")
        (folder / "report.md").write_text(_report(summary), "utf-8")
        folder.rename(output)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--release", required=True, help="Frozen runner manifest SHA-256")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    outcome = summarize(args.input, args.output, args.release)
    print(outcome["status"], outcome["primary"]["decision"], outcome["groups"])
