"""TASK-043. Read the frozen RUN-002 H2 evidence, with no new sampling.

Pass the archived RUN-002 folder, or omit it to read the Git evidence in place.
Print JSON to stdout. No training or production statistics module is imported.
"""

import argparse
import gzip
import hashlib
import json
import math
import tarfile
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[1] / "runs/RUN-002"
ARCHIVE = RUN / "verification/archive"
HASHES_SHA = "73fceb04e9d20c7759847962381cbe6f8d4792adb3506c0b86dc5bafbb347508"
SEEDS = (2026121401, 2026121402, 2026121403)
REPEAT = np.array([0, 1, 8, 9])
METRICS = (
    "reward_weighted_cross",
    "cross_control",
    "b_local",
    "b_full",
    "b_mean",
    "b_zero",
    "cost_F_local",
    "cost_F_full",
    "cost_F_mean",
    "cost_F_zero",
    "cost_F_gap",
    "cost_L_local",
    "cost_L_full",
    "cost_L_mean",
    "cost_L_zero",
    "cost_L_gap",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify(data, expected):
    assert len(data) == expected["size"] and sha(data) == expected["sha256"], expected["path"]
    return json.loads(data)


def read_rows(source, manifest, seed):
    prefix = f"RUN-002/seeds/{seed}/diagnostics/"
    files = [prefix + f"{part}/row_{k:03d}.json" for part in ("cal", "hold") for k in range(8)]
    if source:
        payloads = {name: (source.parent / name).read_bytes() for name in files}
    else:
        with tarfile.open(ARCHIVE / f"evidence_{seed}.tar.gz", "r|gz") as archive:
            payloads = {item.name: archive.extractfile(item).read() for item in archive if item.name in files}
    rows = []
    for i, name in enumerate(files):
        doc = verify(payloads[name], manifest[name])
        row = doc["data"]
        wire = json.dumps(row, separators=(",", ":"), ensure_ascii=False, sort_keys=True)
        assert sha(wire.encode()) == doc["sha256"]
        assert row["binding"]["seed"] == seed and row["binding"]["index"] == i % 8
        assert row["binding"]["label"] == ("cal" if i < 8 else "hold")
        assert (row["local2"] is not None) == (i in REPEAT)
        rows.append(row)
    return rows


def position_audit(rows):
    matched = 0
    remaining = []
    total = 0
    known_sum, completion, full_sum, rewarded = [], [], [], []
    negative = []
    for row in rows:
        for i, trajectory in enumerate(row["trajectories"]):
            known = {}
            length = row["lengths"][i]
            total += length
            for key, result in (("positions", "local"), ("repeat_positions", "local2")):
                sites = trajectory[key]
                if row[result] is None:
                    assert not sites
                    continue
                assert len(sites) == min(4, length)
                for j, point in enumerate(sites):
                    start, end = j * length // len(sites), (j + 1) * length // len(sites)
                    index = point["position"]
                    assert start <= index < end and point["ht_weight"] == end - start
                    energy = point["local_energy"]
                    assert math.isfinite(energy) and energy >= 0
                    if index in known:
                        assert energy == known[index]
                        matched += 1
                    known[index] = energy
                weighted = math.fsum(p["local_energy"] * p["ht_weight"] for p in sites)
                assert weighted == row[result][i]
            missing = length - len(known)
            assert missing >= 2
            remaining.append(missing)
            # Every unobserved local squared norm is nonnegative. If only
            # the total vector and the observed gradients are constrained,
            # equalizing the missing vectors gives a feasible completion.
            f = row["gram"][i][i]
            observed = math.fsum(known.values())
            max_remaining_norm = math.sqrt(f) + math.fsum(math.sqrt(v) for v in known.values())
            known_sum.append(observed)
            completion.append(observed + max_remaining_norm**2 / missing)
            full_sum.append(f)
            rewarded.append(row["rewards"][i])
            if observed > f:
                negative.append(
                    {
                        "split": row["binding"]["label"],
                        "index": row["binding"]["index"],
                        "response": i,
                        "reward": rewarded[-1],
                        "semantic_id": row["semantic_id"],
                        "F": f,
                        "observed": observed,
                        "L1": row["local"][i],
                        "L2": row["local2"][i],
                    }
                )
    upper = np.dot(rewarded, np.subtract(full_sum, known_sum)) / math.fsum(full_sum)
    witness = np.dot(rewarded, np.subtract(full_sum, completion)) / math.fsum(full_sum)
    return {
        "shared_sites": matched,
        "min_unobserved": min(remaining),
        "tokens": total,
        "unique_observed": total - sum(remaining),
        "negative_by_observed_energy": negative,
        "x_upper": upper,
        "x_lower_for_equal_completion": witness,
    }


def block(r, f, local):
    assert 0 < r.mean() < 1 and np.min(f) > 0 and np.min(local) > 0
    full_opt = np.average(r, weights=f)
    local_opt = np.average(r, weights=local)
    x = np.sum(r * (f - local)) / f.sum()
    y = np.sum(f - local) / f.sum()
    np.testing.assert_allclose(full_opt - local_opt, x - local_opt * y, atol=1e-14)
    return {
        "b_full": full_opt,
        "b_local": local_opt,
        "b_mean": r.mean(),
        "F": f.mean(),
        "L": local.mean(),
        "reward_weighted_cross": x,
        "cross_control": y,
        "correct": int(r.sum()),
        "b_full_minus_local": full_opt - local_opt,
    }


def hold_costs(r, f, local, fit):
    values = {}
    for name, weights in (("F", f), ("L", local)):
        for key in ("local", "full", "mean", "zero"):
            baseline = 0.0 if key == "zero" else fit["b_" + key]
            values[f"cost_{name}_{key}"] = np.mean(weights * (r - baseline) ** 2)
        values[f"cost_{name}_gap"] = values[f"cost_{name}_local"] - values[f"cost_{name}_full"]
    return values


def repeat_stats(r, f, local, second):
    alternate = local.copy()
    alternate[REPEAT] = second
    error = alternate - local
    d1, d2 = (f - local)[REPEAT], (f - alternate)[REPEAT]
    # Conditional on the 128 responses, this estimates the contribution of the
    # 32 repeated responses alone to the HT variance of the linear contrast.
    partial_variance = np.sum((r * error) ** 2) / (2 * f.sum() ** 2)
    counts = {
        "response_flips": int(np.sum(d1 * d2 < 0)),
        "question_flips": int(np.sum(d1.sum(1) * d2.sum(1) < 0)),
        "correct_response_flips": int(np.sum(r[REPEAT] * (d1 * d2 < 0))),
        "repeated_correct": int(r[REPEAT].sum()),
    }
    used = block(r, f, alternate)
    return dict(
        **counts,
        rms_difference=np.sqrt(np.mean(error[REPEAT] ** 2)),
        mean_difference=error[REPEAT].mean(),
        partial_x_variance=partial_variance,
        x_if_repeated_sites_substituted=used["reward_weighted_cross"],
    )


def sensitivity(rows, r, f, local):
    # One change at a time. Keep the other split intact, refitting after each
    # calibration deletion. This is post hoc, never used for baseline selection.
    contributions = r[:8] * local[:8]
    winner = np.unravel_index(contributions.argmax(), contributions.shape)
    records = []
    for i in range(len(rows)):
        choice = np.arange(16)
        fit_mask = (choice < 8) & (choice != i)
        test_mask = (choice >= 8) & (choice != i)
        fit = block(r[fit_mask], f[fit_mask], local[fit_mask])
        cost = hold_costs(r[test_mask], f[test_mask], local[test_mask], fit)
        records.append(
            {
                "index": i % 8,
                "split": rows[i]["binding"]["label"],
                "b_full": fit["b_full"],
                "b_local": fit["b_local"],
                "cost_F_gap": cost["cost_F_gap"],
            }
        )
    return {
        "top_calibration_row": int(winner[0]),
        "top_response": int(winner[1]),
        "semantic_id": rows[winner[0]]["semantic_id"],
        "share_of_calibration_RL": contributions[winner] / contributions.sum(),
        "ht2_available": rows[winner[0]]["local2"] is not None,
        "after_removing_that_row": records[winner[0]],
        "minimum": min(records, key=lambda v: v["cost_F_gap"]),
        "maximum": max(records, key=lambda v: v["cost_F_gap"]),
    }


def analyze_seed(rows):
    r = np.array([row["rewards"] for row in rows], dtype=float)
    f = np.array([np.diag(row["gram"]) for row in rows])
    local = np.array([row["local"] for row in rows])
    second = np.array([rows[i]["local2"] for i in REPEAT])
    assert r.shape == f.shape == local.shape == (16, 8) and second.shape == (4, 8)
    assert np.isin(r, (0.0, 1.0)).all()
    fit = block(r[:8], f[:8], local[:8])
    test = block(r[8:], f[8:], local[8:])
    all_rows = block(r, f, local)
    costs = hold_costs(r[8:], f[8:], local[8:], fit)
    a, b, t = fit["b_local"], fit["b_full"], test["b_full"]
    separation = test["F"] * (a - b) ** 2
    interaction = 2 * test["F"] * (a - b) * (b - t)
    minimum = test["F"] * t * (1 - t)
    np.testing.assert_allclose(costs["cost_F_gap"], separation + interaction, rtol=1e-12)
    np.testing.assert_allclose(costs["cost_F_full"] - minimum, test["F"] * (b - t) ** 2, rtol=1e-12)
    from_zero = {}
    for key, optimal in (("L", test["b_local"]), ("F", t)):
        difference = costs[f"cost_{key}_local"] - costs[f"cost_{key}_zero"]
        np.testing.assert_allclose(difference, test[key] * a * (a - 2 * optimal), rtol=1e-12)
        from_zero[key] = difference
    error = {
        "full_empirical_minimum": minimum,
        "full_fit_excess": test["F"] * (b - t) ** 2,
        "local_fit_excess": test["F"] * (a - t) ** 2,
        "separation": separation,
        "interaction": interaction,
    }
    return {
        "cal": fit,
        "hold": test,
        "combined": all_rows,
        "costs": costs,
        "hold_decomposition": error,
        "change_from_zero": from_zero,
        "positions": position_audit(rows),
        "repeats": repeat_stats(r, f, local, second),
        "deletion": sensitivity(rows, r, f, local),
    }


def summarize(values):
    valid = values[np.isfinite(values)]
    return {
        "valid": len(valid),
        "bootstrap_sd": valid.std(ddof=1),
        "ci95": np.quantile(valid, [0.025, 0.975], method="linear").tolist(),
    }


def compare_archive(details, stats, bootstrap):
    assert bootstrap["draws"] == 5000
    intervals = {}
    labels = [str(seed) for seed in SEEDS]
    for label in labels:
        item = details[label]
        recorded = next(v for v in stats["seeds"] if str(v["seed"]) == label)
        for name in ("rms_difference", "mean_difference"):
            np.testing.assert_allclose(item["repeats"][name], recorded["ht_repeat"][name], rtol=1e-12)
    for name in METRICS:
        points = []
        for label in labels:
            if name.startswith("cost_"):
                points.append(details[label]["costs"][name])
            elif name.startswith("b_"):
                points.append(0.0 if name == "b_zero" else details[label]["cal"][name])
            else:
                points.append(details[label]["combined"][name])
        draws = np.array([bootstrap["seeds"][label][name] for label in labels], dtype=float)
        pooled = np.array(bootstrap["pooled"][name], dtype=float)
        assert draws.shape == (3, 5000) and pooled.shape == (5000,)
        np.testing.assert_allclose(draws.mean(axis=0), pooled, equal_nan=True, rtol=1e-12, atol=1e-10)
        for label, point, samples in zip(
            [*labels, "pooled"], [*points, np.mean(points)], [*draws, pooled], strict=True
        ):
            expected = stats["metrics"][name]
            if label != "pooled":
                expected = expected["seeds"][label]
            record = dict(value=point, **summarize(samples))
            for field, value in record.items():
                np.testing.assert_allclose(value, expected[field], rtol=1e-12, atol=1e-10)
            if label == "pooled":
                intervals[name] = record
            elif name in ("cost_F_gap", "cost_L_gap", "reward_weighted_cross"):
                details[label].setdefault("archived_intervals", {})[name] = record
    # Derived paired contrast from exactly the archived, refitted bootstrap vectors.
    paired = {}
    for key, left, right in (
        ("b_local_minus_full", "b_local", "b_full"),
        ("F_full_minus_mean", "cost_F_full", "cost_F_mean"),
    ):
        gap = np.subtract(
            np.array(bootstrap["pooled"][left], float), np.array(bootstrap["pooled"][right], float)
        )
        paired[key] = dict(value=intervals[left]["value"] - intervals[right]["value"], **summarize(gap))
    return intervals, paired


def run(source):
    file_bytes = (ARCHIVE / "hashes.json").read_bytes()
    assert sha(file_bytes) == HASHES_SHA
    manifest = {r["path"]: r for r in json.loads(file_bytes)["files"]}
    stats_meta = manifest["RUN-002/result/logs/statistics.json"]
    boot_meta = manifest["RUN-002/result/logs/bootstrap.json"]
    stats = verify((RUN / "logs/statistics.json").read_bytes(), stats_meta)
    if source:
        assert source.name == "RUN-002"
        assert verify((source / "logs/statistics.json").read_bytes(), stats_meta) == stats
        boot_bytes = (source / "logs/bootstrap.json").read_bytes()
    else:
        with gzip.open(RUN / "logs/bootstrap.json.gz", "rb") as f:
            boot_bytes = f.read()
    bootstrap = verify(boot_bytes, boot_meta)
    del boot_bytes
    rows = {str(seed): read_rows(source, manifest, seed) for seed in SEEDS}
    assert len({r["semantic_id"] for group in rows.values() for r in group}) == 48
    details = {seed: analyze_seed(group) for seed, group in rows.items()}
    pooled, paired = compare_archive(details, stats, bootstrap)
    repeat = [d["repeats"] for d in details.values()]
    nominal = pooled["cost_F_gap"]["value"]
    flips = sum(d["costs"]["cost_L_gap"] < 0 < d["costs"]["cost_F_gap"] for d in details.values())
    sensitivity = {}
    for seed, result in details.items():
        reference = result["costs"]["cost_F_gap"]
        deletion = result["deletion"]
        sensitivity[seed] = {
            name: nominal + (deletion[name]["cost_F_gap"] - reference) / 3
            for name in ("minimum", "maximum", "after_removing_that_row")
        }
    positions = [d["positions"] for d in details.values()]
    extra = dict(
        **paired,
        reversal_seeds=int(flips),
        x_upper=np.mean([p["x_upper"] for p in positions]),
        x_lower_for_equal_completion=np.mean([p["x_lower_for_equal_completion"] for p in positions]),
        repeated_correct=sum(r["repeated_correct"] for r in repeat),
        repeated_correct_flips=sum(r["correct_response_flips"] for r in repeat),
        response_flips=sum(r["response_flips"] for r in repeat),
        question_flips=sum(r["question_flips"] for r in repeat),
        repeated_subset_x_variance_component_sd=math.sqrt(sum(r["partial_x_variance"] for r in repeat)) / 3,
        x_with_repeated_sites_substituted=np.mean([r["x_if_repeated_sites_substituted"] for r in repeat]),
        pooled_F_gap_after_single_removal=sensitivity,
    )
    return {
        "task": "TASK-043",
        "status": "PASS",
        "archive_sha256": HASHES_SHA,
        "rows_checked": 48,
        "bootstrap_sha256": boot_meta["sha256"],
        "statistics_sha256": stats_meta["sha256"],
        "metrics_checked_per_group": len(METRICS),
        "frozen_pooled": pooled,
        "post_hoc": extra,
        "seeds": details,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions for the evidence checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_folder", nargs="?", type=Path)
    data = run(parser.parse_args().run_folder)
    print(json.dumps(data, indent=2, allow_nan=False))
