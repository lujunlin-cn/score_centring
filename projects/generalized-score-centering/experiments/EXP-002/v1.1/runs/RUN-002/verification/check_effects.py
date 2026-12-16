"""CPU cross-check of RUN-002 estimands from result files, journals and the source inventory.

python -B check_effects.py <RUN-002> <hashes.json>
"""
import argparse
from datetime import datetime, timedelta, timezone
import json
from math import fsum
import os
from pathlib import Path
import re
from statistics import fmean

import verify_run as v


def coefficients(rewards, weights):
    result = []
    for i, reward in enumerate(rewards):
        peers = [j for j in range(8) if j != i]
        total = fsum(weights[j] for j in peers)
        if total:
            baseline = fsum(weights[j] * rewards[j] for j in peers) / total
        else:
            baseline = fmean(rewards[j] for j in peers)
        result.append((reward - baseline) / 8)
    return result


def moments(row):
    gram = row["gram"]
    uniform = coefficients(row["rewards"], [1.0] * 8)
    full = coefficients(row["rewards"], [gram[i][i] for i in range(8)])
    proxy = coefficients(row["rewards"], row["proxy"])
    contrast = [p - u for p, u in zip(proxy, uniform, strict=True)]

    def product(x, y):
        return fsum(x[i] * y[j] * gram[i][j] for i in range(8) for j in range(8))

    return dict(base=product(uniform, uniform),
                delta_M=product(full, full) - product(uniform, uniform),
                delta_D=fsum((full[i]**2 - uniform[i]**2) * gram[i][i] for i in range(8)),
                uv=product(uniform, contrast), vv=product(contrast, contrast))


def effects(rows):
    # The three large-tier holdouts contain exactly 64 groups each.
    base = fsum(row["base"] for row in rows)
    d = fsum(row["delta_D"] for row in rows) / base
    g = fsum(row["delta_M"] for row in rows) / base
    return dict(d=d, g=g, r=g-d)


def log_timing(path):
    log = path.read_text(encoding="utf-8")
    segments = re.split("^CACHE .*|^EVAL .*", log, flags=re.M)
    phases = ("through_initial_replay", "cache_to_initial_eval", "initial_to_A32_eval",
              "A32_to_B32_eval", "after_B32_eval")
    warnings = {phase: segment.count("destroy rtModel failed, runtime result = 107004")
                for phase, segment in zip(phases, segments, strict=True)}
    return dict(sha256=v.sha(path), python_tracebacks=log.count("Traceback (most recent call last)"),
                destroy_107004=warnings)


def check_references(case, config, inventory):
    from runtime11 import digest
    from worker11 import _check_barrier

    seed = int(case.name)
    previous = digest([config, seed])
    for step in range(1, 33):
        index = v.read(case / "checkpoints" / f"step_{step:02d}.json")
        v.check(index["previous"] == previous and index["step"] == step, "Broken index chain")
        v.check(digest(index["update"]) == index["update_sha256"], "Update digest mismatch")
        previous = digest(index)
        for arm in ("A", "B"):
            name = f"seeds/{seed}/checkpoints/{index['directory']}/{arm}.pt"
            expected = index["arms"][arm]
            v.check(all(inventory[name][k] == expected[t] for k, t in (("size", "bytes"), ("sha256", "sha256"))),
                    f"Source inventory mismatch at {name}")
    _check_barrier(case.parents[1], "training", v.FREEZE, seed, previous)
    return previous


def replay_bootstrap(samples, folder, config, stats):
    import numpy as np
    import stats11

    replay = stats11.analyze(samples, error_bounds=config["error_bounds"])
    saved = v.read(folder / "logs/bootstrap.json")
    computed = replay["bootstrap"]
    v.check(replay["verdict"] == stats["verdict"], "Recomputed decisions differ")
    v.check(computed["draws"] == saved["draws"] == 5000, "Unexpected number of resamples")
    v.check(computed["shared"] == saved["shared"], "Shared evaluation indices changed")
    for before, after in zip(stats["seeds"], replay["seeds"], strict=True):
        v.check(before["index_hashes"] == after["index_hashes"], "Seed resampling indices changed")
    summary = dict(draws=5000, verdict_matches=True, index_hashes_match=True, groups={})
    for group in ("pooled", *map(str, config["seeds"])):
        original, repeated = (b[group] if group == "pooled" else b["seeds"][group] for b in (saved, computed))
        v.check(original.keys() == repeated.keys(), "Bootstrap metric set changed")
        changes = {}
        for key in original:
            a, b = (np.asarray(row[key], dtype=float) for row in (original, repeated))
            v.check(a.shape == b.shape == (5000,), "Draw vector shape changed")
            valid = np.isfinite(a)
            v.check(np.array_equal(valid, np.isfinite(b)), f"Valid bootstrap indices changed for {key}")
            changes[key] = float(np.max(np.abs(a[valid] - b[valid]), initial=0))
        largest = max(changes, key=changes.get)
        summary["groups"][group] = dict(
            metrics=len(changes), valid_masks_match=True, largest_difference_metric=largest,
            largest_absolute_difference=changes[largest],
            contrasts_max_abs={k: changes[k] for k in ("d", "g", "r", *stats11.GAIN)})
    return summary


def run(root, hashes):
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    release = Path(__file__).resolve().parents[3]
    config = v.freeze(root, release)
    from worker11 import retrieve

    inventory = v.weight_hashes(hashes)
    folder = root / "result"
    manifest = v.publication(root, config, {})
    stats = v.read(folder / "logs/statistics.json")
    attempt = root / "attempts" / manifest["attempt"]
    report = dict(
        task="TASK-038", run="EXP-002/v1.1/RUN-002",
        scope="Local CPU recomputation from the journal and the source SHA-256 inventory. "
              "Weight bytes on the destination require separate verification.",
        freeze=v.FREEZE, manifest=v.sha(folder / "run_manifest.json"), inventory=v.sha(hashes),
        verified_result_files=manifest["files"],
        finished=datetime.fromtimestamp(manifest["finished"], tz=timezone(timedelta(hours=8))).isoformat(),
        method="Compute leave-one-out coefficients by explicit peer exclusion, sum diagonal and all 64 matrix "
               "terms with math.fsum. Pool raw moments across seeds before scaling by M_U. Fit P shrinkage "
               "only on calibration groups. Count self-evaluation rewards directly.",
        seeds={}, worker_exit_observation="Sealed publication follows three zero worker poll values in "
               "job11.run_phase. Only the controller flow establishes process status. The per-worker logs also "
               "contain graph-destruction warnings.",
        verifier_sha256=v.sha(Path(v.__file__)), cross_check_sha256=v.sha(Path(__file__)))
    samples, combined = [], []
    for slot, seed in enumerate(config["seeds"]):
        case = root / "seeds" / str(seed)
        previous = check_references(case, config, inventory)
        updates = retrieve(case / "updates.json")
        sample = v.archived_diagnostics(root, seed, retrieve(case / "selection.json"), updates)
        samples.append(sample)
        cal = [moments(row) for row in sample["cal"]]
        hold = [moments(row) for row in sample["hold"]]
        v.check(len(cal) == 32 and len(hold) == 64, "Incomplete large-tier journal")
        combined.extend(hold)
        denom = fsum(row["vv"] for row in cal)
        lam = max(0., min(1., -fsum(row["uv"] for row in cal) / denom)) if denom > 0 else 0.
        cost = fsum(2*lam*row["uv"] + lam**2*row["vv"] for row in hold)
        values = dict(**effects(hold), lambda_P_H=lam, gain_U=-cost / fsum(row["base"] for row in hold))
        correct = {label: sum(sum(t["rewards"]) for t in seq) for label, seq in sample["eval"].items()}
        for label, count in correct.items():
            rate = stats["metrics"][f"eval_{label}_pass1"]["seeds"][str(seed)]["value"]
            v.check(count/256 == rate, f"Self-evaluation mismatch at {seed}/{label}")
        diffs = [abs(value - stats["metrics"][key]["seeds"][str(seed)]["value"]) for key, value in values.items()]
        report["seeds"][str(seed)] = dict(
            source_weight_references=64, final_index=previous, eval_correct_out_of_256=correct,
            nonzero={arm: sum(u["arms"][arm]["delta_l2"] > 0 for u in updates) for arm in ("A", "B")},
            mixed={k: sum(0 < sum(row["rewards"]) < 8 for row in sample[k]) for k in ("cal", "hold")},
            effects=values, max_absolute_difference=max(diffs), log=log_timing(attempt / f"train_{slot}.log"))
    report["recomputed"] = effects(combined)
    diffs = [abs(value - stats["metrics"][key]["value"]) for key, value in report["recomputed"].items()]
    diffs.extend(row["max_absolute_difference"] for row in report["seeds"].values())
    report["maximum_absolute_difference"] = max(diffs)
    report["csv_metrics_and_frozen_decision_checked"] = v.check_statistics(
        folder, samples, config, manifest, True)["metrics"]
    report["bootstrap_replay"] = replay_bootstrap(samples, folder, config, stats)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("hashes", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.hashes), indent=2, allow_nan=False))
