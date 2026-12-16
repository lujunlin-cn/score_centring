"""Exact arithmetic and conditional perturbation radii for the v1.2 primary contrast.

Example: python -B numerical_sensitivity.py D:/Score_centring/exp002-v12/snapshot_50
The supplied directory contains summary.json, bootstrap.csv and sensitivity.csv.
Only stored Gram entries are used, with no model loading or parameter updates.
"""
import argparse
from dataclasses import dataclass
from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np

import check_receipts as audit
from check_receipts import SEEDS, digest, envelope, require

TARGET = Fraction(1, 20)
ZERO = Fraction(0)
DRAW_COUNT = 5000


@dataclass(frozen=True)
class Group:
    sid: str
    g: Fraction
    mc: Fraction
    mixed: bool


def energy(row, name):
    """Mean of two binary64 diagonal entries, interpreted exactly."""
    i = row["labels"].index(name + ".0")
    j = row["labels"].index(name + ".1")
    gram = row["gram"]
    return (Fraction(gram[i][i]) + Fraction(gram[j][j])) / 2


def load_groups(root, summary):
    inputs, _ = audit.check_inputs(root, False, None)
    coverage = {(r["phase"], r["seed"]): r for r in summary["coverage"]}
    require(len(coverage) == len(summary["coverage"]) == 6 and summary["seed_order"] == list(SEEDS)
            and summary["planned_groups"] == 120, "Wrong design")
    groups = {"cal": [], "confirm": []}
    hashes = []
    markers = []
    sealed = 0
    for slot, seed in enumerate(SEEDS):
        case = root / "seeds" / str(seed)
        ordered = []
        for phase, strata in groups.items():
            coverage_row = coverage[phase, seed]
            count = coverage_row["observed"]
            start, size = audit.PHASES[phase]
            require(0 <= count <= size and coverage_row["planned"] == size
                    and coverage_row["complete"] is (count == size)
                    and coverage_row["missing"] == list(range(count, size)), "Unexpected coverage")
            rows = []
            for index in range(count):
                row = envelope(case / phase / f"row_{index:03d}.json")
                sid = inputs["questions"]["test"][str(start+slot*size+index)]["semantic_id"]
                require((row["seed"], row["phase"], row["index"], row["semantic_id"]) ==
                        (seed, phase, index, sid) and row["execution"] == audit.EXECUTION[False]
                        and row["smoke_coefficients"] is False, "Unexpected experiment row")
                rewards = row["rewards"]
                require(len(rewards) == 8 and set(rewards) <= {0, 1}, "Unexpected reward")
                mixed = len(set(rewards)) == 2
                require(row["labels"] == audit.LABELS, "Unexpected Gram coordinates")
                gram = audit.checked_gram(row["gram"], len(audit.LABELS))
                require(mixed or not gram.any(), "Nonzero Gram at constant reward")
                rows.append(Group(sid, energy(row, "G"), energy(row, "MC"), mixed))
                ordered.append(digest(row))
            require(coverage_row["mixed"] == sum(r.mixed for r in rows), "Mixed count changed")
            strata.append(rows)
            if phase == "cal" and count == 8:
                seal = envelope(case / "calibration.json")
                require(seal == dict(seed=seed, execution=audit.EXECUTION[False], rows=ordered),
                        "Changed calibration rows")
                markers.append(digest(dict(phase="calibration", seed=seed,
                                           execution=audit.EXECUTION[False], sha256=digest(seal))))
        if len(ordered) == 40 and (case / "finished.json").exists():
            require(envelope(case / "finished.json") == dict(seed=seed, execution=audit.EXECUTION[False],
                    smoke=False, rows=ordered), "Changed final seed seal")
            sealed += 1
        hashes.extend(ordered)
    if any(groups["confirm"]):
        require(digest(markers) == audit.CALIBRATION and
                envelope(root / "barriers/calibration/complete.json") == markers,
                "Unverified calibration barrier")
    complete = len(hashes) == 120
    require(len(hashes) == summary["groups"] and summary["status"] == ("COMPLETE" if complete else "PARTIAL"),
            "Changed group count or status")
    return groups, digest(hashes), sealed


def smoke_diagnostic(root):
    audit.check_inputs(root, True, None)
    row = envelope(root / "seeds" / str(SEEDS[0]) / "smoke/row_000.json")
    require(digest(row) == audit.SMOKE_ROW and row["execution"] == audit.EXECUTION[True],
            "Wrong engineering receipt")
    audit.check_linearity(row)
    gram = [[Fraction(x) for x in entries] for entries in row["diagnostic_gram"]]
    stored, direct = {}, {}
    result = dict(row_sha256=digest(row), synthetic=row["smoke_coefficients"], replica=0)
    for name, j in (("MC", 18), ("G", 19)):
        i = row["labels"].index(name + ".0")
        stored[name] = gram[i][i]
        direct[name] = gram[j][j] + gram[0][0] - 2*gram[j][0]
        residual = stored[name] + direct[name] - 2*(gram[i][j] - gram[i][0])
        result[name] = dict(relative_vector_gap=math.sqrt(residual / stored[name]),
                            relative_energy_gap=float(abs(direct[name]/stored[name] - 1)))
    contrast = (stored["MC"] - direct["MC"]) - (stored["G"] - direct["G"])
    result["contrast_mc_relative"] = float(abs(contrast)/stored["MC"])
    result["absolute_gain_gap"] = float(abs(stored["G"]/stored["MC"] - direct["G"]/direct["MC"]))
    return result


def rounded_down(value):
    x = float(value)
    return math.nextafter(x, -math.inf) if x > value else x


def boundary(gain, target):
    """Lower bounds for the first radius reaching target, with roundoff toward safety."""
    if gain is None:
        return None
    ratio, limit = 1 - Fraction(gain), 1 - Fraction(target)
    require(ratio >= 0 and limit > 0, "Invalid risk ratio or target")
    if not ratio:
        return {"fixed_at_one": True}
    factor = max(ratio, limit) / min(ratio, limit)
    # Floor sqrt(factor) on a dyadic grid. (x - 1)/(x + 1) increases on x >= 1.
    grid = 1 << 128
    root = Fraction(math.isqrt(factor.numerator * grid**2 // factor.denominator), grid)
    return dict(relative_energy=rounded_down((factor-1)/(factor+1)),
                relative_vector=rounded_down((root-1)/(root+1)))


def describe(gain):
    if gain is None:
        return None
    return dict(gain=float(gain), to_zero=boundary(gain, ZERO), to_five_percent=boundary(gain, TARGET))


def point(strata):
    """Ratio of seed-weighted sums, retaining equal seed weight after one deletion."""
    if not strata or not all(strata):
        return None
    g = sum(sum(r.g for r in rows)/len(rows) for rows in strata)
    mc = sum(sum(r.mc for r in rows)/len(rows) for rows in strata)
    return 1 - g/mc if mc > 0 else None


def deviations(archived, exact):
    """Outward-rounded maximum absolute discrepancy, including export rounding."""
    require(len(archived) == len(exact), "Inconsistent comparison counts")
    errors = []
    for index, (actual, expected) in enumerate(zip(archived, exact)):
        if expected is None:
            require(actual is None or actual == "", "Expected an undefined ratio")
            continue
        audit.close(actual, float(expected), f"gain[{index}]")
        errors.append(abs(Fraction(float(actual)) - expected))
    maximum = max(errors, default=ZERO)
    return dict(compared=len(errors), undefined=len(exact)-len(errors),
                max_absolute_error=-rounded_down(-maximum) if maximum else 0.)


def paired_draws(strata):
    require(list(map(len, strata)) == [32, 32, 32], "Require complete confirmation")
    rng = np.random.Generator(np.random.PCG64(20261216))
    indices = rng.integers(32, size=(DRAW_COUNT, 3, 32), dtype=np.int64)
    require(audit.sha(indices.astype("<i8").tobytes()) == audit.BOOTSTRAP_PIN, "Bootstrap indices")
    # A common power-of-two denominator turns every resample into two exact integer sums.
    scale = math.lcm(*(x.denominator for rows in strata for r in rows for x in (r.g, r.mc)))
    pairs = [[(int(r.g*scale), int(r.mc*scale)) for r in rows] for rows in strata]
    draws = []
    for draw in indices.tolist():
        numerator, denominator = 0, 0
        for pool, choices in zip(pairs, draw):
            for i in choices:
                g, mc = pool[i]
                numerator += g
                denominator += mc
        draws.append(1 - Fraction(numerator, denominator) if denominator else None)
    return draws


def interval(draws):
    ordered = sorted(x for x in draws if x is not None)
    if not ordered:
        return None
    bounds = []
    for percentile in (1, 39):
        index, remainder = divmod((len(ordered)-1)*percentile, 40)
        value = ordered[index]
        if remainder:
            value += (ordered[index+1] - value)*remainder/40
        bounds.append(value)
    return bounds


def delete_one(strata):
    result = {}
    for slot, seed in enumerate(SEEDS):
        others = strata[:slot] + strata[slot+1:]
        result["seed", seed, None, None] = point(others)
        rows = strata[slot]
        for i, row in enumerate(rows):
            result["group", seed, i, row.sid] = point(others + [rows[:i]+rows[i+1:]])
    return result


def decision_radii(ci, seeds, leave_seeds):
    """Active inequalities after all coverage, denominator and validity gates pass."""
    low, high = ci
    if high < 0:
        return "REVERSE", {"upper_to_zero": boundary(high, ZERO)}
    if high < TARGET:
        return "BELOW_TARGET", {"upper_to_zero": boundary(high, ZERO),
                                "upper_to_target": boundary(high, TARGET)}
    median = sorted(seeds)[1]
    weakest = min(leave_seeds)
    if low > TARGET and median > 0 and weakest > 0:
        return "SUPPORTED", {"lower_to_target": boundary(low, TARGET),
                             "median_seed_to_zero": boundary(median, ZERO),
                             "minimum_delete_seed_to_zero": boundary(weakest, ZERO)}
    return "UNRESOLVED", {}



def confirm_analysis(strata, summary, folder, sealed):
    endpoint = summary["comparisons"]["confirm"]["G_vs_MC"]
    boot = audit.table(folder / "bootstrap.csv")
    sensitivity = audit.table(folder / "sensitivity.csv")
    frozen = summary["bootstrap"]
    require(frozen["generator"] == "PCG64" and frozen["seed"] == 20261216, "Bootstrap metadata")
    if list(map(len, strata)) != [32]*3:
        require(not boot and not sensitivity and not frozen["draws"] and frozen["indices_sha256"] is None
                and endpoint["ci95"] is None and endpoint["valid_resamples"] == 0
                and summary["primary"]["statistical_decision"] == "UNRESOLVED"
                and summary["primary"]["decision"] == "UNRESOLVED", "Unexpected partial inference")
        return dict(status="DESCRIPTIVE_ONLY", bootstrap_draws=0)
    require(frozen["indices_sha256"] == audit.BOOTSTRAP_PIN and len(boot) == frozen["draws"] == DRAW_COUNT
            and all(int(row["draw"]) == i for i, row in enumerate(boot)), "Incomplete bootstrap table")
    samples = paired_draws(strata)
    valid = sum(x is not None for x in samples)
    require(endpoint["valid_resamples"] == valid, "Changed valid draw count")
    bounds = interval(samples)
    errors = dict(bootstrap=deviations([r["G_vs_MC"] for r in boot], samples))
    if bounds:
        errors["interval"] = deviations(endpoint["ci95"], bounds)
    else:
        require(endpoint["ci95"] is None, "Unexpected interval")
    deleted = delete_one(strata)
    recorded = {(r["delete"], int(r["seed"]), int(r["index"]) if r["index"] else None,
                 r["semantic_id"] or None): r["G_vs_MC"] for r in sensitivity}
    require(len(sensitivity) == len(deleted) and recorded.keys() == deleted.keys(),
            "Missing or duplicated deletion")
    errors["sensitivity"] = deviations([recorded[k] for k in deleted], list(deleted.values()))
    seed_deletions = [deleted["seed", seed, None, None] for seed in SEEDS]
    errors["leave_one_seed"] = deviations(endpoint["leave_one_seed"], seed_deletions)
    valid_groups = [v for k, v in deleted.items() if k[0] == "group" and v is not None]
    require(96-len(valid_groups) == endpoint["invalid_group_deletions"], "Invalid deletion count")
    if valid_groups:
        errors["group_range"] = deviations(endpoint["leave_one_group_range"],
                                            [min(valid_groups), max(valid_groups)])
    else:
        require(endpoint["leave_one_group_range"] is None, "Unexpected deletion range")

    seeds = [point([s]) for s in strata]
    enough = (valid >= 4750 and all(sum(r.mixed for r in s) >= 8 for s in strata)
              and None not in seeds and None not in deleted.values() and point(strata) is not None)
    nominal, active = decision_radii(bounds, seeds, seed_deletions) if enough else ("UNRESOLVED", {})
    gates = [x for x in active.values() if "relative_vector" in x]
    conservative = ({k: min(g[k] for g in gates) for k in ("relative_energy", "relative_vector")}
                    if gates else None)
    return dict(status="COMPLETE_TABLES" if sealed == 3 else "PENDING_SEED_SEALS",
                bootstrap_draws=len(samples), valid_draws=valid, absolute_errors=errors,
                ci95=[describe(x) for x in bounds] if bounds else None,
                leave_one_seed=[describe(x) for x in seed_deletions],
                statistical_decision_exact=nominal,
                arithmetic_decision_agrees=nominal == summary["primary"]["statistical_decision"],
                active_inequalities=active, relative_radius_lower_bounds=conservative)


def review(path, *, run_root=None, smoke_root=None):
    summary_file = path / "summary.json" if path.is_dir() else path
    folder = summary_file.parent
    if run_root is None:
        candidates = (folder, folder.parent, folder.parent / "RUN-001")
        run_root = next((p for p in candidates if (p / "execution_freeze.json").exists()), None)
        require(run_root is not None, "Specify the local archived RUN-001 with --run-root")
    if smoke_root is None:
        smoke_root = run_root.parent / "smoke-r1"
    summary = audit.read(summary_file)
    groups, ordered_sha, sealed = load_groups(run_root, summary)
    evidence = [summary_file, folder / "bootstrap.csv", folder / "sensitivity.csv"]
    result = dict(status=summary["status"], groups=summary["groups"], sealed_seeds=sealed,
                  execution=audit.EXECUTION[False], rows_sha256=ordered_sha,
                  files_sha256={p.name: audit.sha(p.read_bytes()) for p in evidence},
                  gate=smoke_diagnostic(smoke_root), observed={}, bf16_uniform_error_bound=None,
                  numerical_decision="UNRESOLVED")
    for phase, strata in groups.items():
        overall = point(strata)
        seed_values = [point([s]) for s in strata]
        archived = summary["comparisons"][phase]["G_vs_MC"]
        residuals = deviations([archived["gain"], *archived["seed_gains"]], [overall, *seed_values])
        result["observed"][phase] = dict(
            groups=list(map(len, strata)), mixed=[sum(r.mixed for r in rows) for rows in strata],
            overall=describe(overall), seeds=[describe(x) for x in seed_values], arithmetic=residuals)
    result["confirmation"] = confirm_analysis(groups["confirm"], summary, folder, sealed)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Archived summary.json or its directory")
    parser.add_argument("--run-root", type=Path, help="Formal run directory containing seeds/")
    parser.add_argument("--smoke-root", type=Path, help="Engineering run directory")
    parser.add_argument("--output", type=Path, help="New output file, default stdout")
    args = vars(parser.parse_args())
    output = args.pop("output")
    result = review(**args)
    content = json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
    if output:
        with output.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(content + "\n")
        print(result["status"], result["groups"], result["numerical_decision"], output)
    else:
        print(content)


if __name__ == "__main__":
    main()
