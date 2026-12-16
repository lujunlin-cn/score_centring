"""Independent coordinate-space replay of selected v1.1 archive contrasts.

Use a Python 3.11 interpreter and NumPy. The file is deliberately independent of
both the analysis code and the training modules. It opens the committed evidence
as a stream, never unpacking any member on disk. No checkpoint loads are needed.
"""

import argparse
import csv
import hashlib
import json
import random
import tarfile
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "v1.1/runs/RUN-002"
ARCHIVE = RUN / "verification/archive"
SEEDS = [2026121401, 2026121402, 2026121403]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rows_from_git(seed, entries):
    prefix = f"RUN-002/seeds/{seed}/diagnostics/"
    data = {}
    with tarfile.open(ARCHIVE / f"evidence_{seed}.tar.gz", mode="r|gz") as archive:
        for member in archive:
            if not member.name.startswith(prefix):
                continue
            split, _, filename = member.name.removeprefix(prefix).partition("/")
            if split not in ("cal", "hold", "initial") or not filename.startswith("row_"):
                continue
            payload = archive.extractfile(member).read()
            assert digest(payload) == entries[member.name]
            checked = json.loads(payload)
            row = checked["data"]
            encoded = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            assert digest(encoded.encode("utf-8")) == checked["sha256"]
            number = int(filename[4:7])
            key = split, number
            assert key not in data
            assert row["binding"]["index"] == number
            assert row["binding"]["label"] == split and row["binding"]["seed"] == seed
            data[key] = row
    assert len(data) == 104
    return data


def group_coefficients(row):
    """Rebuild each coefficient using only the other seven rewards."""
    values = np.asarray(row["rewards"])
    assert len(values) == 8 and set(values) <= {0, 1}
    return np.array([(value - np.delete(values, i).mean()) / 8 for i, value in enumerate(values)])


def realize(matrix):
    eigenvalues, basis = np.linalg.eigh(matrix)
    assert eigenvalues[0] >= -1e-12 * eigenvalues[-1]
    return np.sqrt(eigenvalues.clip(min=0))[:, None] * basis.T


def geometry(row):
    sc = np.array(row["gram"])
    raw = np.array(row["raw_gram"])
    cross = np.array(row["cross_gram"])
    joint = np.block([[sc, cross], [cross.T, raw]])
    assert np.allclose(joint, joint.T)
    vectors = realize(joint)
    target = vectors[:, :8] @ group_coefficients(row)
    ordinary = vectors[:, 8:]
    weights, _, rank, _ = np.linalg.lstsq(ordinary, target, rcond=1e-4)
    residual = target - ordinary @ weights
    # A different numerical check of the exact arithmetic certificate.
    error = np.trace(joint) * 2.0**-30
    robust = joint - error * np.eye(16)
    robust[:8, :8] -= 0.22 * (sc + error * np.eye(8))
    stable = np.linalg.eigvalsh(robust)[0] > 0
    # A perturbed Gram estimate with a zero lower bound for singular blocks.
    lower = 0.
    if np.linalg.eigvalsh(raw)[0] > error:
        vectors_lo = joint - error * np.eye(16)
        c = group_coefficients(row)
        opt = np.linalg.solve(vectors_lo[8:, 8:], -cross.T @ c)
        witness = np.concatenate([c, opt])
        lower = max(witness @ vectors_lo @ witness, 0.)
    upper = target @ target + error * np.linalg.norm(group_coefficients(row)) ** 2
    return [target @ target, residual @ residual, stable, rank, lower, upper]


def fixed_size_variance(vectors, sample_size):
    """Variance trace of a simple-random-sample estimate of a population sum."""
    count = vectors.shape[1]
    if sample_size == count:
        return 0.
    assert 0 < sample_size < count
    centered = vectors - vectors.mean(axis=1, keepdims=True)
    variance = (centered * centered).sum() / (count - 1)
    return count * (count - sample_size) * variance / sample_size


def four_queries(row):
    scores = realize(np.array(row["gram"]))
    contributions = scores * group_coefficients(row)
    total_energy = np.linalg.norm(contributions.sum(axis=1)) ** 2
    uniform = fixed_size_variance(contributions, 4)
    rewards = np.array(row["rewards"])
    sizes = np.bincount(rewards, minlength=2)
    first = min(max(2, 4 - sizes[1]), sizes[0])
    balanced = sum(
        fixed_size_variance(contributions[:, rewards == label], size)
        for label, size in enumerate([first, 4 - first])
    )
    return [total_energy, uniform, balanced]


def index_table(spec):
    rng = random.Random(spec["seed"])
    count = spec["n"]
    indices = np.array([[rng.randrange(count) for _ in range(count)] for _ in range(5000)], "<u4")
    assert digest(indices.tobytes()) == spec["sha256"]
    return indices


def compare_intervals(data, indices, receipts):
    original = data.sum(axis=(0, 1))
    replicates = np.zeros((5000, data.shape[-1]))
    for sample, positions in zip(data, indices, strict=True):
        for col in range(data.shape[-1]):
            replicates[:, col] += sample[positions, col].sum(axis=1)
    assert np.all(replicates[:, 0] > 0)
    for i, receipt in enumerate(receipts, 1):
        estimate = original[i] / original[0]
        intervals = np.quantile(replicates[:, i] / replicates[:, 0], [0.025, 0.975])
        np.testing.assert_allclose(estimate, receipt["value"], atol=1e-8, rtol=1e-9)
        np.testing.assert_allclose(intervals, receipt["ci95"], atol=1e-8, rtol=1e-9)


def number(x):
    return float(f"{x:.9f}")


def main():
    evidence = json.loads((HERE / "archive_access.json").read_bytes())
    weighted = json.loads((HERE / "weighted_tv.json").read_bytes())
    source = (ARCHIVE / "hashes.json").read_bytes()
    assert digest(source) == evidence["source_manifest"] == weighted["source_manifest"]
    entries = {item["path"]: item["sha256"] for item in json.loads(source)["files"]}
    stats = (RUN / "logs/statistics.json").read_bytes()
    assert digest(stats) == entries["RUN-002/result/logs/statistics.json"]
    frozen = json.loads(stats)["seeds"]
    records = [rows_from_git(seed, entries) for seed in SEEDS]
    by_seed = {}
    for seed, data in zip(SEEDS, records, strict=True):
        assert [data["initial", i]["trace_sha256"] for i in range(8)] == [
            data[split, i]["trace_sha256"] for split in ("cal", "hold") for i in range(4)
        ]
        by_seed[seed] = np.array([four_queries(data["hold", i]) for i in range(64)])
    output = {"archive_rows": sum(len(entries) for entries in records), "bootstrap": 5000}
    for part in ("initial", "matched", "cal", "hold"):
        keys = [(part, i) for i in range(8)]
        if part == "matched":
            keys = [(label, i) for label in ("cal", "hold") for i in range(4)]
        props = np.array([[geometry(data[key]) for key in keys] for data in records])
        report = evidence["projection"][part]
        total = props.sum(axis=(0, 1))
        estimate = total[1] / total[0]
        np.testing.assert_allclose(estimate, report["pinv"]["value"], rtol=1e-7)
        assert int(total[2]) == report["all_c_certified"]
        lower = total[4] / total[5]
        np.testing.assert_allclose(lower, report["exact_lower_rounded_down"]["free"], atol=1.1e-9)
        output[part] = dict(relative_residual=number(estimate),
                            robust_lower=number(lower), certified=int(total[2]))
        if part not in ("cal", "hold"):
            continue
        indices = [index_table(rec["index_hashes"]["detail_" + part]) for rec in frozen]
        compare_intervals(props[:, :, :2], indices, [report["pinv"]])
        if part == "hold":
            numerator = props[:, :, 1].reshape(-1)
            denominator = props[:, :, 0].reshape(-1)
            deleted = (numerator.sum() - numerator) / (denominator.sum() - denominator)
            output["hold"]["delete_one_group"] = [number(deleted.min()), number(deleted.max())]
            totals = props.sum(axis=1)
            deleted_seeds = (total[1] - totals[:, 1]) / (total[0] - totals[:, 0])
            output["hold"]["delete_one_seed"] = [number(x) for x in deleted_seeds]
        numer = denom = 0.
        for data in records:
            for i in range(32 if part == "cal" else 64):
                row = data[part, i]
                weights = group_coefficients(row) ** 2 * row["lengths"]
                tv = [r["tv_qp"] for r in row["trajectories"]]
                numer += weights @ tv
                denom += weights.sum()
        wavg = numer / denom
        np.testing.assert_allclose(wavg, weighted["summaries"][part]["pooled"]["tv_weighted"], rtol=1e-13)
        output[part]["weighted_tv"] = number(wavg)

    hold = np.array(list(by_seed.values()))
    indices = [index_table(rec["index_hashes"]["hold"]) for rec in frozen]
    curves = evidence["block_queries"]["hold"]
    compare_intervals(hold, indices, [curves[key][3] for key in ("uniform", "balanced")])
    values = hold.sum(axis=(0, 1))
    unit = values[0]
    groups = hold[hold[:, :, 0] > 0]
    assert len(groups) == 106
    output["four_responses"] = {
        "uniform": number(values[1] / unit),
        "stratified": number(values[2] / unit),
        "relative_drop": number(1 - values[2] / values[1]),
        "mixed": len(groups),
        "stratified_wins": int(np.sum(groups[:, 1] > groups[:, 2])),
        "stratified_losses": int(np.sum(groups[:, 1] < groups[:, 2])),
    }
    with (HERE / "archive_batch.csv").open(encoding="utf-8") as f:
        batches = [row for row in csv.DictReader(f) if row["m"] == "4"]
    assert len(batches) == 24
    for batch in batches:
        values = by_seed[int(batch["seed"])]
        start = 8 * int(batch["batch"])
        variance = values[start:start + 8].sum(axis=0) * (14 / int(batch["tokens"])) ** 2
        np.testing.assert_allclose(variance[1:], [float(batch[k]) for k in ("uniform", "balanced")],
                                   rtol=1e-10, atol=1e-10)
    output["preclip_stratified_wins"] = sum(float(b["balanced"]) < float(b["uniform"]) for b in batches)
    return output


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Use a Python interpreter with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = main()
    if args.check:
        expected = json.loads(Path(__file__).with_suffix(".json").read_bytes())
        assert result == expected
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
