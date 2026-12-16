"""Retrospective leave-two-out directional controls on the original scalar and Gram records."""

import argparse
import json
import tarfile
from itertools import combinations
from pathlib import Path

import numpy as np
from group_evidence import (
    ARCHIVE,
    HASHES_SHA,
    RUN,
    SEEDS,
    checked_matrix,
    draw,
    pool,
    row_digest,
    sha,
    verify,
)


def get_rows(source, seed, catalog):
    root = f"RUN-002/seeds/{seed}/diagnostics/"
    names = [root + f"{part}/row_{i:03d}.json" for part, n in (("cal", 32), ("hold", 64)) for i in range(n)]
    if source:
        docs = {k: (source.parent / k).read_bytes() for k in names}
    else:
        with tarfile.open(ARCHIVE / f"evidence_{seed}.tar.gz", "r|gz") as tar:
            docs = {m.name: tar.extractfile(m).read() for m in tar if m.name in names}
    assert set(names) == set(docs)
    results = {}
    for name in names:
        doc = verify(docs[name], catalog[name])
        x = doc["data"]
        assert row_digest(x) == doc["sha256"]
        tag = x["binding"]
        assert tag["seed"] == seed and name == root + tag["label"] + f"/row_{tag['index']:03d}.json"
        results.setdefault(tag["label"], []).append(x)
    if source:
        path = f"RUN-002/seeds/{seed}/calibration.json"
        fit = verify((source.parent / path).read_bytes(), catalog[path])["data"]
        evidence = [
            {k: r[k] for k in ("semantic_id", "gram", "lengths", "proxy", "rewards")} for r in results["cal"]
        ]
        assert fit["evidence_sha256"] == row_digest(evidence)
        for stage, values in (("calibration", fit), ("hold", results["hold"])):
            path = f"RUN-002/barriers/{stage}/{seed}.json"
            barrier = verify((source.parent / path).read_bytes(), catalog[path])["data"]
            assert barrier["sha256"] == row_digest(values)
    return results


def algebra(row):
    reward = np.array(row["rewards"], float)
    k = len(reward)
    assert k == 8 and np.isin(reward, [0, 1]).all()
    h = checked_matrix(row["gram"], k)
    u = (reward - reward.mean()) / (k - 1)
    out = {"e": float(h.trace() / k), "b": float(u @ h @ u)}
    eigenvalues, eigenvectors = np.linalg.eigh(h)
    features = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0))[None, :]
    # Two equivalent constructions: ordered leave-two-out sums and explicit vector pairs.
    for rule in ("raw", "cov"):
        coeff = np.zeros(k)
        for i in range(k):
            for j in range(k):
                if i == j:
                    continue
                rest = [t for t in range(k) if t not in (i, j)]
                y = reward[rest]
                w = y / len(y) if rule == "raw" else (y - y.mean()) / (len(y) - 1)
                coeff[i] += h[j, rest] @ w / (k * (k - 1))
        delta = np.zeros(k)
        for i, j in combinations(range(k), 2):
            keep = np.ones(k, dtype=bool)
            keep[[i, j]] = False
            y = reward[keep]
            x = features[keep]
            if rule == "raw":
                a = y @ x / len(x)
            else:
                a = (y @ (x - x.mean(axis=0))) / (len(x) - 1)
            delta += features[i] * (features[j] @ a) + features[j] * (features[i] @ a)
        delta /= k * (k - 1)
        norm_scale = out["e"] ** 1.5
        assert np.linalg.norm(delta - coeff @ features) < 1.0e-10 * norm_scale
        out[rule + "_linear"] = float(2 * u @ h @ coeff)
        out[rule + "_curve"] = float(coeff @ h @ coeff)
        assert out[rule + "_curve"] >= 0
        if not np.ptp(reward):
            assert out[rule + "_linear"] == 0
            if rule == "cov" or reward.max() == 0:
                assert out[rule + "_curve"] == 0
    return out


def stats(rows, idx):
    table = [algebra(row) for row in rows]
    return {k: np.array([r[k] for r in table])[idx].mean(axis=1) for k in table[0]}


def combine(cal, hold):
    out = {"b": hold["b"], "energy": cal["e"]}
    assert np.all(cal["e"] > 0)
    for rule in ("raw", "cov"):
        linear = hold[rule + "_linear"] / cal["e"]
        curvature = hold[rule + "_curve"] / cal["e"] ** 2
        train_slope = cal[rule + "_linear"] / cal["e"]
        train_curve = cal[rule + "_curve"] / cal["e"] ** 2
        # Fixed dimensionless multiplier one, plus a nonnegative calibration fit.
        fitted = np.divide(-train_slope, 2 * train_curve, out=np.zeros_like(linear), where=train_curve > 0)
        fitted = np.maximum(fitted, 0.0)
        out[rule + "_slope"] = linear
        out[rule + "_quadratic"] = curvature
        out[rule + "_unit"] = linear + curvature
        out[rule + "_lambda"] = fitted
        out[rule + "_tuned"] = linear * fitted + curvature * fitted**2
        out[rule + "_train_b"] = cal["b"]
        out[rule + "_train_slope"] = train_slope
        out[rule + "_train_unit"] = train_slope + train_curve
    return out


def summarize(block):
    data = {}
    for key, values in block.items():
        if key.endswith(("train_unit", "train_slope")):
            values = values / block[key.split("_")[0] + "_train_b"]
        elif key not in ("b", "energy") and not key.endswith(("_lambda", "_train_b")):
            values = values / block["b"]
        assert np.isfinite(values).all()
        data[key] = {"estimate": float(values[0]), "ci95": np.quantile(values[1:], [0.025, 0.975]).tolist()}
    return data


def calculate(source):
    # An all-correct group can retain raw curvature even though U is zero.
    for reward in (0, 1):
        edge = algebra({"gram": np.ones((8, 8)), "rewards": [reward] * 8})
        np.testing.assert_allclose([edge["raw_curve"], edge["cov_curve"]], [reward, 0])
    raw = (ARCHIVE / "hashes.json").read_bytes()
    assert sha(raw) == HASHES_SHA
    manifest = {x["path"]: x for x in json.loads(raw)["files"]}
    frozen = verify(
        (RUN / "logs/statistics.json").read_bytes(), manifest["RUN-002/result/logs/statistics.json"]
    )
    by_seed = {}
    for seed, rec in zip(SEEDS, frozen["seeds"], strict=True):
        rows = get_rows(source, seed, manifest)
        hashes = {}
        cal = stats(rows["cal"], draw(seed, "cal", 32, hashes))
        hold = stats(rows["hold"], draw(seed, "hold", 64, hashes))
        assert all(hashes[k] == rec["index_hashes"][k] for k in hashes)
        assert min(hold["b"]) > 0 and min(cal["b"]) > 0
        by_seed[str(seed)] = combine(cal, hold)
    by_seed["pooled"] = pool(by_seed.values())
    return {
        "scope": "Retrospective, exact centered score idealization. Conditional on three runs.",
        "manifest": HASHES_SHA,
        "groups": 288,
        "contrasts": "candidate minus U, divided by pooled M_U",
        "results": {s: summarize(v) for s, v in by_seed.items()},
    }


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Enable assertions for audit")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path)
    print(json.dumps(calculate(parser.parse_args().run), indent=2, allow_nan=False))
