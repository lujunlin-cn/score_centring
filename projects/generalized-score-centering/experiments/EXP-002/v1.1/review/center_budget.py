"""Post-hoc prefix census, variance bounds and overlap checks from existing logs only."""

import json
import tarfile
from argparse import ArgumentParser
from collections import defaultdict
from itertools import groupby
from math import fsum
from pathlib import Path

import numpy as np
from group_evidence import ARCHIVE, HASHES_SHA, RUN, SEEDS, detailed, draw, pool, row_digest, sha, verify


def prefixes(tokens, rewards):
    """The integer numerator of c_i is K*R_i minus the number correct."""
    k = len(rewards)
    numerator = [k * r - sum(rewards) for r in rewards]
    labels = [0] * k
    visits = unique = active = shared = cancelling = 0
    for depth in range(max(map(len, tokens))):
        live = sorted((labels[j], j) for j in range(k) if depth < len(tokens[j]))
        children = {}
        for _, records in groupby(live, key=lambda x: x[0]):
            indices = [i for _, i in records]
            unique += 1
            visits += len(indices)
            active += int(sum(numerator[i] for i in indices) != 0)
            shared += len(indices) if len(indices) > 1 else 0
            if sum(numerator[i] for i in indices) == 0:
                cancelling += len(indices)
            for j in indices:
                key = labels[j], tokens[j][depth]
                labels[j] = children.setdefault(key, len(children))
    assert visits == sum(map(len, tokens))
    return {
        "positions": visits,
        "prefixes": unique,
        "active": active,
        "shared": shared,
        "zero_coefficient_visits": cancelling,
    }


def log_average(values):
    return float(np.logaddexp.reduce(values) - np.log(len(values)))


def group(row, trace):
    tokens = [t["tokens"] for t in trace["outcomes"]]
    rewards = row["rewards"]
    assert trace["rewards"] == rewards and row_digest(trace) == row["trace_sha256"]
    counts = prefixes(tokens, rewards)
    ratios = np.array([-fsum(t["log_ratios"]) for t in row["trajectories"]])
    assert np.isfinite(ratios).all() and len(ratios) == 8
    assert all(len(t["log_ratios"]) == len(z) for t, z in zip(row["trajectories"], tokens, strict=True))
    normalized = np.exp(ratios - ratios.max())
    normalized /= normalized.sum()
    stats = dict(
        **counts,
        mixed=bool(np.ptp(rewards)),
        correct=int(sum(rewards)),
        log_ratio=ratios.tolist(),
        log_mean=log_average(ratios),
        ess=1 / (normalized @ normalized),
        max_share=float(normalized.max()),
    )
    return stats


def budget(row):
    r = np.asarray(row["rewards"], dtype=float)
    k = len(r)
    f = np.diag(row["gram"])
    peer = (r.sum() - r) / (k - 1)
    bound = float(np.maximum(peer, 1 - peer) ** 2 @ f / k**2)
    result = detailed(row)
    return {
        "bound": bound,
        "unconditional": float(f.mean() / k),
        "mse": result["mse_diff"],
        "alternative": result["raw_target_diff"],
    }


def summarize_budget(table):
    result = {}

    def record(values):
        assert np.isfinite(values).all()
        return {"estimate": float(values[0]), "ci95": np.quantile(values[1:], [0.025, 0.975]).tolist()}

    for k in table:
        result[k] = record(table[k])
    for target in ("mse", "alternative"):
        for n in (1, 2, 4, 8, 16):
            result[f"{target}_minus_bound_{n}"] = record(table[target] - table["bound"] / n)
    return result


def read(source, seed, catalog):
    prefix = f"RUN-002/seeds/{seed}/diagnostics/"
    names = {
        prefix + f"{part}/row_{i:03d}.json"
        for part, n in (("hold", 64), ("cal", 8), ("initial", 8))
        for i in range(n)
    }
    names.update(n for n in catalog if n.startswith(prefix + "traces/") and n.endswith(".json"))
    if source:
        loaded = {k: (source.parent / k).read_bytes() for k in names}
    else:
        with tarfile.open(ARCHIVE / f"evidence_{seed}.tar.gz", "r|gz") as src:
            loaded = {m.name: src.extractfile(m).read() for m in src if m.name in names}
    assert names == set(loaded)
    data = {}
    for name, raw in loaded.items():
        doc = verify(raw, catalog[name])
        assert doc["sha256"] == row_digest(doc["data"])
        data[name[len(prefix) :]] = doc["data"]
    return data


def describe(rows):
    ratios = np.array([r["log_ratio"] for r in rows])
    ess = np.array([r["ess"] for r in rows])
    return {
        "n": len(rows),
        "effective_quantiles": np.quantile(ess, [0, 0.25, 0.5, 0.75, 1]).tolist(),
        "below_1_1": int(sum(ess < 1.1)),
        "below_2": int(sum(ess < 2)),
        "log_weights": np.quantile(ratios, [0, 0.25, 0.5, 0.75, 1]).tolist(),
        "mean_weight_log": log_average(ratios.ravel()),
        "max_share_median": float(np.median([r["max_share"] for r in rows])),
        "tiny_group_mass": int(sum(r["log_mean"] < np.log(0.01) for r in rows)),
        "counts": {
            key: sum(r[key] for r in rows)
            for key in ("positions", "prefixes", "active", "shared", "zero_coefficient_visits")
        },
    }


def analyze(source):
    raw = (ARCHIVE / "hashes.json").read_bytes()
    assert sha(raw) == HASHES_SHA
    catalog = {x["path"]: x for x in json.loads(raw)["files"]}
    stats = verify(
        (RUN / "logs/statistics.json").read_bytes(), catalog["RUN-002/result/logs/statistics.json"]
    )
    samples = defaultdict(list)
    tables = {"cal": {}, "hold": {}}
    for seed, record in zip(SEEDS, stats["seeds"], strict=True):
        data = read(source, seed, catalog)
        for split, n in (("cal", 8), ("hold", 64), ("initial", 8)):
            items = []
            for i in range(n):
                row = data[f"{split}/row_{i:03d}.json"]
                tag = row["binding"]
                assert (seed, split, i) == (tag["seed"], tag["label"], tag["index"])
                trace = data["traces/" + row["semantic_id"] + ".json"]
                detail = group(row, trace)
                samples[split].append(detail)
                if split == "hold" and i < 8:
                    samples["detail_hold"].append(detail)
                if i < 8 and split != "initial":
                    items.append(budget(row))
            if not items:
                continue
            hashes = {}
            key = "detail_" + split
            idx = draw(seed, key, 8, hashes)
            assert hashes[key] == record["index_hashes"][key]
            tables[split][str(seed)] = {
                k: np.array([item[k] for item in items])[idx].mean(axis=1) for k in items[0]
            }
    samples["mixed_hold"] = [r for r in samples["hold"] if r["mixed"]]
    samples["zero_hold"] = [r for r in samples["hold"] if not r["mixed"]]
    result = {
        "scope": "Post-hoc overlap, coefficient census and upper-bound diagnostic",
        "hashes_sha256": HASHES_SHA,
        "overlap": {k: describe(v) for k, v in samples.items()},
        "budgets": {},
    }
    for split, values in tables.items():
        values["pooled"] = pool(values.values())
        result["budgets"][split] = {s: summarize_budget(v) for s, v in values.items()}
    return result


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Use standard Python with assertions enabled")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path)
    print(json.dumps(analyze(parser.parse_args().run), indent=2, allow_nan=False))
