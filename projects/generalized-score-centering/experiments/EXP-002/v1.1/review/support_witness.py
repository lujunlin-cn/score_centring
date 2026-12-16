"""Verify fixed-trajectory sufficient conditions in sealed A32 holdout rows."""

import argparse
import itertools
import json
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
from group_evidence import ARCHIVE, HASHES_SHA, SEEDS, checked_matrix, row_digest, sha, verify


def prefixes(tokens):
    """Count visits at which another response has an identical pre-action history."""
    shared = [0] * len(tokens)
    for i, j in itertools.combinations(range(len(tokens)), 2):
        common = 0
        for left, right in zip(tokens[i], tokens[j]):
            common += 1
            if left != right:
                break
        shared[i] = max(common, shared[i])
        shared[j] = max(common, shared[j])
    # Independent trie-level count using equivalence classes, including EOS.
    classes = list(range(len(tokens)))
    count = 0
    labels = [0] * len(tokens)
    for t in range(max(map(len, tokens))):
        active = [i for i in classes if t < len(tokens[i])]
        freq = Counter(labels[i] for i in active)
        count += sum(n for n in freq.values() if n > 1)
        children = {}
        for i in active:
            key = labels[i], tokens[i][t]
            labels[i] = children.setdefault(key, len(children))
        classes = active
    assert sum(shared) == count
    return {
        "visits": sum(map(len, tokens)),
        "shared": count,
        "after32": sum(max(len(t) - 32, 0) for t in tokens),
        "shared_after32": sum(max(x - 32, 0) for x in shared),
    }


def pair_radius(h, i, j):
    length_i, length_j = np.sqrt(h[i, i]), np.sqrt(h[j, j])
    separation = abs(length_i - length_j) / (length_i + length_j)
    cos = h[i, j] / (length_i * length_j)
    if abs(cos) > 1 + 1e-10:
        raise ValueError("Cosine outside its domain")
    angle = np.sqrt(max(0.0, 1 - abs(cos)) / 2)
    return {
        "i": i,
        "j": j,
        "cosine": float(cos),
        "length_gap": float(separation),
        "angle_radius": float(angle),
        "epsilon": float(min(separation, angle)),
    }


def extract(rows, traces):
    results = []
    for obj in rows:
        row = obj["data"]
        h = checked_matrix(row["gram"], 8)
        trace = traces[row["semantic_id"]]
        assert row["trace_sha256"] == row_digest(trace)
        assert trace["rewards"] == row["rewards"]
        tokens = [tuple(o["tokens"]) for o in trace["outcomes"]]
        assert len(tokens) == 8 and all(len(t) == m for t, m in zip(tokens, row["lengths"], strict=True))
        assert row["trajectories"] and all(t["q_sha256"] for t in trace["outcomes"])
        assert all(np.isfinite(t["log_ratios"]).all() for t in row["trajectories"])
        r = row["rewards"]
        item = {
            "seed": row["binding"]["seed"],
            "index": row["binding"]["index"],
            "id": row["semantic_id"],
            "n_correct": sum(r),
            "n_distinct": len(set(tokens)),
            "prefixes": prefixes(tokens),
        }
        repeated = []
        for i, j in itertools.combinations(range(len(tokens)), 2):
            if tokens[i] == tokens[j]:
                gap = max(0.0, h[i, i] + h[j, j] - 2 * h[i, j])
                repeated.append({"i": i, "j": j, "relative_norm": float(np.sqrt(gap / h[i, i]))})
        item["duplicates"] = repeated
        candidates = []
        for reward in (0, 1):
            group = [i for i in range(8) if r[i] == reward]
            for four in itertools.combinations(group, 4):
                if len({tokens[i] for i in four}) != 4:
                    continue
                for j in four[1:]:
                    other = [i for i in four[1:] if i != j]
                    a = pair_radius(h, four[0], j)
                    b = pair_radius(h, *other)
                    candidates.append(
                        {"reward": reward, "pairs": [a, b], "radius": min(a["epsilon"], b["epsilon"])}
                    )
        assert min(np.diag(h)) > 0
        if candidates and np.ptp(r) > 0:
            item["witness"] = max(candidates, key=lambda v: v["radius"])
        results.append(item)
    return results


def analyze(source):
    if not __debug__:
        raise ValueError("Run without -O")
    manifest = (ARCHIVE / "hashes.json").read_bytes()
    assert sha(manifest) == HASHES_SHA
    index = {f["path"]: f for f in json.loads(manifest)["files"]}
    dataset = []
    for seed in SEEDS:
        root = f"RUN-002/seeds/{seed}/diagnostics/"
        prefix = root + "traces/"
        selected = {root + f"hold/row_{i:03d}.json" for i in range(64)}
        names = selected | {name for name in index if name.startswith(prefix) and name.endswith(".json")}
        if source:
            payloads = {name: (source.parent / name).read_bytes() for name in names}
        else:
            with tarfile.open(ARCHIVE / f"evidence_{seed}.tar.gz", "r|gz") as src:
                payloads = {m.name: src.extractfile(m).read() for m in src if m.name in names}
        assert set(payloads) == names
        packets = {k: verify(v, index[k]) for k, v in payloads.items()}
        assert all(obj["sha256"] == row_digest(obj["data"]) for obj in packets.values())
        traces = {packets[k]["data"]["semantic_id"]: packets[k]["data"] for k in names - selected}
        rows = [packets[name] for name in sorted(selected)]
        for i, obj in enumerate(rows):
            tag = obj["data"]["binding"]
            assert (tag["seed"], tag["index"], tag["label"]) == (seed, i, "hold")
        dataset.extend(extract(rows, traces))
    assert len({x["id"] for x in dataset}) == 192
    report = {}
    for seed in (*SEEDS, "pooled"):
        sample = [x for x in dataset if seed == "pooled" or x["seed"] == seed]
        mixed = [x for x in sample if 0 < x["n_correct"] < 8]
        valid = [x for x in mixed if "witness" in x and x["witness"]["radius"] > 0]
        radius = np.array([x["witness"]["radius"] for x in valid])
        prefix = {k: sum(x["prefixes"][k] for x in sample) for k in sample[0]["prefixes"]}
        duplicate = [p["relative_norm"] for x in mixed for p in x["duplicates"]]
        report[str(seed)] = {
            "total": len(sample),
            "mixed": len(mixed),
            "prefixes": prefix,
            "duplicate_pairs": len(duplicate),
            "max_observed_relative_gap": max(duplicate, default=None),
            "mixed_distinct": sum(x["n_distinct"] == 8 for x in mixed),
            "witnesses": len(valid),
            "success_pairs": sum(x["witness"]["reward"] for x in valid),
            "quartiles": np.quantile(radius, [0, 0.25, 0.5, 0.75, 1]).tolist(),
            "robust_count": {str(t): int(sum(radius > t)) for t in (0.01, 0.02, 0.05, 0.10, 0.20, 0.25)},
            "smallest": min(valid, key=lambda x: x["witness"]["radius"]),
        }
    return {
        "scope": "Post-hoc sufficient condition in the unrestricted terminal-score class",
        "hashes": HASHES_SHA,
        "summary": report,
        "rows": dataset,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path)
    result = analyze(parser.parse_args().source)
    print(json.dumps(result, allow_nan=False, indent=2))
