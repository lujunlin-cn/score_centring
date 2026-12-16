"""Post-hoc algebra on sealed RUN-002 group records. No training or new draws.

Use the checked-in evidence or pass D:/Score_centring/exp002-v11/RUN-002.
The first row of every resampling index matrix is the original set of questions.
"""

import argparse
import csv
import json
import sys
import tarfile
from itertools import combinations, product
from pathlib import Path

import numpy as np
from token_evidence import ARCHIVE, HASHES_SHA, RUN, SEEDS, sha, verify

sys.path.insert(0, str(RUN / "verification/independent"))
from recompute import checked_matrix, draw, moments
from recompute import sha as row_digest

K = 8
PAIRS = list(combinations(range(K), 2))
DISJOINT = np.array([[not set(a).intersection(b) for b in PAIRS] for a in PAIRS])
SEPARATE = np.array([[len({i // 2 for i in a + b}) == 4 for b in PAIRS] for a in PAIRS])
SHARED = np.array([[len(set(a).intersection(b)) == 1 for b in PAIRS] for a in PAIRS])
SIGNS = np.array([(1,) + rest for rest in product((-1, 1), repeat=K - 1)])
SPLITS = {"cal": 8, "hold": 64, "initial": 8}


def read_data(folder, manifest, seed):
    files = {
        f"RUN-002/seeds/{seed}/diagnostics/{split}/row_{i:03d}.json": (split, i)
        for split, n in SPLITS.items()
        for i in range(n)
    }
    if folder:
        payloads = {name: (folder.parent / name).read_bytes() for name in files}
    else:
        with tarfile.open(ARCHIVE / f"evidence_{seed}.tar.gz", "r|gz") as src:
            payloads = {m.name: src.extractfile(m).read() for m in src if m.name in files}
    assert set(payloads) == set(files)
    rows = {name: [] for name in SPLITS}
    for path, (split, i) in files.items():
        obj = verify(payloads[path], manifest[path])
        x = obj["data"]
        assert obj["sha256"] == row_digest(x)
        loc = x["binding"]
        assert (loc["seed"], loc["label"], loc["index"]) == (seed, split, i)
        assert len(x["rewards"]) == K and set(x["rewards"]).issubset({0, 1})
        assert (x["raw_gram"] is not None) == (i < 8)
        rows[split].append(x)
    for a, b in zip(rows["initial"], rows["cal"][:4] + rows["hold"][:4], strict=True):
        assert a["trace_sha256"] == b["trace_sha256"] and a["semantic_id"] == b["semantic_id"]
        assert a["rewards"] == b["rewards"] and a["lengths"] == b["lengths"]
    return rows


def direction(row):
    """Given the realized group, compare diagonal and full quadratic forms."""
    x = np.array(row["rewards"], float)
    h = checked_matrix(row["gram"], K)
    f = h.diagonal()
    assert np.all(f > 0)
    c = (x - x.mean()) / (K - 1)
    a = (x - (x @ f - x * f) / (f.sum() - f)) / K
    if np.ptp(x) == 0:
        a.fill(0)
    diag = float((a * a - c * c) @ f)
    full = float(a @ h @ a - c @ h @ c)
    b = float(c @ h @ c)
    ref = moments(row)
    np.testing.assert_allclose(
        [diag, full, b], [ref["D_F"] - ref["D_U"], ref["M_F"] - ref["M_U"], ref["M_U"]], atol=1e-7, rtol=1e-11
    )
    root = np.sqrt(f)
    # Every sign vector specifies a rank-one Gram with the recorded diagonal.
    # It is not a claim of realization by the frozen Qwen parameters.
    examples = (SIGNS @ (a * root)) ** 2 - (SIGNS @ (c * root)) ** 2
    variation = np.outer(a, a) - np.outer(c, c)
    coeff = variation * np.outer(root, root)
    np.fill_diagonal(coeff, 0)
    sensitivity = np.abs(coeff).sum()
    cos = h / np.outer(root, root)
    np.fill_diagonal(cos, 0)
    max_cos = np.abs(cos).max()
    assert abs(full - diag) <= max_cos * sensitivity + 1e-6
    # For a one-quadratic-form query the off-diagonal must factor. Test
    # disjoint 2 by 2 minors, scaling by the largest off-diagonal squared.
    minor = max(
        abs(coeff[i, k] * coeff[j, l] - coeff[i, l] * coeff[j, k])
        for i, j in PAIRS
        for k, l in PAIRS
        if len({i, j, k, l}) == 4
    )
    scale = float(np.abs(coeff).max())
    score_sum = float((a - c) @ h @ (a + c))
    np.testing.assert_allclose(score_sum, full, atol=1e-7, rtol=1e-11)
    pair_cost = 0.0
    for i, j in PAIRS:
        # Upper bound on the population cost of uniform leave-one-out.
        pair_cost += 2 * root[i] * root[j] * x[i] * x[j] / ((K * (K - 1)) ** 2)
    return {
        "seed": row["binding"]["seed"],
        "index": row["binding"]["index"],
        "id": row["semantic_id"],
        "correct": int(x.sum()),
        "mixed": bool(np.ptp(x)),
        "M_U": b,
        "D_U": ref["D_U"],
        "delta_D": diag,
        "delta_M": full,
        "gap": full - diag,
        "lower_numerator": diag - pair_cost,
        "U_penalty_upper": pair_cost,
        "diagonal_positive": bool(diag > 0),
        "full_positive": bool(full > 0),
        "sign_min": float(examples.min()),
        "sign_max": float(examples.max()),
        "sign_min_index": int(np.argmin(examples)),
        "sign_max_index": int(np.argmax(examples)),
        "max_abs_cos": float(max_cos),
        "sensitivity": float(sensitivity),
        "critical_cos": float(abs(diag) / sensitivity) if sensitivity else None,
        "scaled_minor": float(minor / scale**2) if scale else None,
    }


def summarize_directions(entries):
    results = {}
    for seed in (*SEEDS, "pooled"):
        sample = [r for r in entries if r["seed"] == seed or seed == "pooled"]
        mixed = [r for r in sample if r["mixed"]]
        assert all(r["delta_D"] == r["delta_M"] == r["M_U"] == 0 for r in sample if not r["mixed"])
        assert all(min(abs(r["delta_D"]), abs(r["delta_M"])) > 1e-10 * r["M_U"] for r in mixed)
        signs = {
            (a, b): [r for r in mixed if r["diagonal_positive"] == a and r["full_positive"] == b]
            for a, b in product((False, True), repeat=2)
        }
        total = sum(r["M_U"] for r in sample)

        def contribution(rows, name, total=total):
            return sum(r[name] for r in rows) / total

        results[str(seed)] = {
            "questions": len(sample),
            "mixed": len(mixed),
            "zero": len(sample) - len(mixed),
            "same_up": len(signs[True, True]),
            "same_down": len(signs[False, False]),
            "diagnostic": [
                {
                    "d_positive": a,
                    "g_positive": b,
                    "n": len(rows),
                    "d_contribution": contribution(rows, "delta_D"),
                    "g_contribution": contribution(rows, "delta_M"),
                }
                for (a, b), rows in signs.items()
            ],
            "unobserved_direction_both_signs": sum(r["sign_min"] < 0 < r["sign_max"] for r in mixed),
            "minimum_scaled_minor": min(r["scaled_minor"] for r in mixed),
            "minimum_absolute_difference_ratio": min(
                min(abs(r["delta_D"]), abs(r["delta_M"])) / r["M_U"] for r in mixed
            ),
            "critical_cos_median": float(np.median([r["critical_cos"] for r in mixed])),
            "exact_radius_cases": sum(r["critical_cos"] <= 1 / (K - 1) for r in mixed),
            "own_max_cos_certifies": sum(r["critical_cos"] > r["max_abs_cos"] for r in mixed),
            "normalized_abs_gap": sum(abs(r["gap"]) for r in mixed) / total,
            "switches": [
                {
                    "seed": r["seed"],
                    "index": r["index"],
                    "correct": r["correct"],
                    "d": r["delta_D"] / r["M_U"],
                    "g": r["delta_M"] / r["M_U"],
                }
                for r in mixed
                if r["diagonal_positive"] != r["full_positive"]
            ],
        }
    return results


def detailed(row):
    """Disjoint pair products estimate products of conditional means, at fixed prompt."""
    s = checked_matrix(row["gram"], K)
    a = checked_matrix(row["raw_gram"], K)
    j = np.array(row["cross_gram"], float)
    checked_matrix(np.block([[s, j], [j.T, a]]), 2 * K)
    e = a + s - j - j.T
    x = np.array(row["rewards"], float)
    c = (x - x.mean()) / (K - 1)
    eye = np.eye(K)
    vectors = np.array([0.5 * (x[i] - x[k]) * (eye[i] - eye[k]) for i, k in PAIRS])
    np.testing.assert_allclose(vectors.mean(axis=0), c, rtol=0, atol=1e-14)

    def inner(h):
        return (vectors @ h @ vectors.T)[DISJOINT].mean()

    def components(h):
        products = vectors @ h @ vectors.T
        second = products[DISJOINT].mean()
        first = 4 * (products[SHARED].mean() - second)
        remainder = 2 * (products.diagonal().mean() - second - first / 2)
        np.testing.assert_allclose(first / K + remainder / (K * (K - 1)), c @ h @ c - second, atol=1e-7)
        return first, remainder

    sc = c @ s @ c
    raw = c @ a @ c
    diff = c @ e @ c
    mu2 = inner(s)
    bias2 = inner(e)
    alpha = inner(j - s)
    excess = raw - sc - 2 * alpha
    var_diff = raw - sc - inner(a) + mu2
    distinct_microbatches = raw - sc - 2 * (vectors @ (j - s) @ vectors.T)[SEPARATE].mean()
    first, remainder = components(a - s)
    numerator = sc + raw - 2 * c @ j @ c
    np.testing.assert_allclose(numerator, diff, rtol=1e-9, atol=1e-7)
    np.testing.assert_allclose(excess, var_diff + bias2, atol=1e-7)
    np.testing.assert_allclose(raw - sc, diff + 2 * (c @ (j - s) @ c), atol=1e-7)
    mixed = float(np.ptp(x) > 0)
    cosine = (c @ j @ c) / np.sqrt(sc * raw) if mixed else 0.0
    assert abs(cosine) <= 1 + 1e-9
    return {
        "mixed": mixed,
        "sc": sc,
        "raw": raw,
        "diff": diff,
        "sc_mean_sq": mu2,
        "bias_sq": bias2,
        "target_by_shift": alpha,
        "var_diff": var_diff,
        "mse_diff": excess,
        "empirical_inner": c @ j @ c,
        "cosine_sum": cosine,
        "raw_above": float(raw > sc),
        "raw_target_diff": var_diff - bias2,
        "separate_mse": distinct_microbatches,
        "first_diff": first,
        "remainder_diff": remainder,
    }


def resampled(group, idx, names):
    return {k: np.array([r[k] for r in group])[idx].mean(axis=1) for k in names}


def pool(tables):
    blocks = list(tables)
    return {k: np.mean([table[k] for table in blocks], axis=0) for k in blocks[0]}


def estimates(table, detail=False):
    if detail:
        base = table["sc"]
        data = dict(table)
        metrics = [
            "raw",
            "diff",
            "sc_mean_sq",
            "bias_sq",
            "target_by_shift",
            "var_diff",
            "mse_diff",
            "raw_target_diff",
            "separate_mse",
            "first_diff",
            "remainder_diff",
        ]
        for key in metrics:
            data[key + "_over_sc"] = np.divide(
                table[key], base, out=np.full_like(base, np.nan), where=base > 0
            )
        count = table["mixed"]
        data["mean_cosine_mixed"] = np.divide(
            table["cosine_sum"], count, out=np.full_like(count, np.nan), where=count > 0
        )
        scale = np.sqrt(table["raw"] * table["sc"])
        data["stacked_cosine"] = np.divide(
            table["empirical_inner"], scale, out=np.full_like(scale, np.nan), where=scale > 0
        )
    else:
        base = table["M_U"]
        data = {
            **table,
            "d": table["delta_D"] / base,
            "g": table["delta_M"] / base,
            "r": table["gap"] / base,
            "lower_over_D_U": table["lower_numerator"] / table["D_U"],
        }
    return summarize_absolute(data)


def summarize_absolute(data):
    output = {}
    for name, values in data.items():
        draws = values[1:][np.isfinite(values[1:])]
        assert np.isfinite(values[0])
        output[name] = {
            "value": float(values[0]),
            "sd": float(draws.std(ddof=1)),
            "valid": len(draws),
            "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
        }
    return output


def analyze(folder):
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    raw = (ARCHIVE / "hashes.json").read_bytes()
    assert sha(raw) == HASHES_SHA and DISJOINT.sum() == 420 and SEPARATE.sum() == 96
    manifest = {r["path"]: r for r in json.loads(raw)["files"]}
    stats = verify(
        (RUN / "logs/statistics.json").read_bytes(), manifest["RUN-002/result/logs/statistics.json"]
    )
    numerical, rows, checkpoint = {}, [], {}
    slices = ("cal", "hold", "initial", "matched")
    details = {name: {} for name in slices}
    pairs = {}
    for seed, frozen in zip(SEEDS, stats["seeds"], strict=True):
        source = read_data(folder, manifest, seed)
        hashes = {}
        idx = draw(seed, "hold", 64, hashes)
        cal = draw(seed, "detail_cal", 8, hashes)
        hold = draw(seed, "detail_hold", 8, hashes)
        assert all(hashes[key] == frozen["index_hashes"][key] for key in hashes)
        checkpoint[str(seed)] = hashes
        obs = [direction(r) for r in source["hold"]]
        rows.extend(obs)
        numerical[str(seed)] = resampled(
            obs, idx, ["M_U", "D_U", "delta_D", "delta_M", "gap", "lower_numerator", "U_penalty_upper"]
        )
        # The first four calibration and first four holdout rows have initial replays.
        # Use the original resampling keys. Draws outside the matched subset
        # receive zero weight in both members, as in the frozen diagnostic.
        chosen = np.column_stack([cal, hold + 8])
        paired_idx = (chosen // 8) * 4 + chosen % 4
        select = (chosen % 8) < 4
        pairs[str(seed)] = {}
        for name, indices in (("cal", cal), ("hold", hold), ("initial", paired_idx), ("matched", paired_idx)):
            inputs = source["cal"][:4] + source["hold"][:4] if name == "matched" else source[name][:8]
            records = [detailed(r) for r in inputs]
            if name in ("initial", "matched"):
                table = {}
                n = select.sum(axis=1)
                for key in records[0]:
                    sampled = np.array([r[key] for r in records])[indices]
                    table[key] = np.divide(
                        (sampled * select).sum(axis=1), n, out=np.full(len(n), np.nan), where=n > 0
                    )
            else:
                table = resampled(records, indices, records[0].keys())
            details[name][str(seed)] = table
            pairs[str(seed)][name] = records
    assert len({row["id"] for row in rows}) == 192
    result = {
        "analysis": "Exploratory reanalysis of RUN-002, conditional on three frozen runs",
        "hashes_sha256": HASHES_SHA,
        "verified_rows": 240,
        "resampling": checkpoint,
        "sign_counts": summarize_directions(rows),
        "directions": {},
        "score": {},
        "leave_one": {},
    }
    numerical["pooled"] = pool(numerical.values())
    for seed, table in numerical.items():
        metrics = estimates(table)
        for k in ("d", "g", "r"):
            ref = frozen_metrics(seed, k)
            np.testing.assert_allclose([metrics[k]["value"], *metrics[k]["ci95"]], ref, atol=1e-12)
        result["directions"][seed] = metrics
    for name, blocks in details.items():
        blocks["pooled"] = pool(blocks.values())
        result["score"][name] = {s: estimates(block, True) for s, block in blocks.items()}
    for seed in (*map(str, SEEDS), "pooled"):
        before = details["initial"][seed]
        after = details["matched"][seed]
        contrast = {k: after[k] - before[k] for k in ("mse_diff", "var_diff", "bias_sq", "diff")}
        result["score"].setdefault("matched_minus_initial", {})[seed] = summarize_absolute(contrast)
    for name in slices:
        # Delete a question, or a whole seed, always retaining equal weight across surviving seeds.
        blocks = [
            np.array(
                [[r[k] for k in ("sc", "raw", "mse_diff", "var_diff", "bias_sq")] for r in pairs[s][name]]
            )
            for s in pairs
        ]
        vectors = []
        for i in range(len(blocks)):
            for drop in range(9):
                items = [b.mean(axis=0) for j, b in enumerate(blocks) if i != j]
                if drop < 8:
                    items.append(np.delete(blocks[i], drop, axis=0).mean(axis=0))
                total = np.mean(items, axis=0)
                vectors.append(total[1:] / total[0])
        v = np.asarray(vectors)
        result["leave_one"][name] = {
            "n": len(vectors),
            "fields": ["raw", "mse_diff", "var_diff", "bias_sq"],
            "min": v.min(axis=0).tolist(),
            "max": v.max(axis=0).tolist(),
        }
    result["detail_rows"] = pairs
    return result, rows


def frozen_metrics(seed, key):
    with (RUN / "metrics.csv").open(encoding="utf-8", newline="") as fh:
        (row,) = [r for r in csv.DictReader(fh) if r["metric"] == key and r["group"] == seed]
    return [float(row[k]) for k in ("estimate", "ci95_low", "ci95_high")]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path)
    parser.add_argument("--rows", action="store_true", help="Print per-prompt CSV instead of JSON")
    args = parser.parse_args()
    result, holdout = analyze(args.run)
    if args.rows:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(holdout[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(holdout)
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
