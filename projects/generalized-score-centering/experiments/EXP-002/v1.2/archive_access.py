"""Post hoc recovery diagnostics on the existing EXP-002 v1.1 RUN-002 receipts.

Use Python 3.11 with NumPy. Read the Git evidence in place or pass the local
RUN-002 directory. All draws below reconstruct the frozen bootstrap indices.
No model calls or additional sampled trajectories.
"""

import argparse
import csv
import io
import json
import math
import sys
import tarfile
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v1.1/review"))
from group_evidence import ARCHIVE, HASHES_SHA, RUN, SEEDS, checked_matrix, draw, row_digest, sha, verify

K = 8
VOCAB = 151936
SPLITS = {"cal": 32, "hold": 64, "initial": 8}
LABELS = ("initial", "A32", "B32")
SUBSETS = {m: np.array(list(combinations(range(K), m))) for m in range(1, K + 1)}
TOL_BITS = 30


def records(folder, seed, catalog, *, include_batches=False):
    base = f"RUN-002/seeds/{seed}/"
    names = {"policies.json"}
    names.update(f"diagnostics/{part}/row_{i:03d}.json" for part, n in SPLITS.items() for i in range(n))
    names.update(f"eval/{label}/{i:02d}.json" for label in LABELS for i in range(32))
    names.update(k[len(base):] for k in catalog if k.startswith(base + "diagnostics/traces/"))
    assert len(names) == 297
    if include_batches:
        names.update(f"diagnostics/hold/batch_{i:02d}.json" for i in range(K))
    if folder:
        payloads = {k: (folder / f"seeds/{seed}" / k).read_bytes() for k in names}
    else:
        payloads = {}
        with tarfile.open(ARCHIVE / f"evidence_{seed}.tar.gz", "r|gz") as src:
            for member in src:
                short = member.name.removeprefix(base)
                if short in names:
                    assert member.name == base + short and short not in payloads
                    payloads[short] = src.extractfile(member).read()
    assert set(payloads) == names
    data = {}
    for name, raw in payloads.items():
        doc = verify(raw, catalog[base + name])
        assert row_digest(doc["data"]) == doc["sha256"]
        data[name] = doc["data"]
    return data


def trace_check(trace, binding, policies, label, index):
    point = "A32" if label in ("hold", "cal") else label
    assert (binding["label"], binding["index"], binding["seed"]) == (label, index, policies["seed"])
    assert binding["policy_sha256"] == policies[point]
    assert binding["policies_sha256"] == row_digest(policies)
    assert binding["semantic_id"] == trace["semantic_id"]
    outputs, rewards = trace["outcomes"], trace["rewards"]
    assert len(outputs) == K and [out["reward"] for out in outputs] == rewards
    assert set(rewards) <= {0, 1} and len(trace["normalization"]) == K // 2
    assert all(pair["shape"][1:] == [2, VOCAB] for pair in trace["normalization"])
    lengths = [len(o["tokens"]) for o in outputs]
    assert lengths == [t for pair in trace["normalization"] for t in pair["lengths"]]
    assert sum(lengths) == trace["valid_tokens"]
    for out, n in zip(outputs, lengths, strict=True):
        assert 1 <= n <= 1024 and out["truncated"] == (out["tokens"][-1] != 151645)
    return lengths


def prefix_census(trace):
    """Only follow branches with two or more visitors. All other suffixes are unique."""
    tokens = [out["tokens"] for out in trace["outcomes"]]
    rewards = trace["rewards"]
    weight = [K * r - sum(rewards) for r in rewards]
    shared_lengths = [0] * K
    frontier = [list(range(K))]
    count = active = active_visits = mass = 0
    depth = 0
    while frontier:
        following = []
        for indices in frontier:
            current = [i for i in indices if depth < len(tokens[i])]
            if len(current) < 2:
                continue
            count += 1
            a = sum(weight[i] for i in current)
            if a:
                active += 1
                active_visits += len(current)
                mass += a * a
            branches = defaultdict(list)
            for i in current:
                branches[tokens[i][depth]].append(i)
                shared_lengths[i] += 1
            following.extend(branch for branch in branches.values() if len(branch) > 1)
        frontier = following
        depth += 1
    single = trace["valid_tokens"] - sum(shared_lengths)
    active_single = single if any(weight) else 0
    return dict(
        tokens=trace["valid_tokens"],
        shared_visits=sum(shared_lengths),
        unique_prefixes=count + single,
        active_prefixes=active + active_single,
        active_visits=active_visits + active_single,
        active_singletons=active_single,
        shared_weight=mass / (K * (K - 1)) ** 2,
    ), shared_lengths


def diagnostic(row, trace, lengths, shared):
    assert row_digest(trace) == row["trace_sha256"]
    assert row["lengths"] == lengths and row["rewards"] == trace["rewards"]
    assert [t["response"] for t in row["trajectories"]] == list(range(K))
    result = []
    for i, trajectory in enumerate(row["trajectories"]):
        length, peer = lengths[i], shared[i]
        tv, kl = trajectory["tv_qp"], trajectory["kl_qp"]
        logs = np.array(trajectory["log_ratios"])
        assert len(logs) == length and np.isfinite(logs).all()
        assert 0 <= tv <= 1 and 2 * tv * tv <= kl + 1e-12
        proxy = trajectory["proxy"]
        assert proxy == row["proxy"][i] and 0 <= proxy <= 2 * length
        # tau = 1 - q(y), and q(y) <= min(1,exp(log q(y) - log p(y))).
        lower = np.expm1(np.minimum(logs, 0)) ** 2
        remaining = max(proxy - 2 * peer, 0.)
        tail_lb = max(remaining / 2, lower[peer:].sum())
        tail_ub = min(length - peer, proxy * (1 - 1 / VOCAB) - lower[:peer].sum())
        assert 0 <= tail_lb <= tail_ub + 1e-10
        a = (K * row["rewards"][i] - sum(row["rewards"])) / (K * (K - 1))
        result.append(dict(
            length=length, shared=peer, tv=tv, kl=kl, proxy=proxy, correct=row["rewards"][i],
            above_ratio_two=int((abs(logs) > math.log(2)).sum()),
            min_tv_count=max(0, math.ceil(length * (tv - 0.125) / 0.875 - 1e-9)),
            min_q_half_count=max(0, math.ceil(length - 4 * proxy - 1e-9)),
            selected_tv=-np.expm1(np.minimum(-logs, 0)).sum(),
            single_weight=a * a * (length - peer),
            single_tail_lb=a * a * tail_lb,
            single_tail_ub=a * a * tail_ub,
        ))
    return result


def summarize_tokens(rows):
    data = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    n, tv = data["length"], data["tv"]
    return dict(
        responses=len(rows), tokens=int(n.sum()), correct=int(data["correct"].sum()),
        length_median=float(np.median(n)),
        tv_by_response=tv.mean(), tv_by_token=np.average(tv, weights=n),
        tv_q05_q50_q95=np.quantile(tv, [0.05, 0.5, 0.95]).tolist(),
        tv_le_eighth_responses=int((tv <= .125).sum()),
        min_tv_gt_eighth_tokens=int(data["min_tv_count"].sum()),
        ratio_outside_half_to_two=int(data["above_ratio_two"].sum()),
        min_selected_q_gt_half=int(data["min_q_half_count"].sum()),
        selected_action_tv_by_token=data["selected_tv"].sum() / n.sum(),
        proxy_by_token=data["proxy"].sum() / n.sum(), singleton_share=1 - data["shared"].sum() / n.sum(),
    )


def summarize_census(census, responses=None):
    total = {k: sum(r[k] for r in census) for k in census[0]}
    total["singleton_share"] = 1 - total["shared_visits"] / total["tokens"]
    if responses:
        single = sum(r["single_weight"] for r in responses)
        denom = single + total["shared_weight"]
        total["weighted_tail_squared"] = [
            sum(r["single_tail_lb"] for r in responses) / denom,
            (sum(r["single_tail_ub"] for r in responses) + total["shared_weight"]) / denom,
        ]
        total["singleton_weight_share"] = single / denom
    return total


def pd_determinant(matrix):
    """Bareiss elimination. Return zero if a leading principal minor is nonpositive."""
    a = matrix.copy()
    last = 1
    for i in range(len(a)):
        pivot = a[i, i]
        if pivot <= 0:
            return 0
        trailing = a[i + 1:, i + 1:]
        num = pivot * trailing - np.outer(a[i + 1:, i], a[i, i + 1:])
        # dtype=object keeps arbitrarily large integer intermediates exact.
        assert (num % last == 0).all()
        trailing[:] = num // last
        last = pivot
    return last


def certificate(joint, reward):
    """Use the exact binary64 entries, integer numerators and the stated error radius."""
    common = max(x.as_integer_ratio()[1] for x in joint.flat)
    scaled = np.array([[int(x * common) for x in row] for row in joint], dtype=object)
    eta = scaled.trace()
    scale = common * (1 << TOL_BITS)
    eye = np.eye(K, dtype=object)
    minus = scaled * (1 << TOL_BITS) - eta * np.eye(2 * K, dtype=object)
    upper = minus[:K, :K] + 2 * eta * eye
    # Positive definite for every nonzero (c,b) implies an all-c bound of 11/50.
    universal = 50 * minus
    universal[:K, :K] -= 11 * upper
    certified = pd_determinant(universal) > 0
    factor = K * (K - 1)
    w = np.array([K * r - sum(reward) for r in reward], dtype=object)
    target_upper = Fraction(w @ upper @ w, scale * factor**2)
    xe = minus[K:, K:]
    v = minus[K:, :K] @ w
    t = w @ minus[:K, :K] @ w

    def schur(amount):
        box = np.empty((K + 1, K + 1), dtype=object)
        box[:K, :K] = xe + amount * eye
        box[:K, K] = box[K, :K] = v
        box[K, K] = t - amount * factor**2
        determinant = pd_determinant(box)
        if not determinant:
            return Fraction(0)
        return Fraction(determinant, pd_determinant(box[:K, :K]) * scale * factor**2)

    free, constrained = schur(0), schur(2 * eta)
    assert 0 <= free <= target_upper and 0 <= constrained <= target_upper
    return certified, target_upper, free, max(free, constrained)


def oracle_projection(row):
    s, x, j = (np.array(row[key]) for key in ("gram", "raw_gram", "cross_gram"))
    joint = checked_matrix(np.block([[s, j], [j.T, x]]), 2 * K)
    reward = row["rewards"]
    c = (np.array(reward) - np.mean(reward)) / (K - 1)
    target, raw, v = c @ s @ c, c @ x @ c, j.T @ c
    certified, upper, free, constrained = certificate(joint, reward)
    scale_only = target - (c @ v) ** 2 / raw if raw else 0.
    fits = [target - v @ np.linalg.pinv(x, rcond=t) @ v for t in (1e-8, 1e-12)]
    assert 0 <= fits[0] <= scale_only + 1e-6 and fits[1] >= 0
    if certified:
        assert free >= Fraction(11, 50) * upper
    return dict(
        target=target, ordinary=raw, scale_only=scale_only,
        pinv=fits[0], pinv_12=fits[1], error_at_unit_scale=target + raw - 2 * c @ v,
        all_c_certificate=certified, target_upper=upper, free=free, bounded=constrained,
    )


def estimate(values):
    draws = values[1:][np.isfinite(values[1:])]
    assert math.isfinite(values[0]) and len(draws) > 0
    return dict(value=values[0], valid=len(draws), ci95=np.quantile(draws, [.025, .975]).tolist())


def ratio(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)


def bootstrap(rows, idx, mask=None):
    values = np.array(rows, dtype=float)[idx]
    if mask is None:
        return values.mean(axis=1)
    return ratio((values * mask).sum(axis=1), mask.sum(axis=1))


def pool(parts):
    return {k: np.mean([p[k] for p in parts], axis=0) for k in parts[0]}


def projection_report(records, tables):
    total = sum(r["target_upper"] for r in records)
    bounds = {}
    for key in ("free", "bounded"):
        bound = sum(r[key] for r in records) / total
        bounds[key] = (bound * 10**9).__floor__() / 10**9
    pooled = pool(tables)
    out = {key: estimate(ratio(pooled[key], pooled["target"]))
           for key in ("ordinary", "scale_only", "pinv", "pinv_12", "error_at_unit_scale")}
    out["per_seed_pinv"] = [ratio(t["pinv"], t["target"])[0] for t in tables]
    out["exact_lower_rounded_down"] = bounds
    out["all_c_certified"] = sum(int(r["all_c_certificate"]) for r in records)
    out["mixed"] = sum(int(r["target"] > 0) for r in records)
    out["mixed_certified"] = sum(int(r["all_c_certificate"] and r["target"] > 0) for r in records)
    return out


def estimation_forms(correlation, m):
    """Padded inverse principal blocks for every admissible subset."""
    subsets = SUBSETS[m]
    a, b = subsets[:, :, None], subsets[:, None, :]
    forms = np.zeros((len(subsets), K, K))
    forms[np.arange(len(subsets))[:, None, None], a, b] = np.linalg.inv(correlation[a, b])
    return forms


def design_bounds(forms, coefficients):
    """Dual witnesses and primal feasible designs bracket the oracle second moment.

    The barrier is only a way to find witnesses. Every feasible design gives an
    upper bound and every nonzero dual vector gives a lower bound.
    """
    z = np.zeros(K)
    scale = np.linalg.norm(coefficients)
    direction = coefficients / scale
    upper, lower = math.inf, 0.
    for stage in range(13):
        mu = 0.2**stage / len(forms)
        for _ in range(45):
            v = forms @ z
            gaps = 1 - v @ z
            weights = 2 * mu / gaps
            matrix = np.einsum("i,ijk->jk", weights, forms)
            gradient = direction - matrix @ z
            hessian = matrix + v.T @ ((2 * weights / gaps)[:, None] * v)
            step = np.linalg.solve(hessian, gradient)
            if step @ gradient < 1e-17:
                break
            for _ in range(50):
                proposal = z + step
                new = 1 - forms @ proposal @ proposal
                if new.min() > 0 and direction @ step + mu * np.log(new / gaps).sum() >= 0.1 * step @ gradient:
                    z = proposal
                    break
                step *= .5
        probability = 1 / (1 - forms @ z @ z)
        probability /= probability.sum()
        matrix = np.einsum("i,ijk->jk", probability, forms)
        upper = min(upper, direction @ np.linalg.solve(matrix, direction))
        lower = max(lower, (direction @ z) ** 2 / np.max(forms @ z @ z))
        if upper - lower < 1e-7 * upper:
            break
    assert 0 < lower <= upper * (1 + 1e-10)
    return scale**2 * np.array([lower, upper])


def block_designs(rewards, lengths, m):
    """Uniform subsets and balanced reward strata with inverse inclusion weights."""
    sets = SUBSETS[m]
    chosen = np.zeros((len(sets), K))
    chosen[np.arange(len(sets))[:, None], sets] = 1
    yield "uniform", chosen, np.full(len(sets), 1 / len(sets))
    if m == 1:
        sizes = np.bincount(rewards)
        yield "balanced", chosen, .5 / sizes[rewards]
    else:
        hits = chosen @ rewards
        # Split evenly, divert excess when a stratum is exhausted.
        # Ties use lower expected token count, then fewer positive responses.
        def objective(n):
            return abs(2 * n - m), (chosen[hits == n] @ lengths).mean(), n

        best = min(np.unique(hits), key=objective)
        balanced = chosen[hits == best]
        yield "balanced", balanced, np.full(len(balanced), 1 / len(balanced))


def block_curve(row, certified):
    rewards = np.array(row["rewards"], dtype=int)
    lengths = np.array(row["lengths"])
    c = (rewards - rewards.mean()) / (K - 1)
    s = checked_matrix(row["gram"], K)
    target = c @ s @ c
    full = row["raw_gram"] is not None
    if full:
        x, j = (np.array(row[key]) for key in ("raw_gram", "cross_gram"))
        difference = s + x - j - j.T
    curve = defaultdict(list)
    curve["target"] = target
    curve["mixed_tokens"] = int(lengths.sum()) if target else 0
    curve["all_tokens"] = int(lengths.sum())
    if certified:
        assert full
        residual = s - j @ np.linalg.solve(x, j.T)
        d = np.sqrt(residual.diagonal())
        correlation = residual / np.outer(d, d)
        vector = c * d
        energy = c @ residual @ c
    for m in range(1, K + 1):
        if target:
            for key, mask, probability in block_designs(rewards, lengths, m):
                pi = probability @ mask
                assert np.all(pi > 0) and abs(pi.sum() - m) < 1e-12
                errors = c * (mask / pi - 1)
                np.testing.assert_allclose(probability @ errors, 0., atol=1e-15)
                risk = probability @ np.einsum("ij,ij->i", errors @ s, errors)
                curve[key].append(risk)
                curve[key + "_tokens"].append(pi @ lengths)
                if full:
                    cv = probability @ np.einsum("ij,ij->i", errors @ difference, errors)
                    curve[key + "_raw_control"].append(cv)
            # Independent simple-random-sampling variance check.
            variance = K * (c**2 @ s.diagonal()) - target
            expected = (K - m) * variance / (m * (K - 1))
            np.testing.assert_allclose(curve["uniform"][-1], expected, rtol=1e-11, atol=1e-8)
        if certified and target and m < K:
            forms = estimation_forms(correlation, m)
            best = energy - np.max(forms @ (correlation @ vector) @ (correlation @ vector))
            if m == 1:
                minimum = np.linalg.norm(vector, 1) ** 2
                lower = upper = minimum - energy
            else:
                lower, upper = design_bounds(forms, vector) - energy
            assert -1e-6 < best <= lower + 1e-6 <= upper + 1e-5
            assert upper - lower <= target * 1e-5
            assert lower <= min(curve["uniform"][-1], curve["balanced"][-1]) + 1e-6
            curve["oracle_any"].append(best)
            curve["oracle_unbiased_lower"].append(lower)
            curve["oracle_unbiased_upper"].append(upper)
    for key in ("uniform", "balanced"):
        curve.setdefault(key, [0.] * K)
        curve.setdefault(key + "_tokens", [0.] * K)
        if full:
            curve.setdefault(key + "_raw_control", [0.] * K)
    if certified:
        for key in ("oracle_any", "oracle_unbiased_lower", "oracle_unbiased_upper"):
            curve.setdefault(key, [0.] * (K - 1)).append(0.)
    return dict(curve)


def curve_report(blocks):
    """Resample question groups with their exact design risk, never individual tokens."""
    summaries = []
    for cases, idx in blocks:
        keys = set.intersection(*(set(row) for row in cases))
        summaries.append({key: bootstrap([row[key] for row in cases], idx)
                          for key in sorted(keys) if not key.startswith("oracle_")})
    tables = pool(summaries)
    target = tables["target"][:, None]
    result = {}
    for key, values in tables.items():
        if values.ndim != 2:
            continue
        unit = tables["mixed_tokens"][:, None] if key.endswith("_tokens") else target
        relative = ratio(values, unit)
        result[key] = [estimate(relative[:, j]) for j in range(K)]
    result["balanced_minus_uniform"] = [
        estimate(ratio(tables["balanced"][:, j] - tables["uniform"][:, j], tables["target"]))
        for j in range(K)
    ]
    result["per_seed_balanced"] = [(part["balanced"][0] / part["target"][0]).tolist() for part in summaries]
    result["mean_squared_target"] = tables["target"][0]
    result["mixed_share_of_tokens"] = tables["mixed_tokens"][0] / tables["all_tokens"][0]
    return result


def projections_for_seed(stats, per_split, indices, tables, records, identifiers):
    joined = np.column_stack([indices["detail_cal"], indices["detail_hold"] + K])
    keep = joined % K < 4
    matched = (joined // K) * 4 + joined % 4
    for label in ("initial", "matched", "cal", "hold"):
        if label in ("initial", "matched"):
            idx, mask = matched, keep
        else:
            idx, mask = indices["detail_" + label], None
        rows = per_split[label][:K]
        projections = [r["projection"] for r in rows]
        records[label].extend(projections)
        table = {}
        for key in ("target", "ordinary", "pinv", "pinv_12", "scale_only", "error_at_unit_scale"):
            table[key] = bootstrap([r[key] for r in projections], idx, mask)
        tables[label].append(table)
        if label == "matched":
            continue
        for i, (row, proj) in enumerate(zip(rows, projections, strict=True)):
            identifiers.append(dict(
                seed=stats["seed"], split=label, index=i, semantic_id=row["id"],
                all_c_certificate=proj["all_c_certificate"], target=proj["target"], pinv=proj["pinv"],
                free_lower=float(proj["free"]), bounded_lower=float(proj["bounded"]),
                target_upper=float(proj["target_upper"]),
            ))


def tv_summary(per_split, indices, tv_tables):
    for label in ("hold", "cal"):
        idx = indices[label]
        flat = [row["responses"] for row in per_split[label]]
        response_tv = [np.mean([r["tv"] for r in group]) for group in flat]
        token_tv = [sum(r["length"] * r["tv"] for r in group) for group in flat]
        lengths = [sum(r["length"] for r in group) for group in flat]
        tv_tables[label].append(dict(
            response=bootstrap(response_tv, idx),
            token_sum=bootstrap(token_tv, idx),
            lengths=bootstrap(lengths, idx),
        ))


def compare_estimate(computed, expected):
    assert computed["valid"] == expected["valid"]
    np.testing.assert_allclose([computed["value"], *computed["ci95"]],
                               [expected["value"], *expected["ci95"]], rtol=1e-10, atol=1e-14)


def coupling_summary(folder):
    """Witness violations using only emitted actions. No unobserved logits are imputed."""
    raw = (ARCHIVE / "hashes.json").read_bytes()
    assert sha(raw) == HASHES_SHA
    catalog = {r["path"]: r for r in json.loads(raw)["files"]}
    values = defaultdict(list)
    for seed in SEEDS:
        data = records(folder, seed, catalog)
        policies = data["policies.json"]
        for label, count in SPLITS.items():
            for i in range(count):
                row = data[f"diagnostics/{label}/row_{i:03d}.json"]
                trace = data["diagnostics/traces/" + row["semantic_id"] + ".json"]
                trace_check(trace, row["binding"], policies, label, i)
                assert row_digest(trace) == row["trace_sha256"] and row["rewards"] == trace["rewards"]
                census, shared = prefix_census(trace)
                logs = [t["log_ratios"] for t in row["trajectories"]]
                assert [len(v) for v in logs] == row["lengths"]
                observed = -np.concatenate(logs)
                assert np.isfinite(observed).all()
                values[label, "all"].append((seed, observed))
                if len(set(row["rewards"])) > 1:
                    tail = -np.concatenate([v[h:] for v, h in zip(logs, shared, strict=True)])
                    assert len(tail) == census["active_singletons"] > 0
                    values[label, "active_singletons"].append((seed, tail))
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["split", "prefixes", "seed", "groups", "tokens", "p_over_q_gt",
                     "groups_with_witness", "tokens_with_witness", "max_observed_p_over_q",
                     "common_beta_ceiling", "min_abs_log_margin"])
    for (label, setting), groups in sorted(values.items()):
        for seed in [*SEEDS, "all"]:
            logs = [v for key, v in groups if key == seed or seed == "all"]
            full = np.concatenate(logs)
            maximum = math.exp(full.max())
            for threshold in (2, 5, 10, 20, 50, 100, 1000):
                cutoff = math.log(threshold)
                hits = int(np.sum(full > cutoff))
                hit_groups = sum(int(v.max() > cutoff) for v in logs)
                writer.writerow([label, setting, seed, len(logs), len(full), threshold, hit_groups, hits,
                                 maximum, 2 / maximum, abs(full - cutoff).min()])
    return out.getvalue()


def training_scale(folder):
    """Synthetic, fixed-trajectory, pre-clip estimation errors at the archived H5 scale."""
    raw = (ARCHIVE / "hashes.json").read_bytes()
    assert sha(raw) == HASHES_SHA
    catalog = {r["path"]: r for r in json.loads(raw)["files"]}
    stats = verify((RUN / "logs/statistics.json").read_bytes(), catalog["RUN-002/result/logs/statistics.json"])
    rows_out = []
    indexed = []
    for seed, frozen in zip(SEEDS, stats["seeds"], strict=True):
        data = records(folder, seed, catalog, include_batches=True)
        hashes = {}
        indices = draw(seed, "batch", K, hashes)
        assert frozen["seed"] == seed and hashes["batch"] == frozen["index_hashes"]["batch"]
        groups = []
        for b in range(K):
            receipt = data[f"diagnostics/hold/batch_{b:02d}.json"]
            assert (receipt["seed"], receipt["split"], receipt["start"]) == (seed, "hold", b * K)
            rows = [data[f"diagnostics/hold/row_{i:03d}.json"] for i in range(b * K, (b + 1) * K)]
            assert [row_digest(r) for r in rows] == receipt["rows_sha256"]
            basis = receipt["basis"]
            gram = checked_matrix(basis["gram"], 2)
            tokens = sum(sum(r["lengths"]) for r in rows)
            assert tokens == basis["tokens"]
            factor = 14 / tokens
            norm = factor * math.sqrt(gram[0, 0])
            assert norm > 1
            curves = [block_curve(r, False) for r in rows]
            values = dict(target=norm**2)
            for method in ("uniform", "balanced"):
                variance = factor**2 * np.sum([x[method] for x in curves], axis=0)
                values[method] = variance
                values[method + "_clip_bound"] = np.minimum(
                    4., (np.sqrt(4 * variance / (variance + (norm + 1)**2)) + 2e-6) ** 2
                )
                values[method + "_clip_bound"][-1] = 0.
                values[method + "_sign_bound"] = variance / (variance + norm**2)
            groups.append(values)
            for m in range(K):
                rows_out.append(dict(
                    seed=seed, batch=b, m=m+1, tokens=tokens, h5_norm=norm,
                    **{key: v[m] for key, v in values.items() if key != "target"},
                ))
        indexed.append({key: bootstrap([r[key] for r in groups], indices) for key in groups[0]})
    pooled = pool(indexed)
    norms = [r["h5_norm"] for r in rows_out if r["m"] == 1]
    np.testing.assert_allclose(np.mean(norms), stats["metrics"]["batch_token_U_norm"]["value"])
    difference = (pooled["balanced"] - pooled["uniform"]) / pooled["target"][:, None]
    for i in range(K):
        summary = estimate(difference[:, i])
        for row in rows_out[i::K]:
            assert row["m"] == i + 1
            row.update(
                pooled_mse_difference_relative=summary["value"],
                pooled_ci95_low=summary["ci95"][0], pooled_ci95_high=summary["ci95"][1],
            )
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows_out[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows_out)
    return out.getvalue()


def analyze(folder):
    raw = (ARCHIVE / "hashes.json").read_bytes()
    assert sha(raw) == HASHES_SHA
    catalog = {r["path"]: r for r in json.loads(raw)["files"]}
    stats = verify((RUN / "logs/statistics.json").read_bytes(), catalog["RUN-002/result/logs/statistics.json"])
    tables, projections, tv_tables, curves = (defaultdict(list) for _ in range(4))
    diagnostic_rows, evaluations = defaultdict(list), defaultdict(list)
    report = dict(
        scope="Post hoc analysis of frozen Qwen3-0.6B groups, no new model measurements",
        source_manifest=HASHES_SHA, sealed_seed_files=0, grouped_resamples=5000,
        relative_gram_tolerance=2.**-TOL_BITS, dimensions=VOCAB,
        diagnostic={}, self_evaluation={}, projection={}, block_queries={}, gram_audit=[],
    )
    ids = []
    for seed, frozen in zip(SEEDS, stats["seeds"], strict=True):
        data = records(folder, seed, catalog)
        report["sealed_seed_files"] += len(data)
        policies = data["policies.json"]
        assert policies["seed"] == seed == frozen["seed"] and policies["model"] == "Qwen3-0.6B"
        hashes = {}
        indices = {k: draw(seed, k, n, hashes) for k, n in (
            ("hold", 64), ("cal", 32), ("detail_cal", 8), ("detail_hold", 8))}
        assert all(hashes[k] == frozen["index_hashes"][k] for k in hashes)
        samples = defaultdict(list)
        for label, count in SPLITS.items():
            for i in range(count):
                row = data[f"diagnostics/{label}/row_{i:03d}.json"]
                trace = data["diagnostics/traces/" + row["semantic_id"] + ".json"]
                lengths = trace_check(trace, row["binding"], policies, label, i)
                census, shared = prefix_census(trace)
                projection = oracle_projection(row) if i < K else None
                assert (row["raw_gram"] is not None) == (i < K)
                certified = bool(projection and projection["all_c_certificate"])
                sample = dict(
                    id=row["semantic_id"], trace=row["trace_sha256"], census=census,
                    responses=diagnostic(row, trace, lengths, shared), projection=projection,
                    curve=block_curve(row, certified),
                )
                samples[label].append(sample)
                if label != "initial":
                    ids.append(row["semantic_id"])
        samples["matched"] = samples["cal"][:4] + samples["hold"][:4]
        for old, new in zip(samples["initial"], samples["matched"], strict=True):
            assert old["id"] == new["id"] and old["trace"] == new["trace"]
        for label in samples:
            diagnostic_rows[label].extend(samples[label])
        projections_for_seed(frozen, samples, indices, tables, projections, report["gram_audit"])
        tv_summary(samples, indices, tv_tables)
        for label in ("hold", "cal"):
            rows = samples[label]
            curves[label].append(([r["curve"] for r in rows], indices[label]))
            # Retain the same seed weights and the same denominator, including
            # zero groups. The oracle subset is reported separately below.
            curves["detail_" + label].append(([r["curve"] for r in rows[:K]], indices["detail_" + label]))
        for label in LABELS:
            for i in range(32):
                item = data[f"eval/{label}/{i:02d}.json"]
                trace = item["trace"]
                lengths = trace_check(trace, item["binding"], policies, label, i)
                census, _ = prefix_census(trace)
                evaluations[label].append(dict(
                    id=trace["semantic_id"], census=census, lengths=lengths, correct=sum(trace["rewards"]),
                    truncated=sum(out["truncated"] for out in trace["outcomes"]),
                ))
    assert len(set(ids)) == len(ids) == 288
    eval_ids = [row["id"] for row in evaluations["initial"]][:32]
    assert len(set(eval_ids)) == 32 and not set(eval_ids).intersection(ids)
    for label, samples in evaluations.items():
        assert [r["id"] for r in samples] == eval_ids * len(SEEDS)
        lengths = [n for r in samples for n in r["lengths"]]
        correct = sum(r["correct"] for r in samples)
        for key, value in [("pass1", correct / len(lengths)), ("length", np.mean(lengths))]:
            np.testing.assert_allclose(stats["metrics"][f"eval_{label}_{key}"]["value"], value)
        report["self_evaluation"][label] = dict(
            groups=len(samples), distinct_questions=len(eval_ids), responses=len(lengths), correct=correct,
            mixed=sum(0 < r["correct"] < K for r in samples), mean_length=np.mean(lengths),
            truncated=sum(r["truncated"] for r in samples), paired_tv=None,
            census=summarize_census([r["census"] for r in samples]),
        )
    for label, samples in diagnostic_rows.items():
        flat = [v for row in samples for v in row["responses"]]
        summary = summarize_tokens(flat)
        summary["groups"] = len(samples)
        summary["census"] = summarize_census([r["census"] for r in samples], flat)
        reference = stats["metrics"][label + "_tv_qp"]
        np.testing.assert_allclose(summary["tv_by_response"], reference["value"], rtol=1e-11, atol=1e-16)
        if label in tv_tables:
            pooled = pool(tv_tables[label])
            summary["response_bootstrap"] = estimate(pooled["response"])
            compare_estimate(summary["response_bootstrap"], reference)
            summary["token_bootstrap"] = estimate(pooled["token_sum"] / pooled["lengths"])
            bands = [(1, 32), (33, 128), (129, 256), (257, 512), (513, 1023), (1024, 1024)]
            summary["length_bands"] = {f"{a}_{b}": summarize_tokens([r for r in flat if a <= r["length"] <= b])
                                       for a, b in bands}
        report["diagnostic"][label] = summary
    for label in projections:
        report["projection"][label] = projection_report(projections[label], tables[label])
    paired = [pool(tables[label]) for label in ("initial", "matched")]
    report["matched_minus_initial_pinv"] = estimate(
        ratio(paired[1]["pinv"], paired[1]["target"]) - ratio(paired[0]["pinv"], paired[0]["target"])
    )
    for label, cases in curves.items():
        report["block_queries"][label] = curve_report(cases)
    stable = [r["curve"] for r in diagnostic_rows["hold"] if "oracle_any" in r["curve"]]
    total = sum(row["target"] for row in stable)
    report["certified_hold"] = dict(
        groups=len(stable), mixed=sum(int(r["target"] > 0) for r in stable),
        curves={key: (np.sum([r[key] for r in stable], axis=0) / total).tolist()
                for key in ("oracle_any", "oracle_unbiased_lower", "oracle_unbiased_upper", "balanced", "uniform")},
    )
    return report


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Run with Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_folder", nargs="?", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--coupling", action="store_true", help="Emit selected-action coupling witnesses as CSV")
    mode.add_argument("--batch", action="store_true", help="Emit synthetic H5-scale risks and bounds as CSV")
    parser.add_argument("--write", action="store_true", help="Create the companion artifact only if absent")
    args = parser.parse_args()
    if args.coupling:
        output = coupling_summary(args.run_folder)
        destination = HERE / "archive_coupling.csv"
    elif args.batch:
        output = training_scale(args.run_folder)
        destination = HERE / "archive_batch.csv"
    else:
        output = json.dumps(analyze(args.run_folder), allow_nan=False, indent=2) + "\n"
        destination = HERE / "archive_access.json"
    if args.write:
        with destination.open("x", encoding="utf-8", newline="\n") as dest:
            dest.write(output)
    else:
        sys.stdout.write(output)
