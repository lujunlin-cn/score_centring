"""Independent, CPU-only arithmetic audit of EXP-002 v1.1 / RUN-002.

The only inputs for estimates are the frozen design and per-question records.
Run from the checkout with Python 3.11 and NumPy. No production module is imported.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import random
from pathlib import Path

import numpy as np


SEEDS = (2026121401, 2026121402, 2026121403)
REPLICATES = 5000
PRIMARY = {"d": "delta_D", "g": "delta_M", "r": "delta_peer"}
GAINS = ["gain_U", "gain_P", "gain_P_D", "gain_P_half", "gain_T"]
F_GAINS = ["F_" + key.replace("P", "F") for key in GAINS]
RATIOS = {**PRIMARY, **{key: key + "_raw" for key in GAINS + F_GAINS}}
ATOL, RTOL = 1e-9, 1e-10


def read(path):
    return json.loads(path.read_bytes())


def sha(value):
    data = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()


def receipt(path):
    record = read(path)
    assert sha(record["data"]) == record["sha256"], path
    return record["data"]


def stream(seed, purpose, name, offset):
    return int(sha(["v1.0", seed, purpose, name, offset])[:16], 16) % (2**63)


def draw(seed, split, n, hashes):
    key = stream(seed, "bootstrap", split, 0)
    rng = random.Random(key)
    samples = np.array([[rng.randrange(n) for _ in range(n)] for _ in range(REPLICATES)], "<u4")
    hashes[split] = dict(n=n, seed=key, sha256=hashlib.sha256(samples.tobytes()).hexdigest())
    return np.vstack((np.arange(n), samples))


def compare(computed, logged, label):
    actual = np.array(computed, dtype=float)
    target = np.array(logged, dtype=float)
    assert actual.shape == target.shape, label
    assert not np.isinf(actual).any(), label
    np.testing.assert_allclose(actual, target, rtol=RTOL, atol=ATOL, equal_nan=True, err_msg=label)
    diff = np.abs(actual - target) / np.maximum(1., np.abs(target))
    return float(np.max(diff[np.isfinite(diff)], initial=0.))


def checked_matrix(matrix, n):
    h = np.asarray(matrix, float)
    assert h.shape == (n, n) and np.isfinite(h).all()
    assert np.array_equal(h, h.T) and (h.diagonal() >= 0).all()
    assert np.linalg.eigvalsh(h)[0] >= -1e-10 * max(1., h.trace())
    return h


def loo(reward, weight):
    """Compute the peer averages directly from a list of the other responses."""
    assert np.isfinite(weight).all() and np.min(weight) >= 0
    k = len(reward)
    coefs, mass = [], []
    for i in range(k):
        peers = [j for j in range(k) if j != i]
        mass.append(math.fsum(weight[j] for j in peers))
        if mass[-1] > 0:
            base = math.fsum(weight[j] * reward[j] for j in peers) / mass[-1]
        else:
            base = math.fsum(reward[j] for j in peers) / (k - 1)
        coefs.append((reward[i] - base) / k)
    return np.asarray(coefs), np.asarray(mass)


def moments(row, *, halves=False):
    """Recover D and M directly, plus slopes for independent calibration."""
    h = checked_matrix(row["gram"], 8)
    f = h.diagonal()
    reward = np.array(row["rewards"], float)
    assert reward.shape == (8,) and np.isin(reward, [0, 1]).all()
    u = (reward - reward.mean()) / 7
    assert np.allclose(loo(reward, np.ones(8))[0], u, rtol=0., atol=1e-15)
    out = dict(correct=reward.sum(), mean_energy=f.mean(), mean_score_squared=h.mean())
    methods = dict(U=np.ones(8), F=f, T=np.array(row["lengths"]), P=np.array(row["proxy"]))
    if row["local"] is not None:
        methods["L"] = np.array(row["local"])
    for name, w in methods.items():
        c, mass = loo(reward, w)
        assert np.array_equal(c, loo(reward[::-1], w[::-1])[0][::-1])
        assert np.ptp(reward) or np.all(c == 0.)
        for pair in np.arange(8).reshape(4, 2):
            assert np.array_equal(loo(reward[pair], w[pair])[0], (reward[pair] - reward[pair[::-1]]) / 2)
        for mode, gram in [("D", np.diag(f)), ("M", h)]:
            key = f"{mode}_{name}"
            out[key] = c @ gram @ c
            if name not in ("U", "L"):
                out[key + "_slope"] = 2 * u @ gram @ (c - u)
                out[key + "_curvature"] = (c - u) @ gram @ (c - u)
        if name != "U":
            out["fallback_" + name] = np.count_nonzero(mass == 0)
            out["fallback_rate_" + name] = (mass == 0).mean()
            out["denominator_" + name] = mass.mean()
            out["ess_" + name] = w.sum() ** 2 / (w @ w)
    if halves:
        for name in ("U", "F"):
            parts = []
            for three in itertools.combinations(range(1, 8), 3):
                mask = np.zeros(8, bool)
                mask[[0, *three]] = True
                left, right = np.zeros(8), np.zeros(8)
                left[mask] = loo(reward[mask], methods[name][mask])[0]
                right[~mask] = loo(reward[~mask], methods[name][~mask])[0]
                m = (left @ h @ left + right @ h @ right) / 2
                v = (left - right) @ h @ (left - right) / 2
                diag = f @ (left**2 + right**2) / 2
                parts.append((m, v, diag))
            assert len(parts) == 35
            out["M4_" + name], out["V4_" + name] = np.mean(parts, axis=0)[:2]
            out["halves_M_" + name], out["halves_D_" + name] = parts[0][::2]
        for label in ("M4", "V4", "halves_M", "halves_D"):
            out[label + "_gap"] = out[label + "_F"] - out[label + "_U"]
    return out


def columns(rows):
    return {name: np.array([row[name] for row in rows]) for name in rows[0] if all(name in r for r in rows)}


def average(table, indices):
    return {name: values[indices].mean(axis=1) for name, values in table.items()}


def calibrated(cal, hold):
    out = {name: value for name, value in hold.items() if not name.endswith(("_slope", "_curvature"))}
    for name in ("F", "P", "T"):
        out["cal_fallback_rate_" + name] = cal["fallback_rate_" + name]
    for metric in ("M", "D"):
        out["cal_delta_" + metric] = cal[metric + "_F"] - cal[metric + "_U"]
        out["delta_" + metric] = hold[metric + "_F"] - hold[metric + "_U"]
    out["cal_M_U"] = cal["M_U"]
    out["delta_peer"] = out["delta_M"] - out["delta_D"]
    for weight in ("P", "F"):
        fits = {"half": 0.5}
        for mode, metric in [("H", "M"), ("D", "D")]:
            prefix = metric + "_" + weight
            divisor = 2 * cal[prefix + "_curvature"]
            valid = divisor > 0
            with np.errstate(invalid="ignore", divide="ignore"):
                amount = np.clip(-cal[prefix + "_slope"] / divisor, 0, 1)
            fits[mode] = np.where(valid, amount, np.nan)
            suffix = f"_{weight}_{mode}"
            out["lambda" + suffix] = np.where(valid, amount, 0.)
            out["boundary" + suffix] = np.where(valid, (amount == 0) | (amount == 1), np.nan)
            out["degenerate" + suffix] = (~valid).astype(float)
        for name, amount in fits.items():
            for metric in ("M", "D"):
                prefix = metric + "_" + weight
                out[prefix + "_" + name] = (hold[metric + "_U"] + amount * hold[prefix + "_slope"]
                                             + amount**2 * hold[prefix + "_curvature"])
        candidates = ["U", weight, weight + "_D", weight + "_half", "T"]
        for ref, key in zip(candidates, GAINS if weight == "P" else F_GAINS, strict=True):
            gap = out["M_" + ref] - out["M_" + weight + "_H"]
            out[key + "_raw"] = np.where(np.isfinite(fits["H"] + fits["D"]), gap, np.nan)
    return out


def normalize(data):
    assert np.all(data["M_U"] > 0)
    for label, key in RATIOS.items():
        data[label] = data[key] / data["M_U"]
    return data


def pool(records):
    combined = {k: np.mean([r[k] for r in records], axis=0) for k in records[0] if k not in RATIOS}
    return normalize(combined)


def describe_strata(rows, table):
    hits = table["correct"]
    lengths = np.array([max(row["lengths"]) for row in rows])
    masks = {"0": hits == 0, "1": hits == 1, "2-6": (hits >= 2) & (hits <= 6),
             "7": hits == 7, "8": hits == 8, "longest": lengths == max(lengths),
             "truncated": np.array([any(row["truncated"]) for row in rows])}
    result = {}
    for name, mask in masks.items():
        d = np.mean((table["D_F"] - table["D_U"]) * mask)
        g = np.mean((table["M_F"] - table["M_U"]) * mask)
        result[name] = dict(count=int(mask.sum()), delta_D=d, delta_M=g, delta_peer=g-d,
                            share_base=np.mean(table["M_U"] * mask))
    return result



def validate_positions(row, seed, detailed, repeated):
    assert (row["local"] is not None) == detailed
    assert (row["local2"] is not None) == repeated
    trajectory_points = []
    for index, trajectory in enumerate(row["trajectories"]):
        length = row["lengths"][index]
        assert length == len(trajectory["log_ratios"]) and 1 <= length <= 1024
        assert trajectory["proxy"] == row["proxy"][index] and 0 <= trajectory["proxy"] <= 2 * length
        trajectory_points.extend(trajectory["positions"])
        for key, field, name, active in (("ht1", "positions", "local", detailed),
                                          ("ht2", "repeat_positions", "local2", repeated)):
            points = trajectory[field]
            if not active:
                assert not points
                continue
            rng = random.Random(stream(seed, key, row["semantic_id"], index))
            count = min(4, length)
            assert len(points) == count
            for k, point in enumerate(points):
                lo, hi = k * length // count, (k + 1) * length // count
                assert (point["position"], point["ht_weight"]) == (rng.randrange(lo, hi), hi - lo)
                assert 0 <= point["local_energy"] < math.inf
            assert math.fsum(p["ht_weight"] * p["local_energy"] for p in points) == row[name][index]
    assert trajectory_points == row["points"]
    for point in row["points"]:
        assert point["source_sha256"] == point["p0_sha256"]
        assert point["p_sha256"] == point["replay_sha256"]
        assert point["raw_conditional_norm"] == point["decomposition_norm"]


def probabilities(row):
    trajectories = row["trajectories"]
    stats = {key: np.mean([t[key] for t in trajectories])
             for key in ("kl_qp", "kl_p0p", "tv_qp", "max_numerical_error", "policy_change")}
    stats["log_ratio"] = np.mean([np.mean(t["log_ratios"]) for t in trajectories])
    stats["mean_abs_log_ratio"] = np.mean([np.abs(t["log_ratios"]).mean() for t in trajectories])
    return stats


def drift(row):
    result = probabilities(row)
    points = row["points"]
    for key in ("policy_parameter", "policy_logit", "numerical_parameter", "numerical_logit",
                "replay_parameter", "replay_logit", "raw_conditional", "raw_logit",
                "centered_residual", "centered_logit"):
        result[key + "_rms"] = math.fsum(p[key + "_norm"]**2 for p in points)
    result["count"] = len(points)
    for space in ("logit", "parameter"):
        result[space + "_inner"] = math.fsum(p[space + "_inner"] for p in points)
    raw = checked_matrix(row["raw_gram"], 8)
    centered = np.array(row["gram"])
    cross = np.array(row["cross_gram"])
    result["raw_full"] = raw.trace() / 8
    result["score_difference_energy"] = np.maximum(np.diag(raw + centered - 2 * cross), 0.).mean()
    r = np.asarray(row["rewards"])
    shifted = (r - (r.sum() - r)/7 - 1) / 8
    change = shifted - (r - r.mean()) / 7
    assert np.allclose(change, -1 / 8)
    for key, matrix in (("raw", raw), ("sc", centered)):
        result["shift_squared_" + key] = change @ matrix @ change
        result["mean_square_unbiased_" + key] = matrix[~np.eye(8, dtype=bool)].mean()
    return result


def resample_drift(rows, indices, subset=False):
    table = columns([drift(row) for row in rows])
    if subset:
        # The matched initial/A32 study keeps only the first four questions of each stratum.
        mask = (indices % 8) < 4
        matched = (indices // 8) * 4 + indices % 4
        with np.errstate(invalid="ignore"):
            data = {k: np.sum(v[matched] * mask, axis=1) / mask.sum(axis=1) for k, v in table.items()}
    else:
        data = average(table, indices)
    count = data.pop("count")
    for key in data:
        if key.endswith("_rms"):
            data[key] = np.sqrt(data[key] / count)
    for space in ("logit", "parameter"):
        data[space + "_inner"] /= count
        denom = data["policy_" + space + "_rms"] * data["numerical_" + space + "_rms"]
        with np.errstate(invalid="ignore"):
            data[space + "_cosine"] = np.clip(data[space + "_inner"] / denom, -1., 1.)
    if subset:
        with np.errstate(invalid="ignore"):
            paired = columns([moments(row) for row in rows])
            for metric in ("D", "M"):
                gap = paired[metric + "_F"] - paired[metric + "_U"]
                data["delta_" + metric] = np.sum(gap[matched] * mask, axis=1) / mask.sum(axis=1)
    return data


def detailed(rows, initial, cal, hold):
    indices = np.column_stack((cal, hold + 8))
    data = resample_drift(rows, indices)
    for prefix, group in [("initial", initial), ("matched", rows[:4] + rows[8:12])]:
        partial = resample_drift(group, indices, subset=True)
        data.update({prefix + "_" + k: v for k, v in partial.items()})
    table = average(columns([moments(row) for row in rows]), indices)
    for name in ("M_L", "D_L", "ess_L", "fallback_L", "fallback_rate_L", "M_U", "D_U", "M_F", "D_F"):
        data["detail_" + name] = table[name]
    f = np.array([np.diag(r["gram"]) for r in rows])
    local = np.array([r["local"] for r in rows])
    reward = np.array([r["rewards"] for r in rows])
    values = {"F": f, "L": local, "C": f-local, "R": reward, "RC": reward*(f-local),
              "RF": reward*f, "RL": reward*local}
    for name, array in values.items():
        data["detail_" + name] = array[indices].mean(axis=(1, 2))
    data["reward_weighted_cross"] = data["detail_RC"] / data["detail_F"]
    data["cross_control"] = data["detail_C"] / data["detail_F"]
    fit_r, test_r = reward[cal], reward[hold + 8]
    eligible = (np.ptp(fit_r, axis=(1, 2)) > 0) & (np.ptp(test_r, axis=(1, 2)) > 0)
    baselines = dict(mean=fit_r.mean(axis=(1, 2)), zero=np.zeros(len(indices)))
    for label, energy in (("full", f), ("local", local)):
        assert np.all(energy > 0)
        baselines[label] = np.average(fit_r, weights=energy[cal], axis=(1, 2))
    for key, baseline in baselines.items():
        data["b_" + key] = np.where(eligible, baseline, np.nan)
        residual_sq = (test_r - data["b_" + key][:, None, None]) ** 2
        for name, energy in (("F", f), ("L", local)):
            data[f"cost_{name}_{key}"] = (residual_sq * energy[hold + 8]).mean(axis=(1, 2))
    for label in ("F", "L"):
        data[f"cost_{label}_gap"] = data[f"cost_{label}_local"] - data[f"cost_{label}_full"]
    repeat = np.array([np.subtract(row["local2"], row["local"]) for row in rows if row["local2"] is not None])
    assert repeat.shape == (4, 8)
    return data, dict(mean_difference=repeat.mean(), rms_difference=np.sqrt(np.mean(repeat**2)))


def synthetic_updates(batches, fitted, indices):
    """Realize the two basis vectors in the plane, preserving their inner products."""
    uv = []
    for batch in batches:
        h = checked_matrix(batch["gram"], 2)
        values, vectors = np.linalg.eigh(h)
        uv.append(vectors * np.sqrt(np.maximum(values, 0.)))
    u, v = np.array(uv).transpose(1, 0, 2)
    tokens = np.array([b["tokens"] for b in batches])
    data, raw = {}, {}
    methods = {"U": 0., "P": 1., "P_half": .5, "P_H": fitted["lambda_P_H"], "P_D": fitted["lambda_P_D"]}
    for mode, scale in [("token", 14 / tokens), ("raw", 1/8), ("count", 14/64)]:
        scale = np.broadcast_to(scale, (8,))[None, :, None]
        for method, lam in methods.items():
            amount = np.broadcast_to(lam, (len(indices),))[:, None, None]
            x = scale * (u + amount * v)
            norm = np.linalg.norm(x, axis=2)
            clip = np.minimum(1., 1 / (norm + 1e-6))
            update = .01 * x * clip[..., None]
            squared = np.sum(update**2, axis=2)
            if method == "U":
                ref_x, ref_norm, ref_update, ref_squared = x, norm, update, squared
            with np.errstate(invalid="ignore"):
                cosine = np.sum(x*ref_x, axis=2) / (norm * ref_norm)
            results = dict(norm=norm, clipped_norm=norm*clip, clipped=(clip < 1).astype(float),
                           step=np.sqrt(squared), delta_step=np.linalg.norm(update - ref_update, axis=2),
                           delta_step_squared=squared - ref_squared, cosine=np.clip(cosine, -1., 1.))
            for key, matrix in results.items():
                label = f"batch_{mode}_{method}_{key}"
                sampled = np.take_along_axis(matrix, indices, axis=1)
                with np.errstate(invalid="ignore"):
                    data[label] = np.nansum(sampled, axis=1) / np.isfinite(sampled).sum(axis=1)
                raw[label] = matrix[0]
    return data, raw


def evaluate(folder, shared, ids, policies):
    groups, rows = {}, []
    for label in ("initial", "A32", "B32"):
        answers = []
        for i, sid in enumerate(ids):
            record = receipt(folder / "eval" / label / f"{i:02d}.json")
            assert record["binding"]["policy_sha256"] == policies[label]
            trace = record["trace"]
            assert trace["semantic_id"] == sid
            outcomes = trace["outcomes"]
            assert len(outcomes) == 8
            assert [o["reward"] for o in outcomes] == trace["rewards"]
            reasons = [o["reason"] for o in outcomes]
            values = {key: reasons.count(key)/8 for key in ("correct", "format", "expression", "numbers", "math")}
            assert sum(values.values()) == 1 and values["correct"] == sum(trace["rewards"]) / 8
            values.update(pass1=values["correct"], any_correct=int(any(trace["rewards"])),
                          valid=values["correct"] + values["math"],
                          truncated=sum(o["truncated"] for o in outcomes)/8,
                          length=sum(len(o["tokens"]) for o in outcomes)/8,
                          collapse=int(len({tuple(o["tokens"]) for o in outcomes}) == 1))
            answers.append(values)
            rows.append(dict(seed=int(folder.name), point=label, semantic_id=sid, **values))
        groups[label] = average(columns(answers), shared)
    for later, earlier in (("A32", "initial"), ("B32", "initial"), ("B32", "A32")):
        groups[later + "_minus_" + earlier] = {key: value - groups[earlier][key]
                                              for key, value in groups[later].items()}
    return {f"eval_{label}_{k}": v for label, score in groups.items() for k, v in score.items()}, rows



def seed_audit(run, seed, shared):
    folder = run / "seeds" / str(seed)
    ids = receipt(folder / "selection.json")
    policies = receipt(folder / "policies.json")
    stage = read(folder / "checkpoints" / "step_32.json")
    for arm in ("A", "B"):
        assert policies[arm + "32"] == stage["arms"][arm]["state"]["bf16_sha256"]
    diagnostic = folder / "diagnostics"
    data = {}
    for split, n in (("cal", 32), ("hold", 64), ("initial", 8)):
        group = [receipt(path) for path in sorted((diagnostic / split).glob("row_*.json"))]
        assert len(group) == n
        expected_ids = ids[split] if split != "initial" else ids["cal"][:4] + ids["hold"][:4]
        assert [r["semantic_id"] for r in group] == expected_ids
        for i, row in enumerate(group):
            binding = row["binding"]
            assert (binding["seed"], binding["label"], binding["index"]) == (seed, split, i)
            assert binding["policies_sha256"] == sha(policies)
            assert binding["policy_sha256"] == policies["initial" if split == "initial" else "A32"]
            trace = receipt(diagnostic / "traces" / (row["semantic_id"] + ".json"))
            assert sha(trace) == row["trace_sha256"]
            assert row["rewards"] == trace["rewards"]
            assert row["lengths"] == [len(o["tokens"]) for o in trace["outcomes"]]
            assert row["truncated"] == [o["truncated"] for o in trace["outcomes"]]
            validate_positions(row, seed, i < 8, i < 2 and split != "initial")
        data[split] = group
    cal, hold, initial = data["cal"], data["hold"], data["initial"]
    for original, now in zip(initial, cal[:4] + hold[:4], strict=True):
        assert original["trace_sha256"] == now["trace_sha256"]
        for a, b in zip(original["points"], now["points"], strict=True):
            assert all(a[key] == b[key] for key in ("position", "q_sha256", "p0_sha256", "source_sha256"))
            assert a["p_sha256"] == a["p0_sha256"]
    calibration = receipt(folder / "calibration.json")
    evidence = [{k: r[k] for k in ("semantic_id", "gram", "lengths", "proxy", "rewards")} for r in cal]
    assert calibration["evidence_sha256"] == sha(evidence) and calibration["ids_sha256"] == sha(ids["cal"])
    for phase, value in (("calibration", calibration), ("hold", hold), ("initial", initial)):
        assert receipt(run / "barriers" / phase / f"{seed}.json")["sha256"] == sha(value)
    hashes = {}
    indices = {k: draw(seed, k, n, hashes) for k, n in
               [("cal", 32), ("hold", 64), ("detail_cal", 8), ("detail_hold", 8), ("batch", 8)]}
    base = columns([moments(r) for r in cal])
    test = columns([moments(r, halves=True) for r in hold])
    fitted = average(base, indices["cal"])
    stats = normalize(calibrated(fitted, average(test, indices["hold"])))
    for label, value in calibration["coefficients"].items():
        term = label[:-3] + ("_slope" if label.endswith("_uv") else "_curvature")
        compare(fitted[term][0] / (2 if label.endswith("_uv") else 1), value, label)
    for key, value in calibration["lambdas"].items():
        compare(stats["lambda_" + key][0], value, key)
    assert not calibration["degenerate"]
    detail, repeat = detailed(cal[:8] + hold[:8], initial, indices["detail_cal"], indices["detail_hold"])
    stats.update(detail)
    for split in ("cal", "hold"):
        scores = average(columns([probabilities(r) for r in data[split]]), indices[split])
        stats.update({split + "_" + k: v for k, v in scores.items()})
    batches = []
    for index in range(8):
        group = hold[8*index:8*index + 8]
        record = receipt(diagnostic / "hold" / f"batch_{index:02d}.json")
        assert record["rows_sha256"] == [sha(r) for r in group]
        assert record["basis"]["tokens"] == sum(sum(r["lengths"]) for r in group)
        batches.append(record["basis"])
    updates, batch_values = synthetic_updates(batches, stats, indices["batch"])
    stats.update(updates)
    evaluation, scores = evaluate(folder, shared, ids["eval"], policies)
    stats.update(evaluation)
    mixed = {s: sum(len(set(r["rewards"])) == 2 for r in data[s]) for s in ("cal", "hold")}
    assert mixed["cal"] == calibration["mixed"]
    info = dict(index_hashes=hashes, ht_repeat=repeat, batch=batch_values, mixed_cal=mixed["cal"],
                mixed_hold=mixed["hold"], strata=describe_strata(hold, test), self_eval=scores)
    return stats, info, (base, test, ids)


def influence(all_tables, logged):
    observed = {}
    original = []
    for base, test, _ in all_tables:
        original.append(calibrated({k: v.mean() for k, v in base.items()}, {k: v.mean() for k, v in test.items()}))
    for pos, (seed, (base, test, ids)) in enumerate(zip(SEEDS, all_tables, strict=True)):
        observed[("seed", seed, None, None)] = pool(original[:pos] + original[pos+1:])
        for split in ("cal", "hold"):
            for i, sid in enumerate(ids[split]):
                cal = {k: np.delete(v, i).mean() if split == "cal" else v.mean() for k, v in base.items()}
                hold = {k: np.delete(v, i).mean() if split == "hold" else v.mean() for k, v in test.items()}
                updated = original.copy()
                updated[pos] = calibrated(cal, hold)
                observed[(split, seed, i, sid)] = pool(updated)
    assert len(logged) == len(observed) == 291
    fields = ["d", "g", "r", *GAINS]
    for record in logged:
        key = tuple(record.get(k) for k in ("split", "seed", "index", "semantic_id"))
        compare([observed[key][k] for k in fields], [record[k] for k in fields], str(key))
    assert len({(r["split"], r["seed"], r.get("index")) for r in logged}) == 291
    ranges = {}
    for split in ("seed", "cal", "hold"):
        group = [v for k, v in observed.items() if k[0] == split]
        ranges[split] = {name: [min(v[name] for v in group), max(v[name] for v in group)] for name in fields}
    return ranges


def percentile(sorted_values, p):
    pos = (len(sorted_values) - 1) * p
    left, right = math.floor(pos), math.ceil(pos)
    return sorted_values[left] + (pos - left) * (sorted_values[right] - sorted_values[left])


def summarize(series, primary):
    samples = np.sort(series[1:][np.isfinite(series[1:])])
    valid = len(samples)
    row = dict(value=series[0] if np.isfinite(series[0]) else None, valid=valid, bootstrap_sd=None, ci95=None)
    if valid and row["value"] is not None:
        row["bootstrap_sd"] = np.std(samples, ddof=1)
        row["ci95"] = [percentile(samples, p) for p in (.025, .975)]
        if primary:
            row["ci975"] = [percentile(samples, p) for p in (.0125, .9875)]
    return row


def compare_draws(run, observed, shared, stats):
    archive = read(run / "logs" / "bootstrap.json")
    assert archive["draws"] == REPLICATES and shared == archive["shared"]
    with (run / "metrics.csv").open(encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src))
        metrics = {(r["metric"], r["group"]): r for r in rows}
    assert len(metrics) == len(rows) == 4 * len(observed["pooled"])
    max_error, primary_error, draws, missing = 0., 0., 0, 0
    summaries = {}
    for group, values in observed.items():
        logged = archive["pooled"] if group == "pooled" else archive["seeds"][group]
        assert logged.keys() == values.keys() == stats["metrics"].keys(), set(logged) ^ set(values)
        summaries[group] = {}
        for name, vector in values.items():
            label = group + " " + name
            error = compare(vector[1:], logged[name], label)
            max_error = max(max_error, error)
            if name in ("d", "g", "r", *GAINS):
                primary_error = max(error, primary_error)
            draws += len(vector[1:])
            missing += int(np.isnan(vector[1:]).sum())
            row = summarize(vector, name in ("d", "g"))
            ref = stats["metrics"][name]
            if group == "pooled":
                seed_values = np.array([observed[str(s)][name][0] for s in SEEDS])
                row["seed_mean"] = np.mean(seed_values)
                row["seed_sd"] = np.std(seed_values, ddof=1)
            else:
                ref = ref["seeds"][group]
            for key, value in row.items():
                compare(value, ref[key], label + " " + key)
            csv_row = metrics[name, group]
            for key, number in csv_row.items():
                if key in ("metric", "group"):
                    continue
                if key.startswith("ci"):
                    column, end = key.split("_")
                    limits = row.get(column)
                    expected = limits[end == "high"] if limits else None
                else:
                    expected = row.get("value" if key == "estimate" else key)
                compare(expected, float(number) if number else None, label + " CSV " + key)
            summaries[group][name] = row
    counters = dict(metrics=len(observed["pooled"]), csv_rows=len(rows), bootstrap_cells=draws,
                    undefined_cells=missing, max_scaled_error=max_error, max_scaled_error_h3_h4=primary_error)
    return summaries, counters



def check_engineering(run, freeze):
    base = run.parent / "qualification-six-001"
    qualification = read(base / "qualification.json")
    assert sha(qualification) == freeze["qualification_sha256"]
    assert qualification["error_bounds"] == freeze["error_bounds"]
    stages = {name: base / "attempts" / entry["work"].split("/attempts/")[1]
              for name, entry in qualification["stages"].items()}
    parity = read(stages["compare"] / "parity.json")
    assert parity["exact"] and len(parity["seeds"]) == 3
    for item in parity["seeds"]:
        assert not (item["differences"] or item["errors"] or item["unavailable"])
    receipt_id = read(base / "completed/numerical.json")
    assert sha(receipt_id) == read(base / "numerical.json")["receipt"]
    numerical = base / "attempts/numerical" / receipt_id["attempt"] / "work"
    for name, digest in receipt_id["files"].items():
        assert hashlib.sha256((numerical / name).read_bytes()).hexdigest() == digest
    gates = [read(numerical / f"gate_{i}.json") for i in range(3)]
    objective = max(g["objective"] for g in gates)
    assert objective <= 1e-12
    peak = 0.
    for width in (1, 2, 4, 8):
        summary = read(numerical / f"parity_{width}.json")
        values = np.array(summary["metrics"])
        assert values.shape == (1024, width, 5)
        for length in (32, 128, 512, 1024):
            maximum = values[:length].max(axis=(0, 1))
            compare(maximum, summary["maxima"][str(length)], "engineering parity")
            peak = max(peak, max(maximum))
    assert peak <= 2e-6
    short_error = 0.
    for size in ("3", "8", "1024"):
        for arm in ("A", "B"):
            gradient = gates[1]["gradients"][size][arm]
            assert gradient["elements"] == 596049920 and gradient["tensors"] == 310
            assert 0 < gradient["norm"] < math.inf and not gradient["zero_gradients"]
            if size != "1024":
                short_error = max(short_error, gradient["prefix"], gradient.get("rel_l2", 0.))
    assert short_error <= .015625
    errors, batch_errors, scaling = [], [], []
    for seed in SEEDS:
        folder = stages["gram"] / str(seed)
        for label, count in [("gram", 8), ("initial", 2)]:
            for i in range(count):
                row = read(folder / f"{label}_{i}.json")
                gate = row["verification"]
                terms = moments(row)
                quadratic = np.array([[terms[f"{k}_{w}"] for k in ("D", "M")] for w in ("U", "F")])
                compare(quadratic, gate["quadratic"], "engineering quadratic")
                assert gate["zero_control"]
                direct = np.array(gate["direct"])
                numerator = np.abs(np.diff(gate["quadratic"], axis=0) - np.diff(direct, axis=0))[0]
                if np.ptp(row["rewards"]):
                    assert direct[0, 1] > 0
                    errors.append(numerator / direct[0, 1])
                else:
                    assert np.all(direct == 0.) and np.all(quadratic == 0.)
        batch = read(folder / "batch.json")
        check = batch["verification"]
        transform = np.array([[1, 0], [1, 1]])
        reconstructed = transform @ np.array(batch["gram"]) @ transform.T
        direct = np.array(check["direct_UP"])
        batch_errors.append(np.max(np.abs(reconstructed - direct)) / np.max(np.abs(direct)))
        for entry in check["scaling"]:
            lam = entry["coefficient"]
            mix = np.array([1 - lam, lam])
            scale = {"token": 14 / batch["tokens"], "raw": 1/8, "count": 14/64}[entry["mode"]]
            size = scale * math.sqrt(mix @ direct @ mix)
            compare(size, entry["direct_norm"], "synthetic scaling")
            scaling.append(abs(size / max(1., size + 1e-6) - entry["clipped"]))
    maximum = np.max(errors, axis=0)
    assert np.max(maximum) <= .005 and max(batch_errors) <= 1e-6
    assert len(scaling) == 36 and max(scaling) <= 1e-6
    assert np.array_equal(maximum, [freeze["error_bounds"][k] for k in ("d", "g")])
    return dict(shape_peak=peak, objective=objective, short_gradient_max=short_error,
                positive_reference_groups=len(errors), zero_reference_groups=30-len(errors),
                direct_quadratic_relative_D_M=maximum.tolist(), relative_batch_max=max(batch_errors),
                clipping_max=max(scaling), restart_exact=parity["exact"])


def training(run):
    with (run / "logs/updates.csv").open(encoding="utf-8", newline="") as src:
        csv_rows = list(csv.DictReader(src))
    assert len(csv_rows) == 192
    logs = {(int(r["seed"]), int(r["step"]), r["arm"]): r for r in csv_rows}
    checked = {}
    for seed in SEEDS:
        folder = run / "seeds" / str(seed)
        updates = receipt(folder / "updates.json")
        assert len(updates) == 32
        per_seed = {"mixed": sum(row["mixed_groups"] for row in updates)}
        for arm in ("A", "B"):
            delta, clipped = [], 0
            for step, update in enumerate(updates, start=1):
                raw = read(folder / "checkpoints" / f"step_{step:02d}.json")["update"]
                row = logs[seed, step, arm]
                assert raw["arms"] == update["arms"]
                record = raw["arms"][arm]
                assert int(row["valid_tokens"]) == raw["valid_tokens"] == record["valid_tokens"]
                norm = record["norm"]
                scale = min(1., 1 / (norm + 1e-6))
                compare(norm * scale, record["post_clip_norm"], "clip receipt")
                assert str(scale < 1.) == row["clipped"]
                assert 0 <= record["delta_l2"] < math.inf and norm >= 0
                assert bool(raw["mixed_groups"]) == (record["delta_l2"] > 0)
                for key in ("norm", "post_clip_norm", "delta_l2", "bf16_changes"):
                    assert float(row[key]) == record[key]
                clipped += int(scale < 1.)
                delta.append(record["delta_l2"])
            per_seed[arm] = dict(nonzero=int(np.count_nonzero(delta)), clipped=clipped, mean_delta=np.mean(delta))
        checked[str(seed)] = per_seed
    return checked


def verify_details(run, details, stats):
    with (run / "logs/self_eval.csv").open(encoding="utf-8", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    scores = {(int(r["seed"]), r["point"], r["semantic_id"]): r for r in csv_rows}
    assert len(scores) == len(csv_rows) == 288
    for seed, item, ref in zip(SEEDS, details, stats["seeds"], strict=True):
        assert seed == ref["seed"] and item["index_hashes"] == ref["index_hashes"]
        for name in ("mixed_cal", "mixed_hold"):
            assert item[name] == ref[name]
        for name in ("batch", "ht_repeat"):
            for key, value in item[name].items():
                compare(value, ref[name][key], key)
        for name, row in item["strata"].items():
            for key, value in row.items():
                compare(value, ref["strata"][name][key], key)
        for row, logged in zip(item["self_eval"], ref["self_eval"], strict=True):
            csv_row = scores[seed, row["point"], row["semantic_id"]]
            assert row == dict(seed=seed, **logged)
            for key in row.keys() - {"seed", "point", "semantic_id"}:
                assert row[key] == float(csv_row[key])


def decisions(summaries, info, influence_ranges, training_stats):
    joint = summaries["pooled"]
    per_seed = [summaries[str(seed)] for seed in SEEDS]
    valid = all(item["mixed_hold"] >= 8 for item in info)
    valid &= all(r["M_U"]["value"] > 0 for r in per_seed)
    valid &= all(arms[arm]["nonzero"] > 0 for arms in training_stats.values() for arm in ("A", "B"))
    h3 = valid and min(joint[k]["valid"] for k in ("d", "g")) >= 4750
    h4 = valid and all(item["mixed_cal"] >= 4 for item in info)
    h4 &= min(joint[k]["valid"] for k in GAINS) >= 4750
    h4 &= all(r["degenerate_" + key]["value"] == 0 for r in per_seed for key in ("P_H", "P_D"))
    h1 = sum(all(r[f"policy_{space}_rms"]["value"] > max(r[f"{x}_{space}_rms"]["value"]
                 for x in ("numerical", "replay")) for space in ("logit", "parameter")) for r in per_seed)
    reverse = sum(r["d"]["value"] < 0 < r["g"]["value"] for r in per_seed)
    improved = sum(r["gain_U"]["value"] > 0 for r in per_seed)
    stable3 = all(v["d"][1] < 0 < v["g"][0] for v in influence_ranges.values())
    stable4 = all(v[k][0] > 0 for v in influence_ranges.values() for k in GAINS)
    method = (h4 and joint["gain_U"]["value"] >= .05 and improved >= 2 and stable4
              and all(joint[k]["value"] > 0 for k in GAINS[1:]))
    primary = h3 and reverse >= 2 and joint["d"]["value"] < 0 and joint["g"]["value"] >= .05 and stable3
    small = h3 and h4 and joint["g"]["ci975"][1] < .05 and joint["gain_U"]["ci95"][1] < .05
    return dict(H1_votes=int(h1), H3_pass=bool(primary), H4_pass=bool(method),
                h3_interval_eligible=bool(h3), h4_interval_eligible=bool(h4),
                reversal_seeds=int(reverse), improved_seeds=int(improved), stable_h3_direction=stable3,
                stable_h4_direction=stable4, both_upper_bounds_below_threshold=bool(small))



def main(run):
    manifest = read(run / "run_manifest.json")
    freeze = read(run / "execution_freeze.json")
    assert manifest["execution"] == freeze and manifest["status"] == "COMPLETE"
    assert tuple(freeze["seeds"]) == SEEDS and freeze["tier"] == "large"
    assert manifest["finished"] < freeze["end"]
    for name, digest in manifest["files"].items():
        assert hashlib.sha256((run / name).read_bytes()).hexdigest() == digest, name
    engineering = check_engineering(run, freeze)
    training_stats = training(run)
    shared = {}
    eval_draws = draw(SEEDS[0], "eval_shared", 32, shared)
    records, info, tables = zip(*(seed_audit(run, seed, eval_draws) for seed in SEEDS))
    estimates = {str(seed): item for seed, item in zip(SEEDS, records, strict=True)}
    estimates["pooled"] = pool(records)
    archived = read(run / "logs/statistics.json")
    verify_details(run, info, archived)
    assert archived["deleted"] == read(run / "logs/influence.json")
    influence_ranges = influence(tables, archived["deleted"])
    summaries, counts = compare_draws(run, estimates, shared, archived)
    # This diagnostic describes only Monte Carlo noise in the fixed bootstrap.
    d_draws = estimates["pooled"]["d"][1:]
    nonpositive = int(np.count_nonzero(d_draws <= 0))
    fraction = nonpositive / REPLICATES
    tail = dict(nonpositive=nonpositive, fraction=fraction,
                mcse=math.sqrt(fraction * (1 - fraction) / REPLICATES))
    missing = {}
    for name in summaries["pooled"]:
        valid = [summaries[group][name]["valid"] for group in ("pooled", *map(str, SEEDS))]
        if min(valid) < REPLICATES:
            pattern = ",".join(map(str, valid))
            missing[pattern] = missing.get(pattern, 0) + 1
    screening = decisions(summaries, info, influence_ranges, training_stats)
    assert manifest["verdict"] == archived["verdict"]
    for key, value in screening.items():
        if key in manifest["verdict"]:
            assert value == manifest["verdict"][key]
    assert (screening["H1_votes"] >= 2) == (manifest["verdict"]["H1"] == "distinguishable")
    for phase in ("H3", "H4"):
        assert screening[phase + "_pass"] == (manifest["verdict"][phase] == "screened")
    base = summaries["pooled"]["M_U"]["value"]
    strata = {}
    for name in info[0]["strata"]:
        aggregate = [item["strata"][name] for item in info]
        strata[name] = dict(count=sum(group["count"] for group in aggregate))
        for field in ("delta_D", "delta_M", "delta_peer", "share_base"):
            strata[name][field + "_over_B"] = np.mean([group[field] for group in aggregate]) / base
    keys = ["d", "g", "r", "D_F", "D_U", "M_F", "M_U", "M4_gap", "V4_gap", *GAINS,
            "policy_logit_rms", "policy_parameter_rms", "centered_residual_rms", "reward_weighted_cross",
            "cross_control", "cost_F_gap", "cost_L_gap", "batch_token_U_clipped", "batch_token_P_cosine",
            "batch_token_P_delta_step", "batch_token_P_H_delta_step", "eval_initial_pass1", "eval_A32_pass1",
            "eval_B32_pass1", "eval_B32_minus_A32_pass1", "lambda_P_H", "lambda_P_D", "lambda_F_H", "lambda_F_D"]
    evidence = dict(status="PASS", commit=freeze["commit"], execution_digest=sha(freeze),
                    bootstrap_sha256=manifest["files"]["logs/bootstrap.json"],
                    rtol=RTOL, atol=ATOL, counts=counts, valid_patterns_pooled_and_seeds=missing,
                    d_tail=tail, engineering=engineering, training=training_stats,
                    decisions=screening, normalized_strata=strata, deletion_ranges=influence_ranges)
    evidence["seeds"] = {str(seed): dict(mixed_cal=item["mixed_cal"], mixed_hold=item["mixed_hold"],
                                         ht_repeat=item["ht_repeat"], values={k: record[k][0] for k in keys})
                         for seed, record, item in zip(SEEDS, records, info, strict=True)}
    evidence["pooled"] = {k: summaries["pooled"][k] for k in keys}
    print(json.dumps(evidence, indent=2, allow_nan=False, default=lambda value: value.item()))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Local RUN-002 with qualification-six-001 as sibling")
    main(parser.parse_args().run)
