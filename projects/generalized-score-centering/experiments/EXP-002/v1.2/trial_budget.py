"""Exact arithmetic checks and timing inventory for the proposed access experiment.

Only reads archived observations. This script contains no model or training entry point.
Python 3.11, standard library. Run without flags to print the reproducible JSON.
"""
import hashlib
import json
import statistics
import tarfile
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "v1.1/runs/RUN-002/verification/archive"
ENGINEERING = HERE.parents[1] / "EXP-003/engineering"
SEEDS = (2026121401, 2026121402, 2026121403)
ZERO = F(0)
ONE = F(1)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def dot(x, y):
    return sum((a * b for a, b in zip(x, y, strict=True)), ZERO)


def compositions(total, k):
    for cuts in combinations(range(1, total), k - 1):
        bounds = [0, *cuts, total]
        yield tuple(F(bounds[j + 1] - bounds[j], total) for j in range(k))


def race(q, p):
    """Apply the sorted probability-ratio representation. Both rows are positive."""
    ratios = [y / x for x, y in zip(q, p, strict=True)]
    check(sorted(ratios) == ratios, "The test rows must be sorted")
    prefix, tail = ZERO, ONE
    heights, integral = [], [ZERO]
    for i, ratio in enumerate(ratios):
        prefix += q[i]
        tail -= p[i]
        heights.append(ratio * prefix + tail)
        if i:
            width = ratio - ratios[i - 1]
            integral.append(integral[-1] + width / (heights[i] * heights[i - 1]))
    return ratios, heights, integral


def dense_kernel(q, p, ratios, heights, integral):
    size = len(q)
    kernel = [[ZERO for _ in q] for _ in q]
    for i in range(size):
        kernel[i][i] = p[i] / heights[i]
        for j in range(i + 1, size):
            kernel[i][j] = q[i] * p[j] * (integral[j] - integral[i])
    check([sum(row) for row in kernel] == list(q), "X marginal mismatch")
    check([sum(col) for col in zip(*kernel)] == list(p), "Y marginal mismatch")
    for i, row in enumerate(kernel):
        direct = ONE / sum(max(x / q[i], y / p[i]) for x, y in zip(q, p))
        check(row[i] == direct, "Joint win probability mismatch")
        check(all(z >= ZERO for z in row), "Negative joint mass")
        for j in range(size):
            if i != j and ratios[i] >= ratios[j]:
                check(row[j] == 0, "Impossible winner pair")
    return kernel


def risk_bound(q, p, ratios, heights, integral, kernel):
    edges = []
    for i, x in enumerate(ratios):
        row = []
        for j, y in enumerate(ratios):
            weight = max(x, y) * abs(integral[i] - integral[j]) + (x - 1) * (y - 1)
            check(weight >= ZERO, "Negative distance coefficient")
            if i != j:
                pair = kernel[i][j] + kernel[j][i] + (q[i] - p[i]) * (q[j] - p[j])
                check(pair == weight * q[i] * q[j], "Pair expansion mismatch")
            row.append(weight)
        check(dot(q, row) == 1 + x - 2 * x / heights[i], "Row identity mismatch")
        edges.append(row)
    envelope = [max(x, y) for x, y in zip(edges[0], edges[-1])]
    for row in edges:
        check(all(x <= m for x, m in zip(row, envelope)), "Endpoint envelope violated")
    bound = dot(q, envelope)
    check(bound <= ratios[-1] - ratios[0], "Oscillation bound violated")
    return bound


def dense_pd(matrix):
    """Independent dense Schur complement for strictly positive definiteness."""
    while matrix:
        lead = matrix[0][0]
        if lead <= ZERO:
            return False
        block = []
        for row in matrix[1:]:
            block.append([x - row[0] * y / lead for x, y in zip(row[1:], matrix[0][1:])])
        matrix = block
    return True


def dense_check(q, p, kernel, beta, target):
    # Assemble the bilinear form by summing products over all possible winner pairs.
    size = len(q)
    matrix = [[ZERO for _ in q] for _ in q]
    for i, row in enumerate(kernel):
        for j, prob in enumerate(row):
            if not prob:
                continue
            x = [int(t == i) - q[t] for t in range(size)]
            y = [int(t == j) - p[t] for t in range(size)]
            errors = [xx - beta * yy for xx, yy in zip(x, y)]
            for a, z in enumerate(errors):
                for b, w in enumerate(errors):
                    matrix[a][b] += prob * (target * x[a] * x[b] - z * w + p[a] * p[b])
    return dense_pd(matrix)


def structured_check(q, p, heights, integral, beta, target):
    # Schur complement state has constant size, independent of the vocabulary.
    state = [[ZERO] * 3 for _ in range(3)]
    for x, y, height, area in zip(q, p, heights, integral, strict=True):
        u = (x, x * area, y)
        v = ((1 - target) * x + beta * y * (area - 1), -beta * y, (1 + beta**2) * y - beta * x)
        diagonal = ((target - 1) * x * (1 - x) + 2 * beta * (y / height - x * y)
                    - beta**2 * y * (1 - y) + y**2)
        projection = [dot(row, v) for row in state]
        pivot = diagonal - dot(v, projection)
        if pivot <= ZERO:
            return False
        residual = [a - b for a, b in zip(u, projection)]
        for i in range(3):
            for j in range(3):
                state[i][j] += residual[i] * residual[j] / pivot
    return True


def counterexample(q, p, kernel, order):
    records = []
    check(sum(kernel[i][i] for i in range(6)) == F(13, 24), "Joint match mismatch")
    check(sum(abs(x - y) for x, y in zip(q, p)) == F(2, 3), "TV mismatch")
    cases = [([1, -1, 1, -1, 0, 0], F(128, 107)), ([0, 0, 0, 0, 1, -1], F(68, 107))]
    for signs, expected in cases:
        scores = [(signs[i] + int(i < 2) - F(1, 12)) / 2 for i in order]
        mean_q, mean_p = dot(q, scores), dot(p, scores)
        x = [z - mean_q for z in scores]
        y = [z - mean_p for z in scores]
        var_q, var_p = dot(q, [t*t for t in x]), dot(p, [t*t for t in y])
        cross = sum(xx * dot(row, y) for xx, row in zip(x, kernel))
        loss = sum(prob * (xx - yy)**2 for xx, row in zip(x, kernel) for prob, yy in zip(row, y))
        check((mean_q, mean_p, var_q, var_p) == (F(1, 6), ZERO, F(107, 576), F(83, 576)),
              "Six-action moments mismatch")
        check(loss == var_q + var_p - 2 * cross and loss / var_q == expected, "Risk reversal mismatch")
        records.append(dict(signs=signs, mean_q=mean_q, mean_p=mean_p, variance_q=var_q,
                            variance_p=var_p, covariance=cross, relative_mse=loss/var_q,
                            optimal_beta=cross/var_p))
    return records


def small_tv_examples():
    records = []
    for delta in [F(1, 4), F(1, 8), F(1, 16), F(1, 1000)]:
        y = delta**3
        x = delta + y
        q, p = [x, 1 - x - y, y], [y, 1 - x - y, x]
        ratios, heights, integral = race(q, p)
        kernel = dense_kernel(q, p, ratios, heights, integral)
        signed = kernel[0][0] + kernel[2][2] - kernel[0][2] - kernel[2][0] + delta**2
        check(signed == delta**2 * (3 * delta - 1) / (1 + delta) < 0, "Negative covariance")
        indicator = kernel[1][1] - q[1] * p[1]
        check(indicator > 0, "Positive covariance")
        records.append(dict(tv=delta, signed_covariance=signed, indicator_covariance=indicator))
    return records


def exact_checks():
    witness_q = tuple(F(t, 24) for t in (5, 5, 1, 1, 6, 6))
    witness_p = tuple(F(t, 24) for t in (1, 1, 5, 5, 6, 6))
    cases = [(q, p) for size in (2, 3, 4)
             for q in compositions(6, size) for p in compositions(6, size)]
    cases.append((witness_q, witness_p))
    passes = fails = 0
    for row_q, row_p in cases:
        order = sorted(range(len(row_q)), key=lambda i: row_p[i]/row_q[i])
        q, p = [row_q[i] for i in order], [row_p[i] for i in order]
        ratios, heights, integral = race(q, p)
        kernel = dense_kernel(q, p, ratios, heights, integral)
        bound = risk_bound(q, p, ratios, heights, integral, kernel)
        for beta in (-ONE, ZERO, F(1, 2), ONE):
            for target in (F(1, 2), ONE, F(3, 2), bound, bound + F(1, 1000)):
                dense = dense_check(q, p, kernel, beta, target)
                fast = structured_check(q, p, heights, integral, beta, target)
                check(dense == fast, "Structured and dense checks disagree")
                if beta == ONE and target > bound:
                    check(fast, "Verified bound fails spectral check")
                passes += int(fast)
                fails += int(not fast)
        if row_q == witness_q:
            examples = counterexample(q, p, kernel, order)
    return dict(distribution_pairs=len(cases), strict_certificates=passes,
                strict_condition_false=fails, dense_structured_agreement=passes+fails,
                counterexamples=examples, small_tv_examples=small_tv_examples())


def load_seed(seed, manifest):
    wanted = {"updates.json", "policies.json", "checkpoints/step_32.json"}
    wanted.update(f"diagnostics/hold/row_{i:03d}.json" for i in range(64))
    prefix = f"RUN-002/seeds/{seed}/"
    inputs = {}
    with tarfile.open(ARCHIVE / f"evidence_{seed}.tar.gz", mode="r|gz") as stream:
        for member in stream:
            if not member.name.startswith(prefix):
                continue
            name = member.name[len(prefix):]
            if name not in wanted:
                continue
            check(name not in inputs and member.isfile(), "Duplicate or non-file receipt")
            raw = stream.extractfile(member).read()
            check(hashlib.sha256(raw).hexdigest() == manifest[member.name]["sha256"], member.name)
            entry = json.loads(raw)
            inputs[name] = entry.get("data", entry)
    check(set(inputs) == wanted, "Missing seed receipt")
    hold = [inputs[f"diagnostics/hold/row_{i:03d}.json"] for i in range(64)]
    info = inputs["checkpoints/step_32.json"]
    weights = {}
    for key, arm in info["arms"].items():
        path = prefix + "checkpoints/" + info["directory"] + "/" + key + ".pt"
        check(manifest[path]["sha256"] == arm["sha256"] and manifest[path]["size"] == arm["bytes"],
              "Stored checkpoint reference mismatch")
        check(arm["state"]["bf16_sha256"] == inputs["policies.json"][key + "32"], "Model mismatch")
        weights[key] = dict(path=path, bytes=arm["bytes"], sha256=arm["sha256"])
    updates = inputs["updates.json"]
    check(len(updates) == 32 and all(x["seed"] == seed for x in updates), "Unexpected training series")
    checks = [s["backward_s"]["B"] for u in updates for s in u["timings"] if s["backward_s"]]
    check(len(checks) == sum(u["mixed_groups"] for u in updates), "Unexpected training group count")
    ordinary = [r for r in hold if r["raw_gram"] is None]
    check(len(ordinary) == 56, "Unexpected diagnostic mix")
    check(all(r["binding"]["seed"] == seed and r["binding"]["label"] == "hold" for r in hold),
          "Unexpected test receipt ID")
    return weights, hold, ordinary, checks


def summary(values):
    return dict(count=len(values), mean_s=round(statistics.mean(values), 3),
                median_s=round(statistics.median(values), 3),
                p90_s=round(statistics.quantiles(values, n=10, method="inclusive")[8], 3))


def machine_inventory():
    hashes = (ARCHIVE / "hashes.json").read_bytes()
    digest = hashlib.sha256(hashes).hexdigest()
    check(digest == "73fceb04e9d20c7759847962381cbe6f8d4792adb3506c0b86dc5bafbb347508", "Archive identity")
    manifest = {f["path"]: f for f in json.loads(hashes)["files"]}
    steps, ordinary_time, sample, grams = [], [], [], []
    snapshots = {}
    counts = []
    for seed in SEEDS:
        weights, rows, ordinary, back = load_seed(seed, manifest)
        snapshots[seed] = weights
        steps.extend(back)
        ordinary_time.extend(r["elapsed_s"] for r in ordinary)
        sample.extend(r["sample_s"] for r in rows)
        grams.extend(r["gram_s"] for r in ordinary)
        counts.append(dict(seed=seed, groups=len(rows), mixed=sum(0 < sum(r["rewards"]) < 8 for r in rows),
                           tokens=sum(sum(r["lengths"]) for r in rows)))
    tokens = sum(x["tokens"] for x in counts)
    mixed = sum(x["mixed"] for x in counts)
    total_groups = sum(x["groups"] for x in counts)
    check((tokens, mixed, total_groups) == (409229, 106, 192), "Published holdout totals changed")
    observed = dict(hold_samples=summary(sample), ordinary_e2e=summary(ordinary_time),
                    ordinary_reduce=summary(grams), mixed_training_backward_b=summary(steps))
    vocab = 151936
    payload_sizes = dict(single_id_u32=4, id_and_prob32=8, top32_pairs=32 * 8, fp32_row=vocab * 4)
    rate = mixed / total_groups
    estimate = []
    for groups in (4, 8, 16, 32, 64):
        for group_vjps in (2, 5, 8):
            for fraction in (rate, 1.0):
                # The test configuration treats each NPU pair as one worker, with equal work
                # per NPU. One measured B backward is a full group on one NPU.
                def proxy(key):
                    item = (observed["hold_samples"][key] + fraction *
                            (group_vjps * observed["mixed_training_backward_b"][key] / 2
                             + observed["ordinary_reduce"][key]))
                    return round(groups * item / 3600, 3)
                estimate.append(dict(groups_per_seed=groups, full_group_vjps=group_vjps,
                                     mixed_fraction=round(fraction, 6),
                                     six_card_mean_components_hours=proxy("mean_s"),
                                     six_card_p90_components_hours=proxy("p90_s")))
    engineering = ENGINEERING / "ascend-pair/runs/20261216"
    one_step = json.loads((engineering / "six17a/result.json").read_bytes())
    gram = json.loads((engineering / "gram17a/result.json").read_bytes())
    release = json.loads((ENGINEERING / "storage/release_20261216.json").read_bytes())
    size17 = dict(update_wall_s=one_step["update_wall_s"], restore_wall_s=one_step["restore_wall_s"],
                  prewarmed_pair_step_s=[r["seconds"] for r in one_step["pairs"]],
                  gram_reference_optimized_s=[r["seconds"] for r in gram["pairs"]],
                  projected_32_step_hours_at_slowest_warm_pair=32*max(
                      r["seconds"] for r in one_step["pairs"])/3600)
    details = dict(checked_lightweight_files=67*len(SEEDS), hashes_json_sha256=digest, saved_states=snapshots,
                   a32_bytes=sum(row["A"]["bytes"] for row in snapshots.values()),
                   historical_df=release["df_final"], archive_counts=counts, timing_06=observed,
                   timing_17=rounded(size17), bytes_per_valid_token=payload_sizes,
                   payload_bytes_on_old_holdout={k: n*tokens for k,n in payload_sizes.items()},
                   max_group_full_row_bytes=8*1024*vocab*4,
                   single_replica_clocks_per_side_on_old_holdout=vocab*tokens,
                   conditional_work_scenarios=estimate)
    return details


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return round(x, 3)


def main():
    result = {"exact": exact_checks(), "historical": machine_inventory()}
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
