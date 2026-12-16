"""Reproduce the arithmetic and archived A32 claims in the v1.2 decision brief.

From v1.2, run python -B verification/replay_theory.py with Python 3.11 and
NumPy. Reads Git evidence offline. The v1.1 weight and trajectory audit
summaries are checked as receipts. No model, checkpoint or live run is used.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = "../v1.1/runs/RUN-002"
OUTPUT = ROOT / "verification/theory_checks.json"
VOCAB = 151936
LOSS_UNIT = 10**14
PRINT_UNIT = 10**5


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def direction(A, B, C, slope):
    """Tilt coefficients for the three class counts in finite_gap.md §2."""
    M = A + B + C
    low, high = -slope * M / A, (1 - slope) * M / A
    ordinary = -(A * low + C * high) / B
    assert B * ordinary + (A + C) * high == M
    return low, ordinary, high


def explanations(A, B, C, d, cutoff):
    """Enumerate (7) and (8) by extending the third interval one clock at a time."""
    M = A + B + C
    low, ordinary, high = d
    r = 1 + F(A, C)
    for h in range(cutoff):
        high_prefix = F(C * math.perm(A, h), M * math.perm(M - 1, h))
        low_or_ordinary = -(C * high + h * low) / (M - C - h)
        for i in range(cutoff - h):
            n = h + i
            ph = high_prefix * F(math.perm(M - C - h, i), math.perm(M - 1 - h, i))
            po = F(B * math.perm(A, n), M * math.perm(M - 1, n))
            high_tail = -(high + h * low + i * low_or_ordinary) / (M - 1 - n)
            high_means = (high, low, low_or_ordinary, high_tail, high_tail)
            third = -(C * high + ordinary + n * low) / (M - C - 1 - n)
            measure = F(math.comb(n, h) * math.perm(M - 1, n), M**n)
            measure *= (r - 1)**i / r**(2 * n + 1)
            for j in range(cutoff - n):
                remaining = M - 1 - n - j
                tail = -(ordinary + n * low + j * third) / remaining
                ordinary_means = (ordinary, low, low, third, tail)
                yield (1, h, i, j, remaining), po, ph, ordinary_means, high_means, measure
                po *= F(remaining - C, remaining)
                measure *= F(remaining * (n + j + 1), M * (j + 1)) * (r - 1) / r


def small_table():
    """Directly race representative clocks for all 8-action class assignments."""
    d = direction(3, 3, 2, F(9, 20))
    rates = (0, 1, F(5, 2))
    clocks = (1, F(1, 5), F(3, 4), 2, 3)
    rows = []
    for zero in combinations(range(8), 3):
        for high in combinations(sorted(set(range(8)) - set(zero)), 2):
            rows.append([0 if t in zero else 2 if t in high else 1 for t in range(8)])
    checked = 0
    for counts, po, ph, ordinary, high, _ in explanations(3, 3, 2, d, 4):
        intervals = [g for g, size in enumerate(counts) for _ in range(size)]
        for winner, probability, means in ((1, po, ordinary), (2, ph, high)):
            compatible = [row for row in rows if row[0] == winner and all(
                clocks[intervals[t]] * rates[winner] > rates[row[t]] for t in range(1, 8)
            )]
            assert F(len(compatible), len(rows)) == probability
            for t, interval in enumerate(intervals):
                assert sum(d[row[t]] for row in compatible) == len(compatible) * means[interval]
            checked += 1
    assert (len(rows), checked) == (560, 40)
    return {"labelings": len(rows), "posterior_cases": checked}


def winner_lower(A, B, C, slope):
    """Information loss from hiding the winner class, equations (3), (6), (9)."""
    M = A + B + C
    H = 180
    assert M == VOCAB and min(A, B, C) > H
    a, b, c = F(A, M), F(B, M), F(C, M)
    r, kappa = 1 + F(A, C), F(M, M - 1)
    d = direction(A, B, C, slope)
    low, ordinary, high = d
    assert low < 0 < min(ordinary, high) and H * abs(low) < C * high
    N = (1 - c) * (r - 1)
    nu = (C * high + ordinary) / (M - C - 1 - H)
    win = b * ordinary**2 + r * c * high**2
    first = win + a * low**2 + N * nu**2
    second = first + 2 * ((a * low)**2 + (N * nu)**2)
    tail = M * max(x**2 for x in d) * (r / (1 + r))**(H + 1)
    upper_j = kappa * (first + 3 * second / (M - 1 - H) + tail)
    loss = terms = 0
    for counts, po, ph, left, right, measure in explanations(A, B, C, d, 45):
        distance = sum(n * (x - y)**2 for n, x, y in zip(counts, left, right, strict=True))
        term = measure * distance / (1 / po + 1 / ph)
        assert term >= 0
        loss += term.numerator * LOSS_UNIT // term.denominator
        terms += 1
    upper_g = upper_j - kappa * F(loss, LOSS_UNIT)
    assert terms == math.comb(47, 3) and 0 < upper_g < upper_j
    return kappa**2 / upper_g - (b + r**2 * c - 1) / (M - 1), loss, terms


def packet_upper(x, bits):
    """Rational lower/upper brackets on exp(-t) and its integral over [0,1]."""
    def partial(t, degree, offset):
        assert 0 < t < 1
        return sum((-t)**i / math.factorial(i + offset) for i in range(degree + 1))

    # 14 terms of 2 atanh(1/3), then a geometric tail with ratio <= 1/9.
    log_lo = 12 * sum(F(2, n * 3**n) for n in range(1, 29, 2))
    log_hi = log_lo + F(12 * 9, 4 * 29 * 3**29)
    K = 2**bits // VOCAB - 2
    delta_lo, delta_hi = log_lo / K, log_hi / K
    w_lo = F(4095, 4096) * partial(log_hi / 4095, 11, 0)
    variance_hi = 1 - 4096 * (log_lo / 4095)**2
    # rho(t) = integral_0^1 exp(-tu) du is decreasing in t.
    rho_lo, rho_hi = partial(delta_hi, 11, 1), partial(delta_lo, 12, 1)
    nu_hi = partial(2 * delta_lo, 12, 1)
    Q_hi = (1 - x) * nu_hi + x * rho_hi + variance_hi * nu_hi * x**2 + nu_hi - rho_lo**2
    gamma = min(F(1), rho_lo * (1 - x) / Q_hi)
    assert 0 < gamma <= 1 and 0 < rho_lo < rho_hi < 1 and 0 < w_lo < 1
    return 1 - w_lo * gamma * (2 * rho_lo * (1 - x) - Q_hi * gamma)


def numeric_tables(text):
    return [[slot.strip(" $<>") for slot in row.split("|")[1:-1]]
            for row in text.splitlines() if re.match(r"^\| \$\d+/\d+\$", row)]


def finite_certificate():
    doc, audit = read("finite_gap.md"), read("finite_audit.md")
    embedded = doc.split("~~~python\n")[1].split("\n~~~")[0]
    assert digest(doc) in audit and digest(embedded) in audit
    rows, checked = numeric_tables(doc), numeric_tables(audit)
    losses = doc.split("~~~text\n")[1].split("\n~~~")[0].splitlines()
    assert len(rows) == len(checked) == 10 and len(losses) == 5
    results = []
    for idx, (radius, A, B, C, slope) in enumerate(rows[5:]):
        x = F(radius)
        assert int(A) == math.floor(x * VOCAB)
        lower, loss, terms = winner_lower(int(A), int(B), int(C), F(slope))
        assert loss == int(losses[idx])
        assert abs(lower - F(checked[5 + idx][1])) < F(1, 10**13)
        upper = [packet_upper(x, bits) for bits in (24, 32)]
        printed = [math.floor(lower * PRINT_UNIT), *(math.ceil(u * PRINT_UNIT) for u in upper)]
        assert radius == rows[idx][0] and rows[idx] == checked[idx][:4]
        assert [F(s) * PRINT_UNIT for s in rows[idx][1:]] == printed
        assert F(printed[0], PRINT_UNIT) < lower
        assert all(u < F(v, PRINT_UNIT) < lower for u, v in zip(upper, printed[1:], strict=True))
        results.append(dict(tv=radius, loss_floor_units=loss, terms=terms,
                            g_floor=printed[0], c24_ceil=printed[1], c32_ceil=printed[2]))
    gap = min(row["g_floor"] - max(row["c24_ceil"], row["c32_ceil"]) for row in results)
    assert gap > 0 and f"{gap / PRINT_UNIT:.5f}" in audit
    return dict(scope="uniform reference, bounded scores, one continuous race, tablewise unbiased",
                vocabulary=VOCAB, small=small_table(), loss_scale=LOSS_UNIT,
                risk_scale=PRINT_UNIT, comparisons=2 * len(results), minimum_gap_gt=gap / PRINT_UNIT,
                rows=results, embedded_source_sha256_lf=digest(embedded))


# Each original driver verifies its own source inputs and numerical identities.
DRIVERS = {
    "archive_access.json": ("archive_access.py",),
    "archive_batch.csv": ("archive_access.py", "--batch"),
    "archive_coupling.csv": ("archive_access.py", "--coupling"),
    "weighted_tv.json": ("weighted_tv.py",),
    "concentration.json": ("concentration.py", "--check"),
    "check_geometry.json": ("check_geometry.py", "--check"),
    "trial_budget.json": ("trial_budget.py",),
    "prefix_verify.json": ("prefix_verify.py",),
    "hybrid_verify.json": ("hybrid_verify.py", "--check", "hybrid_verify.json"),
    "packet_verify.json": ("packet_verify.py", "--check"),
}


def rerun(name):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    out = subprocess.check_output([sys.executable, "-B", "-X", "utf8", *DRIVERS[name]],
                                  cwd=ROOT, env=env, encoding="utf-8")
    expected = read(name)
    if name.endswith(".json"):
        # JSON number equality allows equivalent 1 and 1.0 in trial_budget.
        assert json.loads(out) == json.loads(expected), name
    else:
        assert out == expected, name
    print(f"Matched {name}", file=sys.stderr, flush=True)


def old_audits(inputs):
    """Verify the published audit counts and their links to the source manifests."""
    audit = json.loads(read(f"{OLD}/verification/independent/recomputed.json"))
    provenance = json.loads(read(f"{OLD}/verification/provenance/provenance.json"))
    weights = json.loads(read(f"{OLD}/verification/archive/weight_verification.json"))["summary"]
    inventory_sha = digest(read(f"{OLD}/verification/archive/hashes.json"))
    assert audit["status"] == provenance["status"] == "PASS"
    assert weights["status"] == "COMPLETE"
    assert weights["inventory_sha256"] == inventory_sha == inputs["archive_index_sha256"]
    assert provenance["launch"]["commit"] == audit["commit"]
    assert set(audit["training"]) == set(inputs["snapshots"])
    for seed, snapshot in inputs["snapshots"].items():
        assert snapshot["metadata"]["identity"] == audit["execution_digest"]
        assert all(audit["training"][seed][key]["nonzero"] == 32 for key in ("A", "B"))
    checkpoints = len(audit["training"]) * 2 * 32
    assert checkpoints == provenance["checkpoint_metadata_only"] == weights["checked"]
    metrics = list(csv.DictReader(read(f"{OLD}/metrics.csv").splitlines()))
    counts = audit["counts"]
    assert len(metrics) == counts["csv_rows"]
    assert {r["group"] for r in metrics} == {"pooled", *audit["training"]}
    assert len({(r["metric"], r["group"]) for r in metrics}) == len(metrics) == 4 * counts["metrics"]
    draws, remainder = divmod(counts["bootstrap_cells"], len(metrics))
    assert remainder == 0 and draws == max(int(r["valid"]) for r in metrics)
    return dict(regraded=provenance["traces"]["regraded"], checkpoint_receipts=checkpoints,
                metric_rows=len(metrics), bootstrap_draws=draws, h3_pass=audit["decisions"]["H3_pass"],
                h4_pass=audit["decisions"]["H4_pass"])


def historical_hours(historical):
    """Timing proxies in the brief, restricted to 5, 7 or 9 group VJPs."""
    rows = historical["archive_counts"]
    pooled = sum(r["mixed"] for r in rows) / sum(r["groups"] for r in rows)
    slowest = max(r["mixed"] / r["groups"] for r in rows)
    timing = historical["timing_06"]
    sample = timing["hold_samples"]["mean_s"]
    backward = timing["mixed_training_backward_b"]["mean_s"]
    reduction = timing["ordinary_reduce"]["mean_s"]

    def proxy(n, fraction):
        return round(40 * (sample + fraction * (n * backward / 2 + reduction)) / 3600, 2)

    return dict(pooled_5=proxy(5, pooled), slowest_5=proxy(5, slowest),
                slowest_7=proxy(7, slowest), slowest_9=proxy(9, slowest))


def holdout(inputs, prior):
    historical = json.loads(read("trial_budget.json"))["historical"]
    for seed, snapshot in inputs["snapshots"].items():
        stored = historical["saved_states"][seed]["A"]
        assert all(snapshot[key] == stored[key] for key in ("bytes", "path", "sha256"))
    access = json.loads(read("archive_access.json"))
    weights = json.loads(read("weighted_tv.json"))
    geometry = json.loads(read("check_geometry.json"))
    concentration = json.loads(read("concentration.json"))
    assert inputs["archive_index_sha256"] == historical["hashes_json_sha256"] == concentration["manifest"]
    assert access["source_manifest"] == weights["source_manifest"] == concentration["manifest"]
    assert access["grouped_resamples"] == weights["grouped_resamples"] == geometry["bootstrap"]
    assert geometry["bootstrap"] == prior["bootstrap_draws"]
    projection = access["projection"]["hold"]
    residual = projection["pinv"]["value"]
    lower = projection["exact_lower_rounded_down"]["free"]
    assert round(residual, 9) == geometry["hold"]["relative_residual"]
    assert lower == geometry["hold"]["robust_lower"]
    batches = [row for row in csv.DictReader(read("archive_batch.csv").splitlines()) if row["m"] == "4"]
    assert len(batches) == 24
    assert {(r["seed"], int(r["batch"])) for r in batches} == {
        (seed, batch) for seed in inputs["snapshots"] for batch in range(8)
    }
    wins = sum(float(r["balanced"]) < float(r["uniform"]) for r in batches)
    assert wins == geometry["preclip_stratified_wins"]
    denominator = math.fsum(float(r["h5_norm"])**2 for r in batches)
    mse = {k: math.fsum(float(r[k]) for r in batches) / denominator for k in ("balanced", "uniform")}
    tv = weights["summaries"]["hold"]["pooled"]
    assert round(tv["tv_weighted"], 9) == geometry["hold"]["weighted_tv"]
    for key in ("tokens", "groups", "mixed"):
        assert tv[key] == sum(r[key] for r in historical["archive_counts"])
    pooled = concentration["splits"]["hold"]["pooled"]
    assert pooled["active"]["p"]["mass"] == tv["active_tokens"]
    threshold = concentration["thresholds"].index(0.25)
    return dict(diagnostic_rows=geometry["archive_rows"], groups=tv["groups"], mixed=tv["mixed"],
                tokens=tv["tokens"], active=tv["active_tokens"], residual=residual, lower=lower,
                four_queries_per_mixed_group_in_eight_group_batches=mse, wins=wins, batches=len(batches),
                weighted_tv=tv["tv_weighted"], p_max_gt_quarter_lower=pooled["active"]["p"]["guaranteed_counts"][threshold],
                weighted_sum_p_squared_lower=pooled["squared"]["p"]["mean_sum_prob_squared_lower"])


def brief_checks(brief, prior, history, hours):
    """Cross-check the cited formula, table values and distinct measurement units."""
    mixed = read("mixed_clocks.md")
    for term in (r"c_Jj+c_Pr+c_Ee\le1", r"\frac{x}{j+r}", r"\frac{x(1-x)}{j+xr+e}"):
        assert term in mixed and term in brief, term
    assert r"B\max_i p_i\to0" in mixed
    assert r"(Y,E,q_Y)" in read("joint_disclosure.md")
    assert r"\varepsilon(2-\varepsilon)" in read("race_constant.md")
    assert "3/6" in read("adversarial_review.md") and "3/6" in brief
    assert not prior["h3_pass"] and not prior["h4_pass"]
    packet = json.loads(read("packet_verify.json"))
    first, second = packet["24"]["equal_moment_tables"]
    assert all(first[k] == second[k] for k in ("target", "mc_variance"))
    ratios = [r["relative_to_mc"] for r in (first, second)]
    assert ratios[0] > 1 > ratios[1]
    assert all(packet[str(b)]["k"] == 2**b // VOCAB - 2 for b in (24, 32))
    batch = history["four_queries_per_mixed_group_in_eight_group_batches"]
    conservative = math.floor(F(str(history["lower"])) * 100 * PRINT_UNIT)
    figures = [f"{prior[k]:,}" for k in ("regraded", "metric_rows", "bootstrap_draws", "checkpoint_receipts")]
    figures.extend([f"{history['residual']:.5%}", f"{conservative / PRINT_UNIT:.5f}%",
                    f"{batch['balanced']:.5f}", f"{batch['uniform']:.5f}",
                    f"{history['wins']}/{history['batches']}", f"{history['weighted_tv']:.8f}",
                    f"{history['p_max_gt_quarter_lower']:,}", f"{history['active']:,}",
                    f"{history['weighted_sum_p_squared_lower']:.7f}", f"{ratios[0]:.3f}", f"{ratios[1]:.5f}"])
    figures.extend(f"{value:.2f}" for value in hours.values())
    for figure in figures:
        assert figure in brief, figure
    protocol = read("protocol_freeze.md")
    assert "MC 共用相同 VJP" in protocol and "单次 VJP" in protocol
    # L0 and TOP32 each once. P reuses MC. The other eight have two replicas.
    replicas = ("MC", "G", "Ptail", "J", "C24", "C32", "MC24", "MC32")
    assert all(key in protocol for key in replicas)
    vjps = 2 + 2 * len(replicas)
    assert f"共 {vjps} 个整组 VJP" in brief
    return dict(numeric_claims_checked=len(figures), synthetic_c24_over_mc=ratios,
                finite_grid_vjps=packet["finite_grid"]["vjp_checks"], frozen_group_vjps=vjps)


def report():
    inputs = json.loads(read("inputs.json"))
    assert inputs["protocol_freeze_sha256"] == digest(read("protocol_freeze.md"))
    prior = old_audits(inputs)
    history = holdout(inputs, prior)
    brief = read("decision_brief.md")
    hours = historical_hours(json.loads(read("trial_budget.json"))["historical"])
    claims = brief_checks(brief, prior, history, hours)
    sources = {
        "decision_brief.md", *re.findall(r"[a-z0-9_]+\.md", brief), "finite_audit.md",
        "adversarial_review.md", "inputs.json", "verification/replay_theory.py",
        *DRIVERS, *(args[0] for args in DRIVERS.values()), f"{OLD}/metrics.csv",
        f"{OLD}/verification/independent/recomputed.json", f"{OLD}/verification/provenance/provenance.json",
        f"{OLD}/verification/archive/weight_verification.json", f"{OLD}/verification/archive/hashes.json",
    }
    hashes = {name: digest(read(name)) for name in sorted(sources)}
    with ThreadPoolExecutor(max_workers=2) as workers:
        outputs = [workers.submit(rerun, name) for name in DRIVERS]
        finite = finite_certificate()
        for output in outputs:
            output.result()
    assert hashes == {name: digest(read(name)) for name in hashes}, "Evidence changed during replay"
    return dict(status="PASS", scope="EXP-002 v1.2 theory arithmetic and historical v1.1 RUN-002 evidence",
                command="python -B verification/replay_theory.py", matched_outputs=list(DRIVERS),
                finite_certificate=finite, prior_audit_receipts=prior, a32_holdout=history,
                decision_brief=claims, historical_hours_proxy=hours, sha256_lf=hashes)


def main():
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Create a new receipt exclusively")
    args = parser.parse_args()
    if args.write and OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    result = report()
    if args.write:
        with OUTPUT.open("x", encoding="utf-8", newline="\n") as dest:
            dest.write(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    assert json.loads(OUTPUT.read_bytes()) == result, "Replay differs from theory_checks.json"
    print(f"PASS {len(DRIVERS)} archived outputs, {result['finite_certificate']['comparisons']} "
          "finite risk separations and decision brief checks")


if __name__ == "__main__":
    main()
