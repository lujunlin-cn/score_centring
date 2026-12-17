"""Recalculate the six-card planning scenarios from the repository, without a device."""
import argparse
import csv
from datetime import datetime
from fractions import Fraction
from functools import lru_cache
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from statistics import fmean
import sys


VERSION = Path(__file__).resolve().parents[1]
RUN = VERSION / "runs/RUN-001"
CHECKS = VERSION / "verification/tail-replay"
ENGINEERING = VERSION.parents[1] / "EXP-003/engineering"
ACCEPTANCE = ENGINEERING / "ascend-pair/runs/20261216"
sys.path.insert(0, str(ENGINEERING))
from policy_storage import PARAMETERS, disk_plan


SEEDS = (2026121401, 2026121402, 2026121403)
CARDS = 6
NET = 0.70
HOUR = 3600
GB = 10**9
PLAN_14_CARD_HOURS = 1000
RECEIPT_SHA256 = {
    "initial": "03c0938be6abfbdda6043315dcbde344e98391feccfe60982f06afb1b499e2a0",
    "jax": "8df5e24158a4ee775e3f7d9063773cce717e016718676dc75b6d9da3a641d603",
    "forward": "f7578d72449769992816c5a855eba3fe1195f3d802403aec9f8a4c3dc6220b92",
    "direct": "7a8237cc2ce357d6d585bdd14dbbd414ee05e13943a0be0dad95ebfeaaccad62",
}


def read(path, expected=None):
    data = path.read_bytes()
    if expected and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected evidence hash: {path}")
    return json.loads(data)


def wall(receipt):
    start = datetime.fromisoformat(receipt["started_at"])
    end = datetime.fromisoformat(receipt["finished_at"])
    if end <= start:
        raise ValueError("Invalid timer")
    return (end - start).total_seconds()


def replay(stage):
    folder = CHECKS / stage
    receipt = read(folder / "receipt.json", RECEIPT_SHA256[stage])
    if receipt["state"] != "SUCCEEDED" or receipt["exit_code"] != 0:
        raise ValueError(f"Incomplete replay: {stage}")
    for name in ("stdout", "stderr"):
        log = (folder / f"{name}.log").read_bytes()
        if len(log) != receipt[name + "_bytes"] or hashlib.sha256(log).hexdigest() != receipt[name + "_sha256"]:
            raise ValueError(f"Replay log changed: {stage}/{name}")
    rows = []
    for seed in SEEDS:
        name = f"{seed}.json"
        rows.append(read(folder / name, receipt["results"][name]))
    return wall(receipt), rows


def observed_06():
    manifest = read(RUN / "run_manifest.json")
    costs = (RUN / "costs.csv").read_bytes()
    if hashlib.sha256(costs).hexdigest() != manifest["sha256"]["costs.csv"]:
        raise ValueError("Unexpected costs.csv")
    rows = list(csv.DictReader(costs.decode().splitlines()))
    confirm = [r for r in rows if r["phase"] == "confirm"]
    diagnostics = read(RUN / "diagnostics.json", manifest["sha256"]["diagnostics.json"])["confirm"]
    if len(rows) != 117 or len(confirm) != 93 or diagnostics["gradient_directions"] != 45 * 18:
        raise ValueError("Expected frozen v1.2 prefix")
    by_seed = []
    for seed in SEEDS:
        subset = [r for r in confirm if int(r["seed"]) == seed]
        mixed = [float(r["elapsed_s"]) for r in subset if 0 < int(r["correct"]) < 8]
        constant = [float(r["elapsed_s"]) for r in subset if int(r["correct"]) in (0, 8)]
        by_seed.append(dict(seed=seed, groups=len(subset), mixed=len(mixed),
                            mean_s=fmean(mixed + constant), mixed_s=fmean(mixed), constant_s=fmean(constant)))
    if [(s["groups"], s["mixed"]) for s in by_seed] != [(32, 17), (29, 15), (32, 13)]:
        raise ValueError("Group composition changed")
    controller_s = wall(manifest["controller"])
    tokens = sum(int(r["valid_tokens"]) for r in confirm)
    mean_s = fmean(float(r["elapsed_s"]) for r in confirm)
    if tokens != diagnostics["tokens"] or diagnostics["groups"] != len(confirm):
        raise ValueError("Confirmation mismatch")
    checks = {}
    for tag in ("initial", "jax"):
        elapsed, record = replay(tag)
        checks[tag] = dict(wall_s=elapsed, positions=sum(x["counts"]["positions"] for x in record),
                           labels=len(record[0]["labels"]), questions=[x["question"] for x in record])
    elapsed, forward = replay("forward")
    positions = sum(x["counts"]["positions"] for seed in forward for x in seed)
    if positions != diagnostics["active_tokens"]:
        raise ValueError("Forward replay mismatch")
    checks["forward"] = dict(wall_s=elapsed, positions=positions, groups=sum(map(len, forward)))
    return dict(prefix_wall_h=controller_s/HOUR, prefix_card_h=controller_s*CARDS/HOUR,
                prefix_groups_per_h=len(rows)*HOUR/controller_s, confirmation_tokens=tokens,
                confirmation_pair_s=mean_s, group_only_six_card_rate=3*HOUR/mean_s, by_seed=by_seed,
                observations=checks, peak_worker_rss_gib=diagnostics["peak_rss_kib_per_worker"]/2**20,
                peak_torch_gib=diagnostics["peak_torch_allocated_bytes_per_device"]/2**30)


def direct_timing(history):
    elapsed, records = replay("direct")
    _, forward = replay("forward")
    rows = []
    for prior, measurements, anchors in zip(history["by_seed"], records, forward, strict=True):
        seed = prior["seed"]
        if len(measurements) != len(anchors) or len(measurements) != prior["mixed"]:
            raise ValueError("Incomplete direct checks")
        for r, anchor in zip(measurements, anchors, strict=True):
            if (r["seed"] != seed or r["row_sha256"] != anchor["row_sha256"]
                    or r["trace_sha256"] != anchor["trace_sha256"] or r["question"] != anchor["question"]
                    or r["labels"] != ["full", "TOP32", "MC.0", "MC.1", "Ptail.0", "Ptail.1"]):
                raise ValueError("Unpaired direct checks")
        seconds = [m["seconds"] for m in measurements]
        mixed_share = len(seconds)/prior["groups"]
        mixed_plus_constant = mixed_share*fmean(seconds) + (1-mixed_share)*prior["constant_s"]
        rows.append(dict(seed=seed, groups=len(seconds), mean_s=fmean(seconds),
                         total_h=sum(seconds)/HOUR, longest_s=max(seconds),
                         with_old_constant_groups_s=mixed_plus_constant))
    cap = max(row["with_old_constant_groups_s"] for row in rows)
    return dict(mixed_only=True, wall_s=elapsed, card_h=elapsed*CARDS/HOUR, by_seed=rows,
                projected_192_h_using_old_constant_costs=64*cap/HOUR/NET)


def tail_rows():
    """Only the sealed head packets and response lengths enter the no-hit calculation."""
    import numpy as np
    from independent_tail_audit import PAIR, archives, digest, sealed

    files, _ = archives()
    rows = []
    for key in sorted(files):
        if "/confirm/row_" not in key:
            continue
        record = sealed(files[key])
        rewards = record["rewards"]
        if len(set(rewards)) < 2:
            continue
        packet = files[record["payload_path"] + "/TOP32_0.bin"]
        if digest(packet) != record["payload_files"]["TOP32_0.bin"]:
            raise ValueError("Head hash mismatch")
        head = np.frombuffer(packet, PAIR).reshape(-1, 32)["q"]
        factors = np.repeat((np.asarray(rewards) - fmean(rewards)) / 7, record["lengths"])
        if len(factors) != len(head) or not np.isfinite(head).all() or (head < 0).any():
            raise ValueError("Invalid probabilities or missing factors")
        rows.append((head, factors))
    if len(rows) != 45 or sum(len(h) for h, _ in rows) != 90620:
        raise ValueError("Different mixed-group coverage")
    return rows


def no_hit(rows, width, bits, extra):
    """Exact scheduling probabilities, conditional on the observed head masses."""
    import numpy as np
    totals = np.zeros(10, dtype=np.float64)
    for probs, factors in rows:
        n = len(factors)
        draws = 8*extra*n // bits
        k, rem = divmod(draws, n)
        f = rem/n
        beta = np.array([math.fsum([1., *(-row[:width])]) for row in probs])
        if not ((0 < beta) & (beta < 1)).all():
            raise ValueError("Out-of-range observed tail")
        miss = (1-beta)**k * (1-f*beta)
        rare = (1-f) * (k*beta <= 1) + f * ((k+1)*beta <= 1)
        w = (factors*beta)**2
        totals += (n, draws, beta.sum(), miss.sum(), rare.sum(), (beta**2*miss).sum(),
                   (beta**2).sum(), (w*miss).sum(), w.sum(), (draws/n)*beta.sum())
    n, draws, mass, miss, rare, sq_miss, sq, w_miss, w, hits = totals
    return dict(head_K=width, head_bytes=width*12, bits_per_call=bits, extra_bytes=extra,
                calls=int(draws), mean_calls=draws/n, mean_tail=mass/n, no_hit=miss/n,
                expected_fraction_n_beta_le_1=rare/n, beta2_no_hit=sq_miss/sq,
                reward_beta2_no_hit=w_miss/w, expected_tail_hits=hits)


def weak_compositions(total, count):
    if count == 1:
        yield (total,)
    else:
        for first in range(total+1):
            for rest in weak_compositions(total-first, count-1):
                yield (first, *rest)


def balanced(total, count):
    k, r = divmod(total, count)
    yield (k,) * (count-r) + (k+1,) * r


def miss_distribution(beta, allocation):
    """Probability generating polynomial of the number of unobserved signs."""
    pmf = [Fraction(1)]
    for calls in allocation:
        miss = (1-beta)**calls
        pmf = [a*(1-miss)+b*miss for a, b in zip(pmf+[0], [0]+pmf)]
    return pmf


def bellman(beta, allocations):
    @lru_cache(None)
    def remaining(m, b, rounds):
        if not m or not b or not rounds:
            return Fraction(m)
        best = Fraction(m)
        for spend in range(b+1):
            for allocation in allocations(spend, m):
                pmf = miss_distribution(beta, allocation)
                expected = sum(p*remaining(k,b-spend,rounds-1) for k,p in enumerate(pmf))
                best = min(best, expected)
        return best
    return remaining


def two_batch_laws(n, budget, beta):
    """Law of J at each possible first spend, always balancing within batches."""
    laws = []
    for spend in range(budget + 1):
        first = miss_distribution(beta, next(balanced(spend, n)))
        observed = [Fraction(0)] * (n+1)
        for pending, mass in enumerate(first):
            second = next(balanced(budget-spend, pending)) if pending else ()
            for misses, prob in enumerate(miss_distribution(beta, second)):
                observed[n-misses] += mass*prob
        if sum(observed) != 1:
            raise ValueError("Non-normalized hit distribution")
        laws.append(observed)
    return laws


def posterior_risk_ratio(law, rho):
    """Bayes risk / prior second moment of the sum of parallel signs."""
    n = len(law)-1
    return law[0] + sum(p*(n-j)*(1-rho)/(n*(1+(j-1)*rho))
                        for j, p in enumerate(law[1:], 1))


def risk_endpoints(law, rho, unbiased):
    """A and C in the affine risk A*(1-x)+C*x, using finite population moments."""
    n = len(law)-1
    factor = 1 + (n-1)*rho
    ratio = posterior_risk_ratio(law, rho)
    if unbiased:
        factor /= 1-ratio
    zero_mean = Fraction(0)
    aligned = n*law[0]
    for j, p in enumerate(law[1:], 1):
        weight = factor/(1+(j-1)*rho)
        zero_mean += p*weight**2*j*(n-j)/(n*(n-1))
        aligned += p*(weight*j-n)**2/n
    x = (1+(n-1)*rho)/n
    if (1-x)*zero_mean+x*aligned != factor*ratio:
        raise ValueError("Risk under the sign prior differs from the proposed lower bound")
    return zero_mean, aligned


def two_batch_certificate():
    """Isolate a saddle point by rational intervals and exclude rival first spends."""
    n, budget, beta = 4, 11, Fraction(1, 4)
    laws = two_batch_laws(n, budget, beta)
    coverage = [posterior_risk_ratio(law, Fraction(0)) for law in laws]
    best_spend = min(range(budget+1), key=coverage.__getitem__)
    if coverage.count(coverage[best_spend]) != 1:
        raise ValueError("Coverage optimum is tied")
    if coverage[best_spend]*n != bellman(beta, weak_compositions)(n, budget, 2):
        raise ValueError("Coverage optimum disagrees with exhaustive search")
    out = dict(n=n, budget=budget, beta=str(beta), orthogonal_first_spend=best_spend,
               orthogonal_risk=[str(v) for v in coverage])
    for unbiased in (False, True):
        # At a root of A-C the policy is minimax if it attains the Bayes
        # lower bound. Monotonicity of the ratio gives a strict gap on the
        # entire bracket regardless of whether the root itself is rational.
        winners = []
        for spend, law in enumerate(laws):
            lo, hi = Fraction(0), Fraction(1)
            for _ in range(44):
                mid = (lo+hi)/2
                a, c = risk_endpoints(law, mid, unbiased)
                if a < c:
                    lo = mid
                else:
                    hi = mid
            left = risk_endpoints(law, lo, unbiased)
            right = risk_endpoints(law, hi, unbiased)
            if left[0] > left[1] or right[0] < right[1]:
                continue
            low = posterior_risk_ratio(law, hi)
            high = posterior_risk_ratio(law, lo)
            rival = min(posterior_risk_ratio(other, hi)
                        for k, other in enumerate(laws) if k != spend)
            if rival <= high:
                continue
            if unbiased:
                low /= 1-low
                high /= 1-high
            risk = [(1+(n-1)*lo)*low, (1+(n-1)*hi)*high]
            winners.append(dict(first_spend=spend, rho_bounds=[str(lo), str(hi)],
                                risk_bounds=[str(v) for v in risk],
                                risk_approx=float(sum(risk)/2),
                                min_rival_ratio_gap=str(rival-posterior_risk_ratio(law, lo))))
        if len(winners) != 1 or winners[0]["first_spend"] == best_spend:
            raise ValueError("No strict two-batch reversal certificate")
        out["parallel_unbiased" if unbiased else "parallel"] = winners[0]
    return out


def asymmetric_check():
    """Check all sign histories against the reduced Bayes recursion on unseen rows."""
    rates = (Fraction(1, 4), Fraction(2, 5), Fraction(1, 2))
    vectors = ((1, 0), (-1, 2), (2, 1))
    n = len(rates)
    worlds = list(product((-1, 1), repeat=n))
    # Beta(1,1) makes the number of positive signs uniform.
    prior = {s: Fraction(1, (n+1)*math.comb(n, s.count(1))) for s in worlds}

    def target(signs):
        return tuple(sum(x*s for x, s in zip(column, signs)) for column in zip(*vectors))

    @lru_cache(None)
    def cells(unseen, budget):
        actions = []
        for spend in range(budget+1):
            for counts in weak_compositions(spend, len(unseen)):
                miss = [(1-rates[i])**k for k, i in zip(counts, unseen)]
                transitions = {}
                for flags in product((0, 1), repeat=len(unseen)):
                    p = math.prod(q if flag else 1-q for q, flag in zip(miss, flags))
                    if p:
                        child = tuple(i for i, flag in zip(unseen, flags) if flag)
                        transitions[child] = p
                actions.append((budget-spend, transitions))
        return actions

    @lru_cache(None)
    def reduced(unseen, budget, rounds):
        if not unseen or not budget or not rounds:
            trace = sum(x*x for i in unseen for x in vectors[i])
            sign = tuple(int(i in unseen) for i in range(n))
            total = sum(x*x for x in target(sign))
            return Fraction(2, 3)*(trace + Fraction(total, 2+n-len(unseen)))
        return min(sum(p*reduced(child, left, rounds-1) for child, p in transitions.items())
                   for left, transitions in cells(unseen, budget))

    @lru_cache(None)
    def full(history, budget, rounds):
        unseen = tuple(i for i, s in enumerate(history) if not s)
        support = [w for w in worlds if all(not h or h == s for h, s in zip(history, w))]
        mass = sum(prior[w] for w in support)
        if not unseen or not budget or not rounds:
            mean = target(tuple(sum(prior[w]*w[i] for w in support)/mass for i in range(n)))
            value = sum(prior[w]*sum((x-y)**2 for x, y in zip(target(w), mean))
                        for w in support)/mass
        else:
            def expected(left, transitions):
                total = Fraction(0)
                for child, p in transitions.items():
                    for w in support:
                        state = tuple(0 if i in child else w[i] for i in range(n))
                        total += p*prior[w]*full(state, left, rounds-1)
                return total/mass
            value = min(expected(left, transitions) for left, transitions in cells(unseen, budget))
        a = 1+history.count(1)
        b = 1+history.count(-1)
        h = Fraction(4*a*b, (a+b)*(a+b+1))
        if value != h*reduced(unseen, budget, rounds)*Fraction(3, 2):
            raise ValueError("Sign history changed the optimal Bayes value beyond its posterior scale")
        return value

    answer = full((0,)*n, 5, 3)
    return dict(worlds=len(worlds), rates=list(map(str, rates)), vectors=list(map(list, vectors)),
                budget=5, rounds=3, bayes_risk=str(answer),
                full_states=full.cache_info().currsize, reduced_states=reduced.cache_info().currsize)


def fluid(rounds, load):
    def path(start):
        z = start
        total = 0.
        for _ in range(rounds-1):
            total += z
            if z > 700:
                return start+1., 0.
            z = math.expm1(z)
        return start - math.expm1(-total), math.exp(-total-z)

    lo, hi = 0., load
    for _ in range(80):
        mid = (lo + hi)/2
        if path(mid)[0] < load:
            lo = mid
        else:
            hi = mid
    return path((lo+hi)/2)[1]


def batch_checks():
    examples = {}
    count = 0
    for beta in (Fraction(1, 4), Fraction(1, 2)):
        exhaustive = bellman(beta, weak_compositions)
        equal = bellman(beta, balanced)
        d = -math.log1p(-float(beta))
        for m in range(1, 5):
            for b in range(1, 9):
                for rounds in range(1, 4):
                    value = exhaustive(m,b,rounds)/m
                    if value != equal(m,b,rounds)/m:
                        raise ValueError("Unbalanced policy is better")
                    phi = fluid(rounds,d*b/m)
                    gap = rounds*(d/m+d*d/8)+math.sqrt(float(beta*b))/m
                    if not phi-1e-13 <= float(value) <= phi+gap+1e-13:
                        raise ValueError("Fluid comparison failed")
                    count += 1
                # A fully sequential experiment reveals one new sign per success.
                sequential = sum(max(m-s,0)*math.comb(b,s)*beta**s*(1-beta)**(b-s)
                                 for s in range(b+1)) / m
                if sequential != equal(m,b,b)/m:
                    raise ValueError("Sequential formula failed")
        examples[str(beta)] = {str(r): str(equal(4,8,r)/4) for r in (1,2,3,8)}
    return dict(exhaustive_states=count, exact_unrevealed_4_rows_8_calls=examples,
                two_batch_geometry=two_batch_certificate(),
                asymmetric_bayes_check=asymmetric_check(),
                critical_R_times_phi={str(r): r*fluid(r,1.) for r in (1,2,4,8,16,32,64,128,256,1024)})


def plan_06(history):
    slow = max(r["mean_s"] for r in history["by_seed"])
    stress = max(r["mixed_s"] for r in history["by_seed"])
    one_pass = 64*slow/HOUR/NET
    stress_pass = 64*stress/HOUR/NET
    # The third pair starts late to admit a 1.7B timing probe on the same host.
    scenarios = {str(net): 64*slow/HOUR/net for net in (0.50, 0.70, 0.85, 1.)}
    return dict(paired_dev_24_h=8*slow/HOUR/NET, one_pass_192_h=one_pass,
                one_pass_192_card_h=one_pass*CARDS, mixed_stress_pass_h=stress_pass,
                two_pass_h_including_probe=8+2*one_pass, two_pass_stress_h_including_probe=8+2*stress_pass,
                slow_pair_s_per_question_two_pass_cap=(96-8-16)*NET*HOUR/64,
                one_pass_192_h_per_net_fraction=scenarios)


def training_17():
    six = read(ACCEPTANCE/"six17a/result.json",
               "b57c56f2ba53aca844b6aed283db0349aff015bed243c2b407c740cae7ec0b93")
    gram = read(ACCEPTANCE/"gram17a/result.json",
                "5fbb365a68d78c3f9decf3eaaede39ac3ce2823852cc7a3790fb056cd946acd2")
    restart = read(ACCEPTANCE/"restart17a/result.json",
                   "1eace596f07296f88bbcc248e3cc8deada10782fd40357f3b58317c0bfec3c58")
    for slot, row in enumerate(restart["pairs"]):
        for kind in ("continuous", "restarted"):
            actual = read(ACCEPTANCE / "restart17a" / f"{kind}_{slot}" / "step_2.json")
            if row["seed"] != SEEDS[slot] or actual != row["step_2"]:
                raise ValueError("Restart signature changed")
    warm = [r["seconds"] for r in six["pairs"]]
    extra = six["update_wall_s"] + six["restore_wall_s"]
    projection = (extra + 31*max(warm)) / HOUR / NET
    cap = 84*NET*HOUR/48
    return dict(cold_step_s=six["update_wall_s"], warm_step_s=warm, restore_s=six["restore_wall_s"],
                restart_advance_s=restart["wall_s"]["restarted"], tokens_per_s=six["total_valid_tokens_per_s"],
                gram_single_response_basis_s=[r["seconds"] for r in gram["pairs"]],
                peak_gram_torch_gib=max(max(r["peak_bytes"]) for r in gram["pairs"])/2**30,
                projected_train_32_h=projection, projected_train_32_card_h=projection*CARDS,
                warm_step_s_cap=(12*NET*HOUR-extra)/31, diagnostic_h_cap=84,
                cap_s_per_question=cap, two_block_cap_s_per_block=cap/2,
                examples_at_seconds_per_8_direction_block={
                    str(seconds): {"one_block_hours": seconds*48/HOUR/NET,
                                   "two_block_hours": seconds*96/HOUR/NET}
                    for seconds in (1200, 1800, 2400)},
                legacy_200_card_h_question_cap_without_setup_s=(200/CARDS-projection)*HOUR*NET/48)


def storage(history):
    policies = {}
    for size, archive in (("1.7B", True), ("14B", True), ("14B", False)):
        model = disk_plan(size, 1000, milestones=(16, 32), archive_between_seeds=archive)
        transfer_hours = 12 if size == "1.7B" else 24
        archive_bytes = 3*2*8*PARAMETERS[size]
        key = size if archive else "14B_keep_all_seeds"
        policies[key] = dict(required_gb=model["min_free_gb"], peak_pairs=model["peak_pairs"],
                             windows_weights_gb=archive_bytes/GB, archive_hours=transfer_hours,
                             raw_transfer_mb_s=archive_bytes/1e6/transfer_hours/HOUR,
                             budgeted_transfer_mb_s=archive_bytes/1e6/transfer_hours/HOUR/NET)
    one_17 = PARAMETERS["1.7B"] * 4 / GB
    one_14 = PARAMETERS["14B"] * 4 / GB
    per_group = 8192*151936*4
    mean_group = history["confirmation_tokens"] * 151936 * 4 / 93
    snapshots = read(VERSION / "inputs.json")["snapshots"]
    return dict(policies=policies, existing_06_snapshots_gb=sum(v["bytes"] for v in snapshots.values())/GB,
                vector_only_gb=dict(six_copies_06_18=596049920*4*18*6/GB,
                                    six_copies_17_8=one_17*8*6, six_copies_17_16=one_17*16*6,
                                    staged_17_16=one_17*8*9, one_14=one_14,
                                    sharded_14_8_total=one_14*8, sharded_14_16_total=one_14*16),
                dense_fp32_per_group_max_gb=per_group/GB,
                dense_fp32_192_historical_length_gb=mean_group*192/GB,
                dense_fp32_192_full_length_gb=per_group*192/GB,
                paired_save_17_three_seeds_32_steps_gb=32*3*8*PARAMETERS["1.7B"]/GB,
                paired_save_14_three_seeds_32_steps_gb=32*3*8*PARAMETERS["14B"]/GB)


def plan_14():
    net = round(100 * HOUR * NET)
    return dict(scenario_card_h=PLAN_14_CARD_HOURS, hours=PLAN_14_CARD_HOURS/CARDS,
                engineering_h=24, transfer_h=24, compute_h=100,
                spare_h=PLAN_14_CARD_HOURS/CARDS-148, net_compute_s=net,
                full_schedule_example_max_step_s={str(question_s): (net-72*question_s)/96
                                                  for question_s in (600, 1200, 1800, 2400, 3000)})


def build(direct=False):
    history = observed_06()
    window_hours = (14, 68+40/60, 96, 120, 48)
    data = dict(scope="Proposed capacity scenarios only", six_card_calendar_h=sum(window_hours),
                calendar_card_h=CARDS*sum(window_hours), net_fraction=NET,
                measured_06=history, schedule_06=plan_06(history),
                engineering_and_schedule_17=training_17(), schedule_14=plan_14(), storage=storage(history))
    data["feedback"] = batch_checks()
    rows = tail_rows()
    data["tail_sampling"] = [no_hit(rows,32,bits,b) for bits in (18,96) for b in (12,256,384)]
    data["head_grid"] = [no_hit(rows,k,18,12) for k in (1,4,8,16)]
    if direct:
        data["measured_06"]["observations"]["direct"] = direct_timing(history)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", action="store_true", help="Include the 45-group direct-gradient replay.")
    args = parser.parse_args()
    print(json.dumps(build(args.direct), indent=2, allow_nan=False))
