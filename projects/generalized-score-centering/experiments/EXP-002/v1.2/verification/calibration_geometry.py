"""Post hoc geometry of the 24 sealed A32 calibration groups. Standard library only.

Point this at the RUN-001 tree. No confirmation data, computation of gradients,
new auxiliary draws or updates are needed. All projection calculations are exact
on the stored binary64 Gram entries. Use --theory to check the paired-table
construction and its analytic bounds separately without any external input.
"""
import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
import math
from pathlib import Path
import struct

SEEDS = (2026121401, 2026121402, 2026121403)
GAMMA = F("0.7378079135542791")
EXECUTION = "1d195a6f1007f64e07e1eb46db77c5f348ef9497876642d9312b4d6d4e6a75d1"
SEAL = "8a5aa47774aeee63d0bf58959c45901c486a06d2781dc391c8e62d6065118327"
METHODS = ("MC", "G", "Ptail", "J", "C24", "C32", "MC24", "MC32", "TOP32")
LABELS = ["L0", *(f"{m}.{j}" for m in METHODS[:-1] for j in range(2)), "TOP32.0"]
HEAD = struct.Struct("<Id")


def require(condition, where):
    if not condition:
        raise ValueError(where)


def digest(value):
    data = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True,
                      allow_nan=False)
    return sha256(data.encode("utf-8")).hexdigest()


def sealed(path, expected):
    envelope = json.loads(path.read_bytes())
    require(digest(envelope["data"]) == expected == envelope["sha256"], path)
    return envelope["data"]


def calibration(root):
    require(digest(json.loads((root/"execution_freeze.json").read_bytes())) == EXECUTION, root)
    barrier = root/"barriers"/"calibration"
    members = sealed(barrier/"complete.json", SEAL)
    rows = []
    for seed, anchor in zip(SEEDS, members, strict=True):
        case = root/"seeds"/str(seed)
        member = sealed(barrier/f"{seed}.json", anchor)
        require((member["execution"], member["phase"], member["seed"])
                == (EXECUTION, "calibration", seed), seed)
        journal = sealed(case/"calibration.json", member["sha256"])
        require(journal["execution"] == EXECUTION and journal["seed"] == seed
                and len(journal["rows"]) == 8, seed)
        for i, checksum in enumerate(journal["rows"]):
            row = sealed(case/"cal"/f"row_{i:03d}.json", checksum)
            require((row["seed"], row["phase"], row["index"], row["execution"])
                    == (seed, "cal", i, EXECUTION), checksum)
            require(row["labels"] == LABELS and not row["smoke_coefficients"], checksum)
            require(len(row["rewards"]) == len(row["lengths"]) == 8
                    and set(row["rewards"]).issubset({0, 1})
                    and sum(row["lengths"]) == row["valid_tokens"], checksum)
            scores = [(r - sum(row["rewards"])/8)/7 for r in row["rewards"]]
            require(scores == row["coefficients"], checksum)
            folder = (root/row["payload_path"]).resolve()
            require(folder.is_relative_to((case/"cal"/"attempts").resolve()), folder)
            rows.append(row)
    require(len({row["semantic_id"] for row in rows}) == len(rows), "repeated problem")
    return rows


def costs_and_mass(root, rows):
    token_count = active = matched = fallback = 0
    p_max, tv, head, weighted_head, weight = [], [], [], [], []
    costs = {method: 0 for method in ("L0", *METHODS, "P")}
    for row in rows:
        n = row["valid_tokens"]
        token_count += n
        if len(set(row["rewards"])) == 2:
            active += n
        folder = root/row["payload_path"]
        aux = json.loads((folder/"auxiliary.json").read_bytes())
        require(digest(aux) == row["aux_sha256"], folder)
        for j in range(2):
            pieces = [p for p in aux["blocks"] if p["replica"] == j]
            require(sum(p["rows"] for p in pieces) == n, folder)
            matched += sum(p["matches"] for p in pieces)
            for piece in pieces:
                diagnostics = piece["diagnostics"]
                require(diagnostics["C24"]["fallback"] == diagnostics["C32"]["fallback"],
                        "different clock windows")
                fallback += diagnostics["C24"]["fallback"]
            for method in (*METHODS, "P"):
                name = f"{method}_{j}.bin"
                raw = (folder/name).read_bytes()
                require(sha256(raw).hexdigest() == row["payload_files"][name]
                        == aux["payload_sha256"][name], name)
                require(len(raw) == row["payload_bytes"][method], name)
                if j == 0:
                    costs[method] += len(raw)
        costs["L0"] += n*151936*4
        p_max.extend(t["p_max_sum"] for t in row["timing"])
        tv.extend(t["tv_sum"] for t in row["timing"])
        head_data = (folder/"TOP32_0.bin").read_bytes()
        masses = [math.fsum(HEAD.unpack_from(head_data, HEAD.size*(32*k+i))[1]
                            for i in range(32)) for k in range(n)]
        require(math.isclose(math.fsum(masses), math.fsum(t["q_head_sum"] for t in row["timing"]),
                             rel_tol=1e-12), "head sum")
        head.extend(masses)
        start = 0
        for a, length in zip(row["coefficients"], row["lengths"], strict=True):
            weighted_head.append(a*a*math.fsum(masses[start:start+length]))
            weight.append(a*a*length)
            start += length
    return dict(tokens=token_count, active_tokens=active, per_replica_bytes=costs,
                mean_p_max=math.fsum(p_max)/token_count, mean_tv=math.fsum(tv)/token_count,
                mean_q_head32=math.fsum(head)/token_count,
                coefficient_squared_weighted_q_head32=math.fsum(weighted_head)/math.fsum(weight),
                matched=matched, fallbacks_24=fallback, auxiliary_visits=2*token_count)


def sub(a, b):
    return tuple(x-y for x, y in zip(a, b, strict=True))


def normal_matrix(gram, controls, replicas):
    """Rows correspond to M, M-G, M-Cb as chosen. M is the MC error."""
    base = LABELS.index("MC.0")
    normal = [[F(0)]*(1+len(controls)) for _ in range(1+len(controls))]
    for j in replicas:
        k = base+j
        keys = [LABELS.index(f"{m}.{j}") for m in controls]
        normal[0][0] += gram[k][k]
        for a, i in enumerate(keys, 1):
            normal[0][a] += gram[k][k]-gram[k][i]
            normal[a][0] = normal[0][a]
            for b, l in enumerate(keys, 1):
                normal[a][b] += gram[k][k]-gram[k][i]-gram[k][l]+gram[i][l]
    return [[x/len(replicas) for x in row] for row in normal]


def combine(matrices):
    return [[sum(values) for values in zip(*rows, strict=True)]
            for rows in zip(*matrices, strict=True)]


def minimum(normal):
    """Exact Schur complement, with a checked zero-energy branch for constant groups."""
    scale, *cross = normal[0]
    if scale == 0:
        require(not any(any(row) for row in normal), "nonzero control with zero baseline")
        return F(0), [F(0)]*len(cross)
    d = normal[1][1]
    require(d > 0, "singular direction")
    if len(cross) == 1:
        beta = [cross[0]/d]
    else:
        x, y = cross
        z, w = normal[1][2], normal[2][2]
        determinant = d*w-z*z
        require(determinant > 0, "collinear directions")
        beta = [(w*x-z*y)/determinant, (d*y-z*x)/determinant]
    for row, target in zip(normal[1:], cross, strict=True):
        require(sum(a*b for a, b in zip(row[1:], beta, strict=True)) == target, "normal equation")
    residual = scale-sum(a*b for a, b in zip(cross, beta, strict=True))
    require(0 <= residual <= scale, "invalid projection energy")
    return residual, beta


def risks(gram, method):
    """Return paired MSE, variance and signed squared-bias estimate."""
    if method == "P":
        method = "MC"
    i = LABELS.index(f"{method}.0")
    j = i if method == "TOP32" else i+1
    mse = (gram[i][i]+gram[j][j])/2
    bias2 = gram[i][j]
    variance = (gram[i][i]+gram[j][j]-gram[i][j]-gram[j][i])/2
    require(mse == variance+bias2 and variance >= 0, "risk decomposition")
    return mse, variance, bias2


def risk_summary(grams):
    total = combine(grams)
    mc = risks(total, "MC")[0]
    result = {"L0": {"reference_energy": total[0][0]/len(grams), "mse": 0}}
    for method in (*METHODS, "P"):
        mse, variance, bias = risks(total, method)
        wins = sum(risks(h, method)[0] < risks(h, "MC")[0] for h in grams)
        result[method] = dict(mse=mse/len(grams), variance=variance/len(grams),
                              bias2=bias/len(grams), mse_over_mc=mse/mc,
                              mse_over_l0_energy=mse/total[0][0], wins_over_mc=wins)
    return result


def control_geometry(grams, method):
    """Scale the correction as recorded, including any frozen coefficient."""
    gram = combine(grams)
    m, g = LABELS.index("MC.0"), LABELS.index(f"{method}.0")
    e = risks(gram, "MC")
    t = risks(gram, method)
    cross = (gram[m][g]+gram[m+1][g+1])/2
    cross_bias = (gram[m][g+1]+gram[m+1][g])/2
    b = sub(e, (cross, cross-cross_bias, cross_bias))
    d = [v-u+2*w for u, v, w in zip(e, t, b, strict=True)]
    normal = normal_matrix(gram, [method], [0, 1])
    require([list(row) for row in normal] == [[e[0], b[0]], [b[0], d[0]]], "control identities")
    result = {}
    for k, name in enumerate(("mse", "variance", "bias2")):
        item = dict(a=e[k]/len(grams), b=b[k]/len(grams), d=d[k]/len(grams),
                    d_over_mc_mse=d[k]/e[0], twice_b_over_mc_mse=2*b[k]/e[0],
                    change_over_mc_mse=(t[k]-e[k])/e[0])
        if name != "bias2":
            require(d[k] > 0 and e[k] > 0, "unidentified scale")
            item.update(optimal_coefficient=b[k]/d[k], break_even=2*b[k]/d[k],
                        best_fractional_gain=b[k]*b[k]/d[k]/e[k])
        result[name] = item
    return result


def projection_limits(grams, controls, packed):
    """The first three classes share weights across replicas, the fourth relaxes this."""
    pairs = [normal_matrix(h, controls, [0, 1]) for h in grams]
    minimum_all, coefficients = minimum(combine(pairs))
    by_seed = sum(minimum(combine(pairs[i:i+8]))[0] for i in range(0, len(pairs), 8))
    by_question = sum(minimum(p)[0] for p in pairs)
    per_sample = sum(minimum(normal_matrix(h, controls, [j]))[0] for h in grams for j in (0, 1))/2
    base = sum(pair[0][0] for pair in pairs)
    require(0 <= per_sample <= by_question <= by_seed <= minimum_all <= base, "nested classes")
    values = dict(common=minimum_all, by_seed=by_seed, by_question=by_question,
                  by_question_and_replica=per_sample)
    return dict(controls=controls, best_common_coefficients=coefficients,
                best_gain_over_mc={k: 1-v/base for k, v in values.items()},
                excess_over_packed={k: v/packed-1 for k, v in values.items()},
                # Each certificate is an integer floor, evaluated before display rounding.
                excess_ppm_floor={k: (v-packed)*1_000_000//packed for k, v in values.items()})


def budget(grams, rows, bits):
    method = f"C{bits}"
    baseline = f"MC{bits}"
    mc = [risks(h, "MC")[0] for h in grams]
    current = [risks(h, method)[0] for h in grams]
    packed = [risks(h, baseline)[0] for h in grams]
    j = [risks(h, "J")[0] for h in grams]
    for row in rows:
        n = row["valid_tokens"]
        require(row["payload_bytes"][method] == bits*n//8
                and row["payload_bytes"][baseline] == ((bits*n//18)*18+7)//8, "packing")
    thresholds = [F(bits*r["valid_tokens"]//18-r["valid_tokens"], 2*r["valid_tokens"])
                  for r in rows]
    loss = sub(current, packed)
    by_seed = [sum(loss[i:i+8])/sum(packed[i:i+8]) for i in (0, 8, 16)]
    deleted = [(sum(loss)-sum(loss[i:i+8]))/(sum(packed)-sum(packed[i:i+8])) for i in (0, 8, 16)]
    packet = LABELS.index(f"{method}.0")
    full = LABELS.index("J.0")
    total = combine(grams)
    dist = sum(total[packet+t][packet+t] + total[full+t][full+t] - 2*total[packet+t][full+t]
               for t in (0, 1))/2
    return dict(packed_gain_over_mc=1-sum(packed)/sum(mc),
                expected_packed_gain_range=[min(thresholds), max(thresholds)],
                extra_draws=sum(bits*r["valid_tokens"]//18-r["valid_tokens"] for r in rows),
                packet_wins_over_packed=sum(v < 0 for v in loss), excess=sum(loss)/sum(packed),
                excess_by_seed=by_seed, excess_deleting_seed=deleted, excess_over_j=sum(current)/sum(j)-1,
                packet_minus_j_squared_over_j_mse=dist/sum(j),
                packet_only=projection_limits(grams, [method], sum(packed)),
                packet_with_g=projection_limits(grams, ["G", method], sum(packed)))


def analyze(root):
    rows = calibration(root)
    grams = []
    for row in rows:
        h = [[F(value) for value in vector] for vector in row["gram"]]
        require(len(h) == len(LABELS) and all(len(vector) == len(h) for vector in h)
                and h == [list(col) for col in zip(*h)], "gram shape or symmetry")
        if len(set(row["rewards"])) == 1:
            require(not any(any(vector) for vector in h), "constant-reward violation")
        grams.append(h)
    total = combine(grams)
    per_seed = {}
    for i, seed in enumerate(SEEDS):
        left = grams[:i*8]+grams[(i+1)*8:]
        held = grams[i*8:(i+1)*8]
        beta = control_geometry(left, "G")["variance"]["optimal_coefficient"]
        normal = combine([normal_matrix(g, ["G"], [0, 1]) for g in held])
        a, b = normal[0]
        d = normal[1][1]
        per_seed[str(seed)] = dict(unit_control=control_geometry(held, "G"), beta_from_other_seeds=beta,
                                   held_gain=(2*beta*b-beta*beta*d)/a,
                                   held_decrease=2*beta*b-beta*beta*d)
    return dict(execution_digest=EXECUTION, calibration_seal=SEAL,
                semantic_ids_sha256=digest([q["semantic_id"] for q in rows]),
                groups=len(rows), mixed=sum(len(set(q["rewards"])) > 1 for q in rows),
                correct=sum(sum(q["rewards"]) for q in rows),
                energy=risk_summary(grams), costs=costs_and_mass(root, rows),
                control=control_geometry(grams, "G"),
                scaled_clock_controls={m: control_geometry(grams, m) for m in ("J", "C24", "C32")},
                per_seed=per_seed,
                held_gain=sum(s["held_decrease"] for s in per_seed.values())/risks(total, "MC")[0],
                budgets={bits: budget(grams, rows, bits) for bits in (24, 32)})


def paired_tables(delta):
    """Mass in each pair is split evenly between labels. The ninth atom is neutral."""
    a, b = delta**2, delta
    residual = 1-2*(a+b)

    def expand(groups):
        return [mass/2 for mass in groups for _ in range(2)] + [residual]

    p = expand([b, a, a, b])
    bad = expand([a, b, a, b])
    good = expand([b, a, b, a])
    s = [1, -1, 1, -1, 0, 0, 0, 0, 0]
    for law in (p, bad, good):
        require(sum(law) == 1 and min(law) > 0, "positive distribution")
        require(sum(x*v for x, v in zip(law, s)) == 0, "centering")
        require(sum(x*v*v for x, v in zip(law, s)) == a+b, "MC risk")
    for fixed in (p, s):
        require(sorted(zip(fixed, bad)) == sorted(zip(fixed, good)), "pairwise multisets")
    require(sorted(zip(p, s, bad)) != sorted(zip(p, s, good)), "distinct joint matching")
    return p, bad, good, s


def identity_checks(delta):
    p, bad, good, s = paired_tables(delta)
    a, b = delta**2, delta
    v = a+b
    for q, cross in ((bad, 2*a), (good, v/(1+b-a))):
        require(sum(abs(x-y) for x, y in zip(p, q))/2 == b-a, "TV")
        # Equal-sign and opposite-sign pairs in distinct classes cancel. Within
        # each class only a common winning action can have a nonzero joint mass.
        diagonal = [1/sum(max(x/p[i], y/q[i]) for x, y in zip(p, q))
                    for i in range(len(p))]
        require(sum(x*v_i**2 for x, v_i in zip(diagonal, s)) == cross, "G cross")
    # J has r=1 and the full exponential time law. Check the bad-table
    # moments using independent Laplace transforms and the exact formula.
    x = b-a
    z = (a+a*delta+(1-a)*x/(1+x))/v
    d = (a+b*delta**2+(2-a)*x/(2+x))/v
    require(1-2*delta <= z < 1 and d > z, "mixed control moments")
    c = 2*a/v
    best = c*c + (c-c*z)**2/(d-z*z)
    require(best <= 5*delta**2, "J and G projection")
    return dict(delta=str(delta), tv=str(x), mc=str(v), g_bad=2-2*c, g_good=2-2/(1+x),
                j_bad=1-2*GAMMA*c+GAMMA**2*d, j_good=(1-GAMMA)**2,
                best_bad_gain_g_and_j=best)


def verify_theory():
    """Rational checks of the uniform inequalities in calibration_geometry.md."""
    eps = F(1, 100)
    # exp(0.7) > 2 by its first four Taylor terms. Therefore ln(4096) < 8.4.
    require(sum(F(7, 10)**k/math.factorial(k) for k in range(4)) > 2, "ln 2")
    upper_log = F(42, 5)
    bins = (1 << 24)//151936 - 2
    require(bins == 108 and upper_log/bins < F(8, 100), "clock width")
    require(F(4095, 4096)*(1-upper_log/4095) > F(99, 100), "window mass")
    # Lower bounds uniform in J, C24 and C32 and all 0 < delta <= eps.
    w = F(99, 100)
    rho = F(96, 100)
    u = F(95, 100)
    require(w*rho >= u, "retained multiplier")
    require(rho/2-3*eps/4 >= F(47, 100), "mean loser term")
    require((1-eps**2)*F(47, 100)**2-eps/w > 0, "D minus Z")
    require(u-2*eps >= F(93, 100), "lower cross")
    require((1-eps/w)/(1+eps) >= F(97, 100), "upper cross gap")
    require(4*(1-u)+4/F(93, 100) < 5, "bad projection bound")
    require(GAMMA**2*F(93, 100)-4*GAMMA*eps > F(47, 100), "bad fixed excess")
    require(1-2*GAMMA*u+GAMMA**2 < F(15, 100), "good fixed risk")
    good_gap = u**2*(1-eps)**2*(2-eps)
    bad_gap = F(93, 100)*F(97, 100)
    require((good_gap+bad_gap)/2 > F(13, 10), "average Schur complement")
    require(2*(1-u+2*eps) <= F(1, 5), "bad average residual")
    require(F(8, 5)**2/F(13, 10) < 2, "mixture projection bound")
    lower = (1-3*eps)**2/4-2*eps
    require(lower > F(21, 100), "relative regret")
    checks = [identity_checks(F(1, n)) for n in (100, 1000, 10000, 10**6)]
    return dict(relative_regret_lower_at_one_percent=str(lower), examples=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--write", action="store_true")
    actions.add_argument("--check", action="store_true")
    actions.add_argument("--theory", action="store_true")
    args = parser.parse_args()
    theory = verify_theory()
    if args.theory:
        print(json.dumps(theory, indent=2, default=float, allow_nan=False))
        raise SystemExit(0)
    if args.run is None:
        parser.error("Provide RUN-001 or use --theory for the analytic checks")
    report = json.dumps(analyze(args.run.resolve()), allow_nan=False, default=float, indent=2) + "\n"
    target = Path(__file__).with_suffix(".json")
    if args.write:
        with target.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(report)
    elif args.check:
        require(json.loads(target.read_bytes()) == json.loads(report), "calibration geometry differs")
        print("Calibration geometry verified", sha256(report.encode()).hexdigest())
    else:
        print(report, end="")
