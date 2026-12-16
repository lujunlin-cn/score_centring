"""Independent continuous-race quadrature and optional sealed A32 Gram audit.

Python 3.11 and NumPy. With no arguments, check the synthetic examples.
Pass a RUN-001 path to additionally check the 24 calibration groups.
"""

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import numpy as np


GAMMA = 0.7378079135542791
SEAL = "8a5aa47774aeee63d0bf58959c45901c486a06d2781dc391c8e62d6065118327"


def close(x, y):
    np.testing.assert_allclose(x, y, atol=1e-10, rtol=5e-10)


def law(denominator):
    b = Fraction(1, denominator)
    a = b*b
    neutral = 1 - 2*(a+b)
    s = [1, -1, 1, -1, 0, 0, 0, 0, 0]
    p = [b/2, b/2, a/2, a/2, a/2, a/2, b/2, b/2, neutral]
    bad = [a/2, a/2, b/2, b/2, a/2, a/2, b/2, b/2, neutral]
    good = [b/2, b/2, a/2, a/2, b/2, b/2, a/2, a/2, neutral]
    assert sorted(zip(s, bad)) == sorted(zip(s, good))
    assert sorted(zip(p, bad)) == sorted(zip(p, good))
    assert sorted(zip(p, s, bad)) != sorted(zip(p, s, good))
    for q in (p, bad, good):
        assert min(q) > 0 and sum(q) == 1
        assert sum(qi*si for qi, si in zip(q, s)) == 0
        assert sum(qi*si**2 for qi, si in zip(q, s)) == a+b
    return np.array([p, bad, good, s], dtype=float)


def laplace(z, bits):
    """Integrals of t^k exp(-(1+z)t) over the active time window, k=0,1,2."""
    rate = 1 + np.asarray(z)
    if bits is None:
        return 1/rate, 1/rate**2, 2/rate**3
    lo = math.log(4096)/4095
    hi = 4096*lo
    left, right = np.exp(-rate*lo), np.exp(-rate*hi)
    p0 = (left-right)/rate
    p1 = (lo*left-hi*right+p0)/rate
    return p0, p1, (lo**2*left-hi**2*right+2*p1)/rate


def cross_given_winner(p, s, ratios, i, r, bits, nodes, weights):
    """Integrate over Y's arrival y divided by the q winning time T.

    Given X=i, the p arrival of i is fixed at ratios[i]. For the others,
    it is ratios[k] + Exp(1)/(T*p[k]). Y has an atom at i's arrival and
    a continuous density below it. Integrate both, retaining the dependence
    between Y and every loser term of H.
    """
    stop = ratios[i]
    mark = min(1, r/stop)*s[i]
    hazard = p @ np.maximum(stop-ratios, 0)
    t0, t1, _ = laplace(hazard, bits)
    slope = (p*s) @ np.maximum(r-np.maximum(stop, ratios), 0)
    result = s[i]*(mark*t0+slope*t1)
    cuts = sorted({y for y in (*ratios, r) if y <= stop})
    for left, right in zip(cuts, cuts[1:]):
        if left < min(ratios):
            continue
        # Log coordinates keep integrals well resolved over [delta,1/delta].
        width = math.log(right/left)
        y = left*np.exp(width*nodes)
        active = ratios <= left
        hazard = np.maximum(y[:, None]-ratios, 0) @ p
        _, t1, t2 = laplace(hazard, bits)
        slope = np.maximum(r-np.maximum(y[:, None], ratios), 0) @ (p*s)
        density = (mark*t1 + slope*t2) * (p[active] @ s[active])
        if right <= r:
            density += t1 * (p[active] @ s[active]**2)
        result += width * (weights @ (y*density))
    return result


def moments(p, q, s, bits, degree):
    """Sum over X, integrate over log dither and Y, and transform T exactly."""
    z, weights = np.polynomial.legendre.leggauss(degree)
    nodes, weights = (1+z)/2, weights/2
    ratios = q/p
    cross, loss, variance = 0., 0., 0.
    mass, time1, time2 = laplace(0., bits)
    rules = [(1., 1.)]
    if bits:
        width = math.log(4096)/((1 << bits)//151936-2)
        rules = zip(np.exp(-width*nodes), weights)
    for r, weight in rules:
        h = np.maximum(r*p-q, 0)
        slope = h @ s
        mark = np.minimum(1, r/ratios)*s
        loss += weight * ((q*s) @ (mass*mark+time1*slope))
        variance += weight * (q @ (mass*mark**2+2*mark*time1*slope+time2*slope**2)
                              + ((1-q)*s**2) @ (mass-laplace(h, bits)[0]))
        cross += weight * sum(q[i]*cross_given_winner(p, s, ratios, i, r, bits, nodes, weights)
                              for i in range(len(q)))
    # P(Y=X | X=i) from the integrated survival at i. Cross-pair signs cancel.
    survival = 1/(1 + np.maximum(ratios[:, None]-ratios, 0) @ p)
    same = (q*s**2) @ survival
    return np.array([same, loss, cross, variance])/(q @ s**2)


def claimed(delta, bits):
    """Analytic (c, ell, z, d) from the manuscript, with 48-point dither rule."""
    a, b = delta**2, delta
    v, t = a+b, b-a
    w = laplace(0, bits)[0]
    rho = rho2 = 1.
    factors, weights = np.ones(1), np.ones(1)
    if bits:
        h = math.log(4096)/((1 << bits)//151936-2)
        rho, rho2 = -math.expm1(-h)/h, -math.expm1(-2*h)/(2*h)
        z, u = np.polynomial.legendre.leggauss(48)
        factors, weights = np.exp(-h*(z+1)/2), u/2
    x = factors*b-a
    bad_z = w*a+b*rho*delta*laplace(1/delta-1, bits)[0]
    bad_z += (1-a)*(weights @ (w-laplace(x, bits)[0]))
    bad_d = w*(a+b*rho2*delta**2)+(2-a)*(weights @ (w-laplace(x/2, bits)[0]))
    return np.array([[2*a/v, w*a*(1+rho)/v, bad_z/v, bad_d/v],
                     [1/(1+t), w*rho, rho*laplace(t, bits)[0], w*rho2]])


def worst_regret(rows):
    """Solve the two-environment game by an equal-regret prior weight."""
    hessians = np.array([[[1., z], [z, d]] for _, _, z, d in rows])
    rhs = rows[:, :2]
    assert np.linalg.eigvalsh(hessians).min() > 0
    oracle = np.stack([np.linalg.solve(q, b) for q, b in zip(hessians, rhs)])
    minima = 1-(oracle*rhs).sum(axis=1)
    left, right = 0., 1.
    for _ in range(60):
        mid = (left+right)/2
        prior = np.array([mid, 1-mid])
        coeff = np.linalg.solve(np.einsum("i,ijk->jk", prior, hessians), prior @ rhs)
        diff = coeff-oracle
        regrets = np.einsum("ij,ijk,ik->i", diff, hessians, diff)
        if regrets[0] > regrets[1]:
            left = mid
        else:
            right = mid
    close(regrets[0], regrets[1])
    return minima, max(regrets)


def check_races():
    error = 0.
    for denominator in (100, 1000, 10000):
        p, bad, good, s = law(denominator)
        delta = 1/denominator
        for bits in (None, 24, 32):
            expected = claimed(delta, bits)
            for degree in (24, 48):
                actual = np.array([moments(p, q, s, bits, degree) for q in (bad, good)])
                close(actual, expected)
                error = max(error, np.max(np.abs(actual-expected)))
            optima, regret = worst_regret(actual)
            fixed = 1-2*GAMMA*actual[:, 1]+GAMMA**2*actual[:, 3]
            assert fixed[0] > 1.47 and fixed[1] < .15
            assert optima[0] >= 1-5*delta**2 and optima[1] <= 2*delta
            assert (1-3*delta)**2/4-2*delta < regret < .25+delta
            print(f"delta={delta:g} {bits or 'J'} fixed={fixed} oracle={optima} regret={regret:.9f}")
    print(f"Maximum absolute moment discrepancy {error:.3g}")


def sealed(path, pin):
    obj = json.loads(path.read_bytes())
    data = obj["data"]
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    assert hashlib.sha256(raw.encode()).hexdigest() == pin == obj["sha256"]
    return data


def group_vectors(root, report):
    barrier = root/"barriers"/"calibration"
    rows = []
    for seed, member in zip(sorted(report["per_seed"]), sealed(barrier/"complete.json", SEAL), strict=True):
        folder = root/"seeds"/seed
        proof = sealed(barrier/f"{seed}.json", member)
        hashes = sealed(folder/"calibration.json", proof["sha256"])["rows"]
        assert len(hashes) == 8
        for i, pin in enumerate(hashes):
            row = sealed(folder/"cal"/f"row_{i:03d}.json", pin)
            assert (row["seed"], row["phase"], row["index"]) == (int(seed), "cal", i)
            assert row["execution"] == report["execution_digest"]
            assert not row["smoke_coefficients"]
            rows.append(row)
    assert len(rows) == report["groups"] == 24
    labels = rows[0]["labels"]
    assert all(r["labels"] == labels for r in rows)
    grams = np.array([r["gram"] for r in rows])
    mixed = np.array([len(set(r["rewards"])) > 1 for r in rows])
    assert mixed.sum() == report["mixed"] and not grams[~mixed].any()
    assert sum(sum(r["rewards"]) for r in rows) == report["correct"]
    # Recover row vectors in independent 18-dimensional coordinate systems.
    # Full rank in mixed groups is unnecessary, as TOP32 may have zero error.
    eigen, basis = np.linalg.eigh(grams)
    assert np.min(eigen) >= -1e-12*np.max(eigen)
    factors = basis*np.sqrt(np.maximum(0, eigen))[:, None, :]
    close(np.linalg.norm(factors @ factors.transpose(0, 2, 1)-grams)/np.linalg.norm(grams), 0)
    vectors = {}
    for method in report["energy"]:
        if method == "L0":
            close(grams[:, 0, 0].mean(), report["energy"][method]["reference_energy"])
            continue
        prefix = "MC" if method == "P" else method
        indices = [labels.index(f"{prefix}.{j}") for j in ((0, 0) if method == "TOP32" else (0, 1))]
        vectors[method] = factors[:, indices]
    return vectors


def fit(y, predictors):
    X = np.column_stack([x.ravel() for x in predictors])
    beta = np.linalg.lstsq(X, y.ravel(), rcond=None)[0]
    residual = y.ravel()-X @ beta
    return beta, residual @ residual


def check_grams(root):
    report = json.loads(Path(__file__).with_name("calibration_geometry.json").read_bytes())
    errors = group_vectors(root, report)
    mc = errors["MC"]
    control = mc-errors["G"]
    for method, v in errors.items():
        stats = report["energy"][method]
        close(np.sum(v*v, axis=-1).mean(), stats["mse"])
        close(np.sum(v[:, 0]*v[:, 1], axis=-1).mean(), stats["bias2"])
        close(np.sum((v[:, 1]-v[:, 0])**2, axis=-1).mean()/2, stats["variance"])
    for method in ("G", "J", "C24", "C32"):
        stats = report["control"] if method == "G" else report["scaled_clock_controls"][method]
        h = mc-errors[method]
        for key, y, x in (("mse", mc, h), ("variance", np.diff(mc, axis=1), np.diff(h, axis=1))):
            beta, residual = fit(y, [x])
            close(beta[0], stats[key]["optimal_coefficient"])
            close(1-residual/np.sum(y*y), stats[key]["best_fractional_gain"])
    held = 0.
    for i, item in enumerate(report["per_seed"].values()):
        mask = np.arange(24)//8 == i
        beta, _ = fit(np.diff(mc[~mask], axis=1), [np.diff(control[~mask], axis=1)])
        close(beta[0], item["beta_from_other_seeds"])
        residual = np.sum((mc[mask]-beta[0]*control[mask])**2)
        close(1-residual/np.sum(mc[mask]**2), item["held_gain"])
        held += residual
    close(1-held/np.sum(mc**2), report["held_gain"])
    for bits, budget in report["budgets"].items():
        packed = np.sum(errors[f"MC{bits}"]**2)
        packet = errors[f"C{bits}"]
        close(np.sum(packet**2)/packed-1, budget["excess"])
        close(np.sum((packet-errors["J"])**2)/np.sum(errors["J"]**2),
              budget["packet_minus_j_squared_over_j_mse"])
        for kind in ("packet_only", "packet_with_g"):
            claim = budget[kind]
            controls = [mc-errors[m] for m in claim["controls"]]
            for blocks, key in ((1, "common"), (3, "by_seed"), (24, "by_question"),
                                (48, "by_question_and_replica")):
                design = [x.reshape(blocks, -1) for x in (mc, *controls)]
                residual = sum(fit(y, xs)[1] for y, *xs in zip(*design, strict=True))
                excess = residual/packed-1
                close(excess, claim["excess_over_packed"][key])
                assert math.floor(1e6*excess) == claim["excess_ppm_floor"][key]
    print("24 sealed Gram matrices, paired risks, held-seed coefficients and 16 affine minima match")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?")
    args = parser.parse_args()
    check_races()
    if args.run:
        check_grams(args.run)
