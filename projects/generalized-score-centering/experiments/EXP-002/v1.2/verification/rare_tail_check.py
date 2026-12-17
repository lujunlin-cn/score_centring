"""Finite checks for rare_tail_bounds.md. Python 3.11, standard library only.

Run: python -B rare_tail_check.py
Optional --save writes a new JSON sidecar, refusing to overwrite an old one.
The only floating results are the Poisson root and illustration curves.
"""
from argparse import ArgumentParser
from fractions import Fraction as F
from itertools import combinations, product
from math import comb, ceil, exp, fsum, sqrt
from pathlib import Path
import json


def binomial(n, p):
    return [comb(n, t) * p**t * (1-p)**(n-t) for t in range(n+1)]


def posterior_checks():
    """Use conditional mask counts rather than any continuous-time code."""
    masks = 0
    searches = 0
    for d, a in product((8, 12, 16), (F(1, 8), F(1, 2), F(9, 10), F(1))):
        h = d//2
        low = binomial(h, a)
        up = [F(0)] + binomial(h-1, a)
        for theta in (F(0), F(1, 3), F(-3, 4), F(99, 100)):
            w = 1-theta**2
            info = F(0)
            mass = F(0)
            bad = F(0)
            bad_sign = F(0)
            for i, j in product(range(h+1), repeat=2):
                pos = (1+theta)/2 * up[i] * low[j]
                neg = (1-theta)/2 * up[j] * low[i]
                prob = pos+neg
                if not prob:
                    continue
                masks += 1
                mass += prob
                posterior = (pos-neg)/prob
                z = F(i-j, i+j)
                assert posterior == (theta+z)/(1+theta*z)
                info += prob * (posterior-theta)**2 / w
                if min(i, j) < d//4:
                    bad += prob
                    bad_sign += pos-neg
                else:
                    assert 1-posterior**2 <= 2*w
                    searches += search_check(d, i, j, posterior, w)
            bound = ((1-(1-a)**d)/a-1)/(d-1)
            assert mass == 1 and bad_sign == theta*bad
            assert info <= bound <= (1/a-1)/(d-1)
            if theta == 0:
                assert info == bound
            assert bad <= 12*(1-a)**2
    return {"posterior_masks": masks, "named_search_paths": searches}


def search_check(d, i, j, posterior, w):
    """Enumerate each count pair. Rank by largest posterior mass to minimize cost."""
    u, v = (1+posterior)/2, (1-posterior)/2
    s = 0
    for a, b in product(range(i+1), range(j+1)):
        if not a+b:
            continue
        rem_u = u*(i-a)/i
        rem_v = v*(j-b)/j
        rem = rem_u+rem_v
        gain = 1-posterior**2
        if rem:
            gain -= 4*rem_u*rem_v/rem
        # Cost of an all-miss plan until first success = expected ordinal,
        # capped by the number of named probes on the plan.
        ranked = sorted([u/i]*a + [v/j]*b, reverse=True)
        cost = rem*(a+b) + sum((k+1)*mass for k, mass in enumerate(ranked))
        assert cost >= F(min(a+b, d//4), 2)
        assert 0 <= gain <= 16*w*cost/d
        assert gain <= min(F(4*(a+b), d), F(1))*(1-posterior**2)
        s += 1
    return s


def no_hit_checks():
    """Exact two-pool Hellinger-type affinity and optimal all-miss query placement."""
    ncase = 0
    for m, size, a in product((1, 2, 3), (1, 2, 3), (F(1, 2), F(4, 5), F(1))):
        probs = binomial(size, a)
        # Enumerate the two density ratios under the empty reference model.
        one_sign = {}
        for counts in product(range(size+1), repeat=m):
            mass, value = F(1), F(1)
            for k in counts:
                mass *= probs[k]
                value *= k/(size*a)
            one_sign[value] = one_sign.get(value, F(0)) + mass
        q = (1+(1/a-1)/size)**m
        assert sum(v*w for v, w in one_sign.items()) == 1
        assert sum(v*v*w for v, w in one_sign.items()) == q <= 1+(1/a**m-1)/size
        affinity = F(0)
        for x, y in product(one_sign, repeat=2):
            if x+y:
                affinity += one_sign[x]*one_sign[y]*2*x*y/(x+y)
        assert affinity >= 1/q
        ncase += 1
    return ncase


def projection_checks():
    """Enumerate the hidden signs revealed by repeated visits under a beta prior."""
    count = 0
    for m in range(1, 9):
        for c in (F(1, 4), F(1), F(3), F(12)):
            for r in range(m+1):
                # A fixed set of r revealed independent signs. The posterior
                # mean of W given their sum S is S*(1+c/m)/(r+c).
                law = {0: F(1)}
                for j in range(r):
                    updated = {}
                    for s, prob in law.items():
                        plus = (1+F(s)/(j+c))/2
                        updated[s+1] = updated.get(s+1, F(0)) + plus*prob
                        updated[s-1] = updated.get(s-1, F(0)) + (1-plus)*prob
                    law = updated
                ew2 = (1+c/m)/(1+c)
                ed2 = sum(prob * (s*(1+c/m)/(r+c))**2 for s, prob in law.items())
                assert ew2-ed2 == c*(1+c/m)*(1-F(r,m))/((1+c)*(r+c))
                count += 1
    return count


def rate_checks():
    """Check every rational constant in the finite-rate proof on a grid."""
    count = 0
    for M in (64, 65, 127, 256, 300, 1024, 151904):
        for beta in (F(1), F(1,2), F(1,10), F(1,10000)):
            for g in (beta, 64*beta/M, 8*beta/(F(M,64)+7)):
                for k in {0, M//256, M//512}:
                    for n in (1, 2, 8, 32, 128, 256, 1000, 10**5, 10**9):
                        tau = min(beta, F(M,512*n))
                        lam = n*tau
                        m = ceil(max(tau/g, 16*lam))
                        d = 4*(M//(8*m))
                        assert 8 <= d and d*m <= M//2 and d >= F(M,4*m)
                        assert tau/m <= g and m <= F(M,16)
                        assert lam/m <= F(1,16)
                        U = F(28,10)*lam+F(64*k*m,M)
                        assert U <= F(425,1000)*m
                        V = min(beta/n, F(M,n*n))
                        if k:
                            V = min(V, M*beta*g/k)
                        assert tau**2/(4*(1+U)) >= min(beta**2,V)/65536
                        assert tau**2/(2*U) >= V/65536
                        count += 1
    return count


def phase_threshold():
    def series(t):
        x, val = t, t
        for i in range(2, 40):
            x *= t/i
            val += x/i
        return val

    lo, hi = 0.0, 1.0
    for _ in range(70):
        mid = (lo+hi)/2
        if series(mid) < 1:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def example(n, beta, d, k):
    """Illustration only: binomial N, d positions per sign and m unspecified."""
    pmf = binomial(n, beta)
    p0 = pmf[0]
    assert abs(sum(pmf)-1) < 1e-12
    A = fsum(v/i for i,v in enumerate(pmf) if i)
    if p0 >= A:
        c, value = 0.0, p0
    else:
        lo, hi = 0., sqrt(n)+1
        for _ in range(75):
            mid = (lo+hi)/2
            if fsum(v*(i-mid*mid)/(i+mid)**2 for i,v in enumerate(pmf)) > 0:
                lo = mid
            else:
                hi = mid
        c = (lo+hi)/2
        value = c/(1+c)*fsum(v/(i+c) for i,v in enumerate(pmf))
    C = max(0., p0/(1+(1/p0-1)/d)-2*k/d)
    return {"calls": n, "beta": beta, "D": d, "k": k, "lambda": n*beta, "p0": p0,
            "threshold_A": A, "shrinkage_c": c, "biased_upper_over_beta2": value,
            "biased_lower_4_over_beta2": C, "unbiased_upper_over_beta2": 1/(n*beta),
            "unbiased_lower_4_over_beta2": C/(1-C)}


def masks(size):
    return [frozenset(j for j in range(size) if mask & (1 << j))
            for mask in range(1, 1 << size)]


def response_kernel(tables, channel):
    """Exact transitions on subsets. The empty response is unreachable."""
    pool = masks(len(tables))
    common = {}
    for subset in pool:
        rows = [tables[j] for j in subset]
        same = sum(x[0] for x in zip(*rows) if len(set(x)) == 1)
        if channel == "P":
            common[subset] = same
        elif channel == "J":
            common[subset] = same / sum(max(x) for x in zip(*rows))
        else:
            common[subset] = int(len({row[channel] for row in rows}) == 1)
    result = {}
    for support in pool:
        row = {}
        for event in pool:
            if not event <= support:
                continue
            mass = sum((-1)**(len(s)-len(event))*common[s]
                       for s in pool if event <= s <= support)
            assert mass >= 0
            if mass > 0:
                row[event] = mass
        for j in support:
            assert sum(mass for event,mass in row.items() if j in event) == 1
        result[support] = row
    return result


def row_kernel_direct(tables, support):
    """Partition real exponential clocks by the exact set of agreeing winners.

    For a fixed winner and mass, each possible alternate world requires all
    other clocks to exceed that world's thresholds. Inclusion-exclusion over the
    excluded worlds followed by a single elementary exponential integral gives
    the size of the exact cell.
    """
    outcomes = {}
    for i in range(len(tables[0])):
        for value in set(tables[j][i] for j in support):
            possible = {j for j in support if tables[j][i] == value}
            for survivors in masks(len(tables)):
                if not survivors <= possible:
                    continue
                remaining = sorted(possible - survivors)
                cell = F(0)
                for mask in range(1 << len(remaining)):
                    extra = {j for k,j in enumerate(remaining) if mask & (1 << k)}
                    maxima = sum(max(tables[j][col] for j in survivors | extra)
                                 for col in range(len(tables[0])) if col != i)
                    cell += (-1)**len(extra)*value/(value+maxima)
                if cell > 0:
                    outcomes[survivors] = outcomes.get(survivors, F(0)) + cell
    return outcomes


def bellman_checks():
    from functools import cache
    tables = [tuple(F(p,10) for p in row) for row in
              [(4,3,2,1),(4,1,2,3),(4,2,1,3),(4,2,3,1)]]
    targets = [F(1),F(-1),F(2),F(-2)]
    channels = ("P", "J", 1, 2, 3)
    kernels = {a:response_kernel(tables, a) for a in channels}
    for support in masks(len(tables)):
        assert row_kernel_direct(tables, support) == kernels["J"][support]

    @cache
    def risk(support, budget, allowed, pseudo):
        # Prior weights are one per environment, so the initial value
        # is divided by the number of possible environments at the end.
        mean = sum(pseudo[i] for i in support)/len(support)
        value = sum((pseudo[i]-mean)**2 for i in support)
        if budget:
            for channel in allowed:
                value = min(value, sum(prob*risk(child,budget-1,allowed,pseudo)
                                       for child,prob in kernels[channel][support].items()))
        return value

    cases = 0
    for pair in masks(len(tables)):
        if len(pair) != 2:
            continue
        j, k = pair
        r2 = ((targets[j]-targets[k])/2)**2
        for channel in ("P","J"):
            for n in range(1,5):
                survival = kernels[channel][pair].get(pair, F(0))**n
                bayes = risk(pair,n,(channel,),tuple(targets))/2
                assert bayes == survival*r2
                center = (targets[j]+targets[k])/2
                u = tuple(center + (x-center)/(1-survival) for x in targets)
                dual = risk(pair,n,(channel,),u)/2-sum((u[i]-targets[i])**2 for i in pair)/2
                assert dual == survival*r2/(1-survival)
                cases += 1
    allworld = frozenset(range(len(tables)))
    values = {}
    for name, allowed in (("P", ("P",)), ("J", ("J",)), ("J_and_E", ("J",1,2,3))):
        values[name] = [str(risk(allworld,n,allowed,tuple(targets))/len(tables))
                        for n in range(3)]
    assert F(values["J_and_E"][-1]) == 0
    assert 0 < F(values["J"][-1]) < F(values["P"][-1])
    return {"two_world_primal_dual_identities":cases,
            "clock_response_partitions":len(masks(len(tables))),
            "four_world_uniform_bayes_0_1_2_calls":values}


def reversal_checks():
    beta = F(1, 100)
    vocab = 151936
    output = []
    for bits, n, g in ((24, 3, 4), (32, 9, 16)):
        assert bits*n == 18*g and g*18 % 8 == 0
        intervals = (1 << bits)//vocab - 2
        for epsilon in (F(1, 20), F(4, 5)):
            assert beta*(1+epsilon)/(vocab-32) < (1-beta)/32
            ratio = (1+epsilon)/(1-epsilon)
            upper_log = F(12*7, 10)   # log 2 < 0.7
            assert upper_log/intervals < (ratio-1)/ratio
            assert ratio <= 4096 and upper_log/4095 + F(1,4096) < F(1,400)
            common_j = (1-beta)/(1+beta*epsilon)
            common_g = common_j + beta*(1-epsilon)
            lower = common_j**n
            upper = (common_j + beta*(1-epsilon)/400)**n
            winner = common_g**g
            clock_wins = epsilon == F(1,20)
            assert (upper < winner if clock_wins else lower > winner)
            assert winner < (1-beta*epsilon**2)**g
            # Verification is exact, decimal output is solely for readability.
            output.append({"bits": bits, "clock_rows": n, "winner_rows": g,
                           "epsilon": str(epsilon), "code_low": float(lower),
                           "code_high": float(upper), "public_winners": float(winner),
                           "best_public": "C"+str(bits) if clock_wins else "G18"})
    return output


def support_checks():
    """Compare exact finite priors and oracle posteriors with the hidden-support formulas."""

    def risk_counts(x, beta, n, m):
        M = len(x)
        law = {frozenset(): F(1)}
        for _ in range(n):
            step = {}
            for seen, mass in law.items():
                step[seen] = step.get(seen, F(0)) + (1-beta)*mass
                for i, prob in enumerate(x):
                    new = seen if len(seen) == m else seen | {i}
                    step[new] = step.get(new, F(0)) + beta*prob*mass
            law = step
        assert sum(law.values()) == 1
        total, counts = F(0), {}
        for seen, mass in law.items():
            u = len(seen)
            miss = F(m-u,m*(M-u))
            error = sum((p-(F(1,m) if i in seen else miss))**2 for i,p in enumerate(x))
            envelope = F((M-m)*(m-u),m*m*(M-u))
            correction = 2*F(M-m,m*(M-u))*sum(F(1,m)-x[j] for j in seen)
            assert error == envelope - F(1,m) + sum(p*p for p in x) + correction
            total += mass*error
            counts[u] = counts.get(u, F(0)) + mass
        return total, counts

    def compositions(total, count, cap):
        if count == 1:
            if total <= cap:
                yield (total,)
            return
        for v in range(min(total,cap)+1):
            for rest in compositions(total-v,count-1,cap):
                yield (v, *rest)

    def residual(r, size, k):
        if size <= 1:
            return F(0)
        return F(r*(size-r), size) * F(max(0,size-k-1), size-1)

    def direct_posterior(r, size, k):
        # Disclose any fixed list. Exchangeability removes label choices.
        need = min(size,k)
        unseen = size - need
        if unseen == 0:
            return F(0)
        samples = list(combinations(range(size), r))
        total = F(0)
        for support in samples:
            hit = sum(i >= need for i in support)
            total += F(hit*(unseen-hit), unseen)
        return total/len(samples)

    comparisons = 0
    count_tables = 0
    count_reveals = 0
    for size in range(0, 9):
        for r in range(size+1):
            for k in range(0, size+2):
                assert direct_posterior(r, size, k) == residual(r, size, k)
                count_reveals += 1
    for M in range(2, 7):
        for m in range(1,M):
            prior = (F(1,m),)*m + (F(0),)*(M-m)
            for beta,n in product((F(1,8),F(1,2)),(1,2,3)):
                ref, counts = risk_counts(prior,beta,n,m)
                assert ref == sum(v*F((M-m)*(m-u),m*m*(M-u)) for u,v in counts.items())
                if n*beta <= F(m,2):
                    for q in compositions(2*m,M,2):
                        x = tuple(F(i,2*m) for i in q)
                        risk, _ = risk_counts(x,beta,n,m)
                        assert risk <= ref
                        count_tables += 1
                # Gamma mixture of the conditional binomial. Compute factorial
                # moments by Laplace transform, including every sign in the expansion.
                delta = beta/m
                low = M-m
                probs = [comb(low,b)*sum((-1)**j*comb(low-b,j)/(1+(b+j)*delta)**n
                                         for j in range(low-b+1)) for b in range(low+1)]
                assert min(probs) >= 0 and sum(probs) == 1
                for k in range(0, M):
                    variance = sum(p*q*residual(m-u,m-u+b,k)
                                   for b,p in enumerate(probs) for u,q in counts.items())
                    info = n*beta+F(m*m,M)*((1-delta)**(-n)-1)+F(k*m,M)/(1-delta)**n
                    assert variance >= F(m*(M-m),M)-info
                    assert variance <= ref*m*m
                    comparisons += 1
    return {"capped_simplex_tables": count_tables, "exact_named_posteriors": count_reveals,
            "gamma_mixture_information_bounds": comparisons}


def adaptive_step_checks():
    """Check information gain and reciprocal moments in the stopped process (14)."""
    def variance(size, active):
        return F(active*(size-active), size)

    steps = 0
    reciprocal = 0
    for size in range(2, 10):
        for active in range(1, size):
            before = variance(size, active)
            hit = variance(size-1, active-1)
            miss = variance(size-1, active)
            named_gain = before - (active*hit + (size-active)*miss)/size
            assert named_gain == before/(size-1)
            assert before-hit == F((size-active)**2, size*(size-1)) <= 1
            for beta in (F(1,128), F(1,3), F(3,4)):
                delta = beta/active
                for revealed in (0, 1):
                    pool = size-revealed
                    high = active-revealed
                    low = pool-high
                    # Integrate the Bin(low, exp(-delta*T)) mass against T ~ Exp(1).
                    probs = [comb(low,b)*sum((-1)**j*comb(low-b,j)/(1+(b+j)*delta)
                                             for j in range(low-b+1)) for b in range(low+1)]
                    assert min(probs) >= 0 and sum(probs) == 1
                    after = sum(p*variance(high+b, high) for b,p in enumerate(probs) if high+b)
                    assert variance(pool, high)-after <= high**2*delta/(pool*(1-delta))
                    steps += 1
                    for retention in (F(1,100), F(1,2), F(9,10), F(1)):
                        survived = binomial(low, retention)
                        ratio = sum(p*(pool+1)/(high+b+1) for b,p in enumerate(survived))
                        assert ratio <= 1/retention
                        reciprocal += 1
    return {"winner_clock_steps": steps, "potential_reciprocal_bounds": reciprocal}


def fixed_table_checks():
    """Enumerate P transcripts including exact probabilities under the event A in (15)."""
    epsilon = F(1,13)
    records = 0
    moments = 0
    for m in range(1, 6):
        size = m+1
        signal = [2*i-m for i in range(size)]
        energy = F(sum(v*v for v in signal), size)
        assert sum(signal) == 0
        for beta in (F(1), F(1,64), F(2,5)):
            for n in range(1,5):
                # The latent uniform component is excluded from the event, but
                # observations carry the full marginal probability of each label.
                joint = {}
                for omitted in range(size):
                    law = [beta*(epsilon/size + F(int(j != omitted),m)*(1-epsilon))
                           for j in range(size)] + [1-beta]
                    assert sum(law) == 1
                    active = [j for j in range(size) if j != omitted]
                    if beta < 1:
                        active.append(size)
                    for path in product(active, repeat=n):
                        hits = n-path.count(size)
                        mass = (1-beta)**(n-hits)*(beta*(1-epsilon)/m)**hits/size
                        transcript = tuple((j,law[j]) for j in path)
                        joint.setdefault(transcript, {})[omitted] = mass
                by_count = {}
                for transcript, weights in joint.items():
                    seen = {j for j,_ in transcript if j != size}
                    assert set(weights) == set(range(size))-seen
                    assert len(set(weights.values())) == 1
                    mass = sum(weights.values())
                    posterior = sum(signal[i]*w for i,w in weights.items())/mass
                    key = (sum(j != size for j,_ in transcript), len(seen))
                    weight, moment = by_count.get(key, (F(0), F(0)))
                    by_count[key] = weight+mass, moment+mass*posterior**2
                    records += 1
                assert sum(w for w,_ in by_count.values()) == (1-beta*epsilon)**n
                for (_, u), (weight, moment) in by_count.items():
                    assert moment/(weight*energy) == F(u,m*(size-u)) <= F(u*u,m*m)
                    moments += 1
                assert (1-beta)**(n-1) >= 1-n*beta

    pairs = 0
    for size in range(2,8):
        for m in range(1,size):
            for scores in (range(size), [(-2)**j for j in range(size)]):
                def cross(first, second):
                    total = sum((scores[i]-scores[j])**2 for i in first for j in second)
                    return F(total, 2*len(first)*len(second))

                bound = max(cross(group,group) for group in combinations(range(size),m+1))
                groups = list(combinations(range(size),m))
                for first, second in product(groups, repeat=2):
                    assert cross(first, second) <= 8*bound
                    pairs += 1
    return {"exact_probability_transcripts": records, "omitted_item_moments": moments,
            "uniform_support_pairs": pairs}


def summary():
    return {"scope": "Finite arithmetic checks of rare_tail_bounds.md and synthetic curves.",
            **posterior_checks(), "affinity_cases": no_hit_checks(),
            "beta_projection_cases": projection_checks(), "rate_bound_cases": rate_checks(),
            "poisson_transition_approx": phase_threshold(), "finite_world": bellman_checks(),
            "same_payload_reversal": reversal_checks(),
            "capped_support": support_checks(),
            "adaptive_step": adaptive_step_checks(), "fixed_table": fixed_table_checks(),
            "examples": [example(n, 0.01, 1024, 0) for n in (1, 16, 64, 100, 256)]}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    result = json.dumps(summary(), indent=2, allow_nan=False) + "\n"
    if args.save:
        with Path(__file__).with_suffix(".json").open("x", encoding="utf-8", newline="\n") as out:
            out.write(result)
    print(result, end="")
