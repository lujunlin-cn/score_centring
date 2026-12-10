"""P3 and P4. Exact moments with an independent floating calculation."""
from math import sqrt

from .exact import (
    Q, covariance, mean, norm2, scale, sub, trajectories, vector, vector_mean,
)


def p3(e):
    q = (Q(1, 3),) * 3
    scores = (vector(1, 0), vector(0, 1), vector(-1, -1))
    rewards = vector(2, 1, 0)
    squared = tuple(r * r for r in rewards)
    rs = tuple(scale(r, s) for r, s in zip(rewards, scores, strict=True))
    r2s = tuple(scale(r2, s) for r2, s in zip(squared, scores, strict=True))
    e.equal("probability_sum", sum(q), 1)
    drift = vector_mean(q, scores)
    mu, r2 = mean(q, rewards), mean(q, squared)
    reward_var = r2 - mu * mu
    first, tilted = vector_mean(q, rs), vector_mean(q, r2s)
    c_second = scale(1 / r2, tilted)
    c_var = scale(1 / reward_var, sub(tilted, scale(mu, first)))
    for name, actual, expected in (
        ("sampler_score_mean", drift, vector(0, 0)), ("reward_mean", mu, Q(1)),
        ("reward_second", r2, Q("5/3")), ("reward_variance", reward_var, Q("2/3")),
        ("E_Rs", first, vector("2/3", "1/3")), ("E_R2s", tilted, vector("4/3", "1/3")),
        ("c_second", c_second, vector("4/5", "1/5")), ("c_variance", c_var, vector(1, 0)),
    ):
        e.equal(name, actual, expected)

    results = {}
    e.details.update(c_second=c_second, c_variance=c_var, results=results)
    for name, center, expected, expected_rows in (
        ("second_opt", c_second, (vector("-2/15", "2/15"), Q("8/15"), Q("112/225")),
         (vector("2/5", "-2/5"), vector("-4/5", "4/5"), vector(0, 0))),
        ("variance_opt", c_var, (vector("-1/3", "1/3"), Q("2/3"), Q("4/9")),
         (vector(0, 0), vector(-1, 1), vector(0, 0))),
    ):
        values = tuple(scale(r, sub(s, center)) for r, s in zip(rewards, scores, strict=True))
        results[name] = dict(
            trajectories=[dict(action=i + 1, probability=w, score=s, reward=r, gradient=g)
                          for i, (w, s, r, g) in enumerate(zip(q, scores, rewards, values, strict=True))],
        )
        e.equal(name + ".probabilities", q, (Q(1, 3),) * 3)
        e.equal(name + ".scores", scores, (vector(1, 0), vector(0, 1), vector(-1, -1)))
        e.equal(name + ".rewards", rewards, vector(2, 1, 0))
        e.equal(name + ".gradient", values, expected_rows)
        float_rows = [
            (1.0 / 3, tuple(float(r) * (float(sj) - float(cj)) for sj, cj in zip(s, center, strict=True)))
            for s, r in zip(scores, rewards, strict=True)
        ]
        results[name]["moments"] = e.gradient_moments(name, float_rows, q, values, expected)

    first_second, second_second, var_second = results["second_opt"]["moments"]
    _, _, var_var = results["variance_opt"]["moments"]
    e.equal("variance_gap", var_second - var_var, Q("4/75"))
    e.equal("mean_shift", sub(first_second, first), vector("-4/5", "-1/5"))

    # Compare every coefficient in the two square-completion identities.
    constant = mean(q, map(norm2, rs))
    s_coeff = (constant, scale(-2, tilted), vector(r2, r2))
    v_coeff = (constant - norm2(first), scale(-2, sub(tilted, scale(mu, first))),
               vector(reward_var, reward_var))
    for name, coefficients, minimum_value, curvature, center in (
        ("second_identity", s_coeff, second_second, r2, c_second),
        ("variance_identity", v_coeff, var_var, reward_var, c_var),
    ):
        completed_square = (minimum_value + curvature * norm2(center),
                            scale(-2 * curvature, center), vector(curvature, curvature))
        e.equal(name + ".coefficients", coefficients, completed_square)
        e.details[name] = coefficients

    v = vector(1, -1)
    sub_q = (Q(1, 2), Q(1, 2))
    sub_rewards = vector(1, 0)
    sub_scores = (v, scale(-1, v))
    sub_center = scale(1 / mean(sub_q, sub_rewards), vector_mean(
        sub_q, tuple(scale(r * r, s) for r, s in zip(sub_rewards, sub_scores, strict=True)),
    ))
    sub_values = tuple(scale(r, sub(s, sub_center)) for r, s in zip(sub_rewards, sub_scores, strict=True))
    target = tuple(covariance(sub_q, sub_rewards, x) for x in zip(*sub_scores, strict=True))
    zero = vector(0, 0)
    e.equal("two_action.center", sub_center, v)
    e.equal("two_action.gradients", sub_values, (zero, zero))
    e.equal("two_action.target_covariance", target, scale(Q(1, 2), v))
    sub_expected = (zero, Q(0), Q(0))
    e.details["two_action"] = dict(
        target=target, center=sub_center, moments=sub_expected,
        trajectories=[dict(probability=w, score=s, reward=r, gradient=g)
                      for w, s, r, g in zip(sub_q, sub_scores, sub_rewards, sub_values, strict=True)],
    )
    from .exact import vector_moments

    e.equal("two_action.moments", vector_moments(sub_q, sub_values), sub_expected)


def cross_case(e, q2, score2, reward_squared, references, expected):
    q1 = {-1: Q(1, 2), 1: Q(1, 2)}
    rows = []
    e.details["trajectories"] = rows
    # Represent R and G by their (1, sqrt(2)) coefficients.
    for (a, b), probability in trajectories(q1, q2):
        r2 = Q(reward_squared(a, b))
        reward = vector(0, 1) if r2 == 2 else vector({0: 0, 1: 1, 4: 2}[r2], 0)
        scores = vector(a, score2[b])
        g = scale(sum(scores), reward)
        rows.append(dict(state=(a, b), probability=probability, score=scores,
                         reward=reward, reward_squared=r2, gradient=g))
        e.equal(f"trajectory{(a, b)}", (probability, scores, r2, g), references[a, b])
        e.equal(f"trajectory{(a, b)}.reward_squared_from_R",
                vector(reward[0] ** 2 + 2 * reward[1] ** 2, 2 * reward[0] * reward[1]),
                vector(r2, 0))
    weights = tuple(row["probability"] for row in rows)
    e.equal("probability_sum", sum(weights), 1)
    e.equal("E_x1", mean(weights, (row["score"][0] for row in rows)), 0)
    cross = mean(weights, (row["reward_squared"] * row["score"][0] * row["score"][1] for row in rows))
    local = mean(weights, (row["reward_squared"] * norm2(row["score"]) for row in rows))
    second = mean(weights, (row["reward_squared"] * sum(row["score"]) ** 2 for row in rows))

    by_prefix = {}
    right = Q(0)
    for a in q1:
        group = tuple(row for row in rows if row["state"][0] == a)
        mass = sum(row["probability"] for row in group)
        conditional = tuple(row["probability"] / mass for row in group)
        x2 = tuple(row["score"][1] for row in group)
        r2 = tuple(row["reward_squared"] for row in group)
        cov = covariance(conditional, r2, x2)
        measurable = len(set(r2)) == 1
        right += mass * a * cov
        e.equal(f"prefix{a}.probability", mass, q1[a])
        e.equal(f"prefix{a}.E_x2", mean(conditional, x2), 0)
        e.equal(f"prefix{a}.covariance", cov, expected["covariance"][a])
        e.equal(f"prefix{a}.R2_constant", measurable, expected["measurable"])
        by_prefix[str(a)] = dict(probability=mass, E_x2=mean(conditional, x2),
                                 E_R2=mean(conditional, r2), covariance=cov,
                                 reward_squared_is_constant=measurable)
    first = vector_mean(weights, tuple(row["gradient"] for row in rows))
    variance = sub(vector(second, 0),
                   vector(first[0] ** 2 + 2 * first[1] ** 2, 2 * first[0] * first[1]))
    e.equal("identity.left", cross, expected["cross"])
    e.equal("identity.right", right, expected["cross"])
    e.equal("identity.left_equals_right", cross, right)
    e.equal("second_moment.decomposition", second, local + 2 * cross)
    e.equal("local", local, expected["local"])
    e.equal("mean", first, expected["mean"])
    e.equal("second", second, expected["second"])
    e.equal("variance", variance, expected["variance"])
    float_rows = [
        (float(q1[a]) * float(q2[b]), float(a), float(score2[b]), float(reward_squared(a, b)))
        for a, b in references
    ]
    float_values = [(p, sqrt(r2) * (x1 + x2)) for p, x1, x2, r2 in float_rows]
    float_first = sum(p * g for p, g in float_values)
    for name, actual, exact in (
        ("cross", sum(p * r2 * x1 * x2 for p, x1, x2, r2 in float_rows), cross),
        ("mean", float_first, first[0]), ("second", sum(p * g * g for p, g in float_values), second),
        ("variance", sum(p * (g - float_first) ** 2 for p, g in float_values), variance[0]),
    ):
        e.floating("float." + name, actual, exact)
    e.details.update(prefix=by_prefix, cross_left=cross, cross_right=right, local=local,
                     mean=first, second=second, variance=variance, coefficient_basis=["1", "sqrt(2)"])


def sign_reference(rows):
    return {(a, b): (Q(1, 4), vector(a, b), Q(r2), vector(g, 0)) for a, b, r2, g in rows}


def p4a(e):
    q = {-1: Q(1, 2), 1: Q(1, 2)}
    cross_case(e, q, {-1: -1, 1: 1}, lambda a, b: int(a != b),
               sign_reference(((-1, -1, 0, 0), (-1, 1, 1, 0), (1, -1, 1, 0), (1, 1, 0, 0))),
               dict(covariance={-1: Q(1, 2), 1: Q(-1, 2)}, measurable=False, cross=Q(-1, 2),
                    local=Q(1), mean=vector(0, 0), second=Q(0), variance=vector(0, 0)))


def p4b(e):
    q = {-1: Q(1, 2), 1: Q(1, 2)}
    cross_case(e, q, {-1: -1, 1: 1}, lambda a, b: 4 * int(a == 1),
               sign_reference(((-1, -1, 0, 0), (-1, 1, 0, 0), (1, -1, 4, 0), (1, 1, 4, 4))),
               dict(covariance={-1: Q(0), 1: Q(0)}, measurable=True, cross=Q(0),
                    local=Q(4), mean=vector(1, 0), second=Q(4), variance=vector(3, 0)))


def p4c(e):
    q = {i: Q(1, 3) for i in (1, 2, 3)}
    score = {1: 1, 2: -1, 3: 0}
    squared = {1: 1, 2: 1, 3: 2}
    rows = {
        (a, b): (Q(1, 6), vector(a, x), Q(r2), vector(g0, g1))
        for a, b, x, r2, g0, g1 in (
            (-1, 1, 1, 1, 0, 0), (-1, 2, -1, 1, -2, 0), (-1, 3, 0, 2, 0, -1),
            (1, 1, 1, 1, 2, 0), (1, 2, -1, 1, 0, 0), (1, 3, 0, 2, 0, 1),
        )
    }
    cross_case(e, q, score, lambda a, b: squared[b], rows,
               dict(covariance={-1: Q(0), 1: Q(0)}, measurable=False, cross=Q(0),
                    local=Q(2), mean=vector(0, 0), second=Q(2), variance=vector(2, 0)))
