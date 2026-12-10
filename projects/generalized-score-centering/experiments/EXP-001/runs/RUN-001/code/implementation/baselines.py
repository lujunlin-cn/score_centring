"""P0, P5a and P5b. All polynomials are ordered by ascending power."""
from .exact import Q, mean, minimum, moments, norm2, quadratic, sub, trajectories, vector


def bernoulli_score(p, q):
    raw = {a: Q(a) - p for a in q}
    drift = sum(q[a] * raw[a] for a in q)
    return raw, drift


def baseline(e, q, raw, drift, reward, reference_rows, reference_mean,
             reference_step, reference_variance, reference_optima, contrast):
    rows = []
    e.details["trajectories"] = rows
    for state, probability in trajectories(q, q):
        scores = tuple(raw[a] for a in state)
        centered = tuple(s - drift for s in scores)
        total = sum(centered)
        r = reward(state)
        gradient = (r * total, -total)
        rows.append({
            "state": state, "probability": probability, "score": scores,
            "centered_score": centered, "reward": r, "gradient_polynomial": gradient,
        })
        key = f"trajectory{state}"
        for column, actual in rows[-1].items():
            if column != "state":
                e.equal(f"{key}.{column}", actual, reference_rows[state][column])

    weights = tuple(row["probability"] for row in rows)
    e.equal("probability_sum", sum(weights), 1)
    first = tuple(mean(weights, (r["gradient_polynomial"][i] for r in rows)) for i in range(2))
    e.equal("mean_polynomial", first, reference_mean)
    second = tuple(mean(weights, terms) for terms in zip(*(
        (g0 * g0, 2 * g0 * g1, g1 * g1)
        for g0, g1 in (row["gradient_polynomial"] for row in rows)
    ), strict=True))
    constant, linear = first
    variance = sub(second, (constant ** 2, 2 * constant * linear, linear ** 2))
    step = tuple(mean(weights, terms) for terms in zip(*(
        tuple(norm2(row["centered_score"]) * coefficient
              for coefficient in (row["reward"] ** 2, -2 * row["reward"], 1))
        for row in rows
    ), strict=True))
    e.details.update(mean=first, second_moment=second, variance=variance, local_objective=step)
    e.equal("second_moment_polynomial", second,
            (reference_variance[0] + reference_mean[0] ** 2, *reference_variance[1:]))
    e.equal("variance_polynomial", variance, reference_variance)
    e.equal("local_polynomial", step, reference_step)
    step_opt, full_opt = minimum(step), minimum(variance)
    e.equal("B_step", step_opt, reference_optima[0])
    e.equal("B_full", full_opt, reference_optima[1])
    e.details.update(B_step=step_opt, B_full=full_opt, objective_values={})
    for label, b in (("zero", Q(0)), ("contrast", contrast), ("step_opt", step_opt), ("full_opt", full_opt)):
        values = tuple(g0 + b * g1 for g0, g1 in (row["gradient_polynomial"] for row in rows))
        exact_mean, exact_second, exact_variance = moments(weights, values)
        local = mean(weights, ((row["reward"] - b) ** 2 * norm2(row["centered_score"]) for row in rows))
        for name, value, reference in (
            ("mean", exact_mean, reference_mean[0]),
            ("second", exact_second, quadratic(reference_variance, b) + reference_mean[0] ** 2),
            ("variance", exact_variance, quadratic(reference_variance, b)),
            ("local", local, quadratic(reference_step, b)),
        ):
            e.equal(f"{label}.{name}", value, reference)
        float_weights = tuple(float(q[a]) * float(q[c]) for a, c in (row["state"] for row in rows))
        float_values = tuple(
            (float(reward(state)) - float(b)) * sum(float(raw[a]) - float(drift) for a in state)
            for state, _ in trajectories(q, q)
        )
        float_mean, float_second, _ = moments(float_weights, float_values)
        float_variance = mean(float_weights, ((v - float_mean) ** 2 for v in float_values))
        float_local = mean(float_weights, (
            (float(reward(state)) - float(b)) ** 2 * sum((float(raw[a]) - float(drift)) ** 2 for a in state)
            for state, _ in trajectories(q, q)
        ))
        for name, value, exact in (
            ("mean", float_mean, exact_mean), ("second", float_second, exact_second),
            ("variance", float_variance, exact_variance), ("local", float_local, local),
        ):
            e.floating(f"{label}.float.{name}", value, exact)
        e.details["objective_values"][label] = dict(
            B=b, mean=exact_mean, second=exact_second, variance=exact_variance, local=local,
        )
    at_zero, at_contrast = (e.details["objective_values"][k] for k in ("zero", "contrast"))
    e.equal("contrast.local_decreases", at_contrast["local"] < at_zero["local"], True)
    e.equal("contrast.variance_increases", at_contrast["variance"] > at_zero["variance"], True)


def references(raw, centered, rows):
    return {
        (a, b): dict(probability=Q(p), score=(Q(raw[a]), Q(raw[b])),
                     centered_score=(Q(centered[a]), Q(centered[b])),
                     reward=Q(r), gradient_polynomial=vector(*g))
        for a, b, p, r, g in rows
    }


def p0(e):
    q = {0: Q(1, 2), 1: Q(1, 2)}
    raw, drift = bernoulli_score(Q(7, 10), q)
    e.equal("sampler_score_mean", drift, Q("-0.2"))
    reward = {(0, 0): 0, (0, 1): 10, (1, 0): 10, (1, 1): 2}
    rows = references(("-0.7", "0.3"), ("-0.5", "0.5"), (
        (0, 0, "1/4", 0, (0, 1)), (0, 1, "1/4", 10, (0, 0)),
        (1, 0, "1/4", 10, (0, 0)), (1, 1, "1/4", 2, (2, -1)),
    ))
    baseline(e, q, raw, drift, reward.__getitem__, rows, vector("1/2", 0),
             vector("51/2", "-11/2", "1/2"), vector("3/4", -1, "1/2"),
             vector("11/2", 1), Q("11/2"))
    values = e.details["objective_values"]
    e.equal("protocol.B0.second", values["zero"]["second"], Q(1))
    e.equal("protocol.B0.variance", values["zero"]["variance"], Q("3/4"))
    e.equal("protocol.B0.local", values["zero"]["local"], Q("51/2"))
    e.equal("protocol.B11over2.variance", values["contrast"]["variance"], Q("83/8"))
    e.equal("protocol.B11over2.local", values["contrast"]["local"], Q("83/8"))
    e.equal("protocol.B11over2.second", values["contrast"]["second"], Q("85/8"))


def p5a(e):
    q = {1: Q(1, 2), -1: Q(1, 2)}
    raw = {a: Q(a) for a in q}
    drift = sum(q[a] * raw[a] for a in q)
    e.equal("abstract_score_mean", drift, Q(0))
    rows = references(raw, raw, (
        (1, 1, "1/4", 0, (0, -2)), (1, -1, "1/4", 1, (0, 0)),
        (-1, 1, "1/4", 1, (0, 0)), (-1, -1, "1/4", 0, (0, 2)),
    ))
    baseline(e, q, raw, drift, lambda s: int(s[0] != s[1]), rows, vector(0, 0),
             vector(1, -2, 2), vector(0, 0, 2), vector("1/2", 0), Q("1/2"))


def p5b(e):
    q = {0: Q(3, 10), 1: Q(7, 10)}
    raw, drift = bernoulli_score(Q(3, 10), q)
    e.equal("sampler_score_mean", drift, Q("0.4"))
    rows = references(("-0.3", "0.7"), ("-0.7", "0.3"), (
        (0, 0, "0.09", 0, (0, "1.4")), (0, 1, "0.21", 1, ("-0.4", "0.4")),
        (1, 0, "0.21", 1, ("-0.4", "0.4")), (1, 1, "0.49", 0, (0, "-0.6")),
    ))
    baseline(e, q, raw, drift, lambda s: int(s[0] != s[1]), rows, vector("-21/125", 0),
             vector("0.2436", "-0.4872", "0.42"), vector("0.038976", "-0.1344", "0.42"),
             vector("0.58", "0.16"), Q("0.58"))
    values = e.details["objective_values"]
    e.equal("protocol.minimum_variance", values["full_opt"]["variance"], Q("0.028224"))
    e.equal("protocol.minimum_local", values["step_opt"]["local"], Q("0.102312"))
    e.equal("protocol.variance_at_B_step", values["step_opt"]["variance"], Q("0.102312"))
