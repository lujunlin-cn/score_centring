"""P1 identification and P2 decomposition."""
from .exact import (
    Q, add, covariance, dot, eye, matvec, norm2, rank, scale, solve, sub,
    transpose, vector, vector_moments, vector_mean,
)


def p1(e):
    basis = eye(3)
    p = vector("1/2", "1/3", "1/6")
    q = vector("1/5", "3/10", "1/2")
    raw = tuple(sub(unit, p) for unit in basis)
    e.equal("trainer_probability_sum", sum(p), 1)
    for name, weights, rewards, expected_kernel in (
        ("full", q, basis, ()),
        ("missing", vector("2/5", "3/5", 0), basis, (basis[2],)),
        ("restricted", q, tuple(tuple(r - q[w] for r in row) for w, row in enumerate(basis)),
         (vector(1, 1, 1),)),
    ):
        e.equal(name + ".probability_sum", sum(weights), 1)
        with_support = tuple(i for i, weight in enumerate(weights) if weight)
        drift = vector_mean(weights, raw)
        centered = tuple(sub(s, drift) for s in raw)
        target = tuple(sub(unit, weights) for unit in basis)
        e.equal(name + ".sampler_score_mean", drift, sub(weights, p))
        e.equal(name + ".centered_score", centered, target)
        coefficients = tuple(tuple(w * r for w, r in zip(weights, row, strict=True)) for row in rewards)
        rhs = tuple(tuple(covariance(weights, reward, s) for s in transpose(raw)) for reward in rewards)
        solved = tuple(solve(coefficients, column) for column in transpose(rhs))
        t = transpose(tuple(solution for solution, _ in solved))
        kernel = solved[0][1]
        detail = dict(probabilities=weights, coefficients=coefficients, rhs=rhs,
                      solution=t, kernel=kernel, rewards=[])
        e.details[name] = detail
        e.equal(name + ".rank", rank(coefficients), 3 - len(expected_kernel))
        e.equal(name + ".kernel", kernel, expected_kernel)
        for coordinate, (solution, coordinate_kernel) in enumerate(solved):
            e.equal(f"{name}.coordinate_{coordinate}.kernel", coordinate_kernel, expected_kernel)
            e.equal(f"{name}.coordinate_{coordinate}.equations", matvec(coefficients, solution),
                    transpose(rhs)[coordinate])
        if name != "restricted":
            e.equal(name + ".support_solution", tuple(t[i] for i in with_support),
                    tuple(target[i] for i in with_support))
        else:
            expected_shift = scale(-1, target[-1])
            e.equal(name + ".all_shifts", tuple(sub(a, b) for a, b in zip(t, target, strict=True)),
                    (expected_shift,) * 3)
            drift_after_shift = vector_mean(weights, t)
            e.equal(name + ".DF1_violation", any(drift_after_shift), True)
            e.equal(name + ".DF1_shift", drift_after_shift, expected_shift)

        for w, reward in enumerate(rewards):
            label = f"{name}.reward_{w + 1}"
            values = tuple(scale(r, s) for r, s in zip(reward, t, strict=True))
            expected_scores = tuple(add(s, expected_shift) for s in target) if name == "restricted" else target
            expected_values = tuple(scale(r, s) for r, s in zip(reward, expected_scores, strict=True))
            if name == "missing":
                expected_values = (*expected_values[:2], vector(0, 0, 0))
            scale_values = tuple(Q(i == w) - (q[w] if name == "restricted" else 0) for i in range(3))
            e.equal(label + ".payoffs", reward, scale_values)
            second = sum(weights[i] * scale_values[i] ** 2 * norm2(expected_scores[i]) for i in with_support)
            expected_mean = scale(weights[w], target[w])
            for i in range(3):
                e.equal(f"{label}.action_{i + 1}.score", raw[i], sub(basis[i], p))
                if weights[i]:
                    e.equal(f"{label}.action_{i + 1}.gradient", values[i], expected_values[i])
            e.equal(label + ".covariance", rhs[w], expected_mean)
            e.equal(label + ".moments", vector_moments(weights, values),
                    (expected_mean, second, second - norm2(expected_mean)))
            detail["rewards"].append(dict(
                basis_reward=w + 1, moments=vector_moments(weights, values),
                trajectories=[dict(action=i + 1, probability=weights[i], score=raw[i],
                                   centered_score=centered[i], reward=reward[i], gradient=values[i])
                              for i in range(3)],
            ))


def p2(e):
    p = vector("1/2", "3/10", "1/5")
    s1 = vector(1, 0, "1/2", 0)
    s2 = vector(0, 1, 0, "1/2")
    scores = (s1, s2, scale(-1 / p[2], add(scale(p[0], s1), scale(p[1], s2))))
    dimension = len(s1)
    zero = vector(0, 0, 0, 0)
    e.equal("A.s3", scores[2], vector("-5/2", "-3/2", "-5/4", "-3/4"))
    e.equal("A.p_transpose_S", matvec(transpose(scores), p), zero)
    e.equal("A.rank_S", rank(scores), 2)
    _, relationships = solve(transpose(scores), (0,) * dimension)
    e.equal("A.action_relation_basis", relationships, (scale(1 / p[-1], p),))

    # Build T -> p^T T and B -> BS as actual operators on flattened arrays.
    action_basis = eye(len(p) * dimension)
    parameter_basis = eye(dimension * dimension)
    constraint = tuple(tuple(p[i // dimension] if i % dimension == j else Q(0)
                             for i in range(len(action_basis))) for j in range(dimension))
    bs_operator = tuple(tuple(s[k % dimension] if k // dimension == j else Q(0)
                              for k in range(len(parameter_basis)))
                        for s in scores for j in range(dimension))
    _, k_basis = solve(constraint, zero)
    _, b_kernel = solve(bs_operator, (0,) * len(action_basis))
    e.equal("A.dim_K", len(k_basis), 8)
    e.equal("A.dim_image_BS", rank(bs_operator), 8)
    e.equal("A.dim_K0", len(b_kernel), 8)
    e.equal("A.rank_kernel_basis", rank(b_kernel), 8)
    for i, kernel_vector in enumerate(b_kernel):
        e.equal(f"A.kernel_{i}.mapped", matvec(bs_operator, kernel_vector), (0,) * len(action_basis))

    p_components = transpose(tuple(tuple(x * y for x in p for y in unit) for unit in eye(dimension)))
    combined = tuple((*bs, *pc) for bs, pc in zip(bs_operator, p_components, strict=True))
    decompositions = []
    e.details["A"] = dict(scores=scores, p=p, K_basis=k_basis, B_kernel=b_kernel,
                          decompositions=decompositions)
    pp = dot(p, p)
    for i, target in enumerate(action_basis):
        t = matvec(constraint, target)
        lambda_ref = scale(1 / pp, t)
        solution, kernel = solve(combined, target)
        matrix, direction = solution[:-dimension], solution[-dimension:]
        image = matvec(bs_operator, matrix)
        e.equal(f"A.basis_{i}.lambda", direction, lambda_ref)
        e.equal(f"A.basis_{i}.BS_component", image, sub(target, matvec(p_components, lambda_ref)))
        e.equal(f"A.basis_{i}.BS_weighted_sum", matvec(constraint, image), zero)
        e.equal(f"A.basis_{i}.reconstruction", matvec(combined, solution), target)
        e.equal(f"A.basis_{i}.kernel", kernel, tuple((*k, *zero) for k in b_kernel))
        decompositions.append(dict(T=target, lambda_=direction, BS=image, B=matrix))
    identity = tuple(x for row in eye(dimension) for x in row)
    m = add(identity, b_kernel[0])
    e.equal("A.M_is_nonidentity", m != identity, True)
    e.equal("A.M_minus_I_applied_to_scores", matvec(bs_operator, sub(m, identity)), (0,) * len(action_basis))
    e.equal("A.M_preserves_score_component", matvec(bs_operator, m), matvec(bs_operator, identity))
    e.details["A"]["M"] = m

    p = vector("1/2", "1/4", "1/4")
    score = vector(1, -2, 0)
    target = vector(0, 1, -1)
    image_operator = transpose((score,))
    with_direction = transpose((score, p))
    e.equal("B.p_transpose_S", dot(p, score), 0)
    e.equal("B.rank_S", rank(image_operator), 1)
    _, restricted_k = solve((p,), (0,))
    _, restricted_kernel = solve(image_operator, (0, 0, 0))
    e.equal("B.dim_K", len(restricted_k), 2)
    e.equal("B.dim_K0", len(restricted_kernel), 0)
    e.equal("B.target_weighted_sum", dot(p, target), 0)
    e.equal("B.rank_image_with_target", rank(transpose((score, target))), 2)
    e.equal("B.rank_with_p", rank(with_direction), 2)
    e.equal("B.rank_with_p_and_target", rank(transpose((score, p, target))), 3)
    e.details["B"] = dict(scores=score, p=p, T=target, K_basis=restricted_k,
                          B_kernel=restricted_kernel)
