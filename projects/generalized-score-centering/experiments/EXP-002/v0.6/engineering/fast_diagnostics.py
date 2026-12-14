"""Exact reuse of repeated conditional VJPs on the same causal graph.

For an engineering comparison, import local_point and distributions inside
diagnostics.measure_part and heldout_gram inside diagnostics.condition. The
reviewed module keeps the publication and the sequence VJP reductions.
"""
import math
from types import SimpleNamespace

import torch

from diagnostics import distributions as reference_distributions, inner
from graph_sampling import _bind


def distributions(initial, model, prefix, ids, q, outputs, sites, shared):
    """Accelerate p0 with the validated decoder. Keep the independent replay eager."""
    if prefix.shape[0] != 2 or any(p.requires_grad for p in initial.parameters()):
        raise ValueError('Expected frozen width-two diagnostic reference')

    with _bind(initial, 2).activate() as decoder:
        def snapshot(**kwargs):
            result = decoder(**kwargs)
            # Decoder reuses its output storage. FP64 metrics consume eight
            # independent logits after the final graph call in each chunk.
            return SimpleNamespace(logits=result.logits.clone(), past_key_values=result.past_key_values)

        return reference_distributions(snapshot, model, prefix, ids, q, outputs, sites, shared)


def local_point(logits, q, p0, p, params, step, weight, scalar, repeat):
    """Compute the six original VJP statistics with exact direction checks.

    A zero cotangent has zero image under the current Jacobian transpose.
    Identical cotangents share an energy only within this position and graph.
    The score VJP is always evaluated, including at a shared checkpoint.
    """
    def gradient(value):
        return torch.autograd.grad(value, params, retain_graph=True)

    local = gradient(scalar)
    local_energy = inner(local, local)
    del local

    weights, initial, current, observed = (v.detach().cpu().double() for v in (q, p0, p, repeat))
    effective = weights / weights.sum()
    initial = initial / initial.sum()
    current = current / current.sum()
    observed = observed / observed.sum()
    numerical = effective - initial
    drift = initial - current
    noise = observed - current
    raw = effective - current
    residual = effective - weights

    def pullback(direction):
        return gradient((logits * direction.to(logits)).sum())

    # Match the original FP64 normalization. Never use the probability gate
    # tolerance here: even a one-ULP nonzero direction retains its true VJP.
    same_initial = torch.equal(effective, initial)
    same_policy = torch.equal(initial, current)
    first = None if same_initial else pullback(numerical)
    second = None if same_policy else pullback(drift)
    n2 = 0. if same_initial else inner(first, first)
    d2 = 0. if same_policy else inner(second, second)
    product = 0. if same_initial or same_policy else inner(first, second)
    del first, second

    def energy(direction):
        if not torch.count_nonzero(direction):
            return 0.
        if torch.equal(direction, numerical):
            return n2
        if torch.equal(direction, drift):
            return d2
        vector = pullback(direction)
        return inner(vector, vector)

    repeat_norm = math.sqrt(energy(noise))
    raw_norm = math.sqrt(energy(raw))
    centered_norm = math.sqrt(energy(residual))
    return dict(position=step, ht_weight=weight, local_energy=local_energy,
                replay_logit_norm=noise.to(logits).norm().item(), replay_parameter_norm=repeat_norm,
                weight_sum=weights.sum().item(), raw_logit_norm=raw.norm().item(),
                centered_logit_norm=residual.norm().item(),
                numerical_logit_norm=numerical.to(logits).norm().item(),
                policy_logit_norm=drift.to(logits).norm().item(),
                numerical_parameter_energy=n2, policy_parameter_energy=d2, parameter_inner=product,
                numerical_parameter_norm=math.sqrt(n2), policy_parameter_norm=math.sqrt(d2),
                decomposition_norm=math.sqrt(max(0., n2+d2+2*product)),
                raw_conditional_norm=raw_norm, centered_residual_norm=centered_norm)


def heldout_gram(gradient_sums):
    """Use one FP32 dot per tensor for each unordered pair of full gradients."""
    size = len(gradient_sums)
    gram = [[0.] * size for _ in range(size)]
    for i, first in enumerate(gradient_sums):
        for j in range(i, size):
            gram[i][j] = gram[j][i] = inner(first, gradient_sums[j])
    return gram
