"""Precision planning conditional on observed full-parameter prompt clusters."""
from math import ceil, isfinite
from statistics import mean, stdev


def precision(groups, half_width=0.05):
    """Delta-method cluster influence SD for the ratio of mean RC to mean F."""
    numerators = [mean(r['reward'] * r['cross_energy_ht'] for r in group) for group in groups]
    denominators = [mean(r['full_energy'] for r in group) for group in groups]
    avg = mean(denominators)
    if len(groups) < 2 or not isfinite(avg) or avg <= 0:
        return dict(estimable=False, reason='insufficient_groups_or_energy')
    delta = mean(numerators) / avg
    dispersion = stdev((u - delta*w) / avg for u, w in zip(numerators, denominators, strict=True))
    if not isfinite(dispersion) or dispersion <= 0:
        return dict(estimable=False, reason='no_observed_dispersion', delta=delta)
    return dict(estimable=True, delta=delta, cluster_sd=dispersion, target_half_width=half_width,
                groups_for_precision=ceil((1.96 * dispersion/half_width)**2))


def sensitivity(groups):
    """Report deletion diagnostics. Within-bin uncertainty needs replicated positions."""
    base = precision(groups)
    leave_one_out = [precision(groups[:i]+groups[i+1:]) for i in range(len(groups))]
    # Each segment's contribution to the ratio is additive. Deleting a segment
    # is a stress test of leverage, never an estimate of the full HT sampling error.
    energy = sum(row['full_energy'] for group in groups for row in group)
    contributions = []
    if energy > 0:
        for slot in range(4):
            contribution = sum(row['reward'] * point['local_energy'] * point['ht_weight']
                               for group in groups for row in group
                               for point in row['positions'][slot:slot+1])
            contributions.append(-contribution / energy)
    return dict(primary=base, leave_one_group_out=leave_one_out,
                ht_stratum_terms=contributions, within_stratum_variance='unidentified_one_position')
