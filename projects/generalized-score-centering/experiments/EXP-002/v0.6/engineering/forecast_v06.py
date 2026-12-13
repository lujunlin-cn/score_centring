"""Reproduce wall-time scenarios from the width-two confirmation and NPU smoke traces.

This reads recorded lengths, mixed-group flags and clocks. Formal train/test
questions are never opened. The diagnostic estimates are sensitivity scenarios.
"""
from hashlib import sha256
import json
from statistics import mean
import tarfile

from decision_budget import scope, TRAIN_GROUPS
from recovery_budget import MODELS, LOGS, TIMING_A, TIMING_B, archive, calibration

SNAPSHOT = LOGS / 'g03_confirmation_b.tar.gz'
SHA = 'a4551615ff82980df97c40963b22ac79844353b899daee517b4f938d0071d1f0'


def confirmation(source, node):
    groups = []
    for index in range(32):
        pair = '0_1' if index < 16 else '2_3'
        folder = f'exp002-v06-2x4-run001-g03/node_{node}/reward/pair_{pair}'
        item = json.load(source.extractfile(f'{folder}/group_{index:02d}.json'))
        if (item['model'], item['index'], item['batch']) != (MODELS[node], index, 2):
            raise ValueError('Unexpected confirmation group')
        lengths = [len(response['tokens']) for response in item['outcomes']]
        rewards = [response['reward'] for response in item['outcomes']]
        if len(lengths) != 8 or min(lengths) < 8 or max(lengths) > 1024:
            raise ValueError('Unexpected number or length of responses')
        extents = [max(lengths[i:i+2]) for i in range(0, 8, 2)]
        padded_steps = sum(16 * ((length + 15) // 16) for length in extents)
        groups.append(dict(positions=sum(extents), tokens=sum(lengths), padded_steps=padded_steps,
                           mixed=len(set(rewards)) == 2,
                           elapsed=item['elapsed_s'], witness=bool(item['gradients'])))
    return groups


def estimate(groups, clocks, counts):
    scale = TRAIN_GROUPS / len(groups)
    mixed = [g for g in groups if g['mixed']]
    clean = [g for g in groups if not g['witness']]
    sampling = sum(g['elapsed'] for g in clean) / sum(g['padded_steps'] for g in clean)
    train_positions = scale * sum(g['positions'] for g in mixed)
    all_sampler_steps = scale * sum(g['padded_steps'] for g in groups)
    train_by_arm_h = {arm: train_positions * sum(pair) / 1024 / 3600 for arm, pair in clocks.items()}
    train_h = sum(train_by_arm_h.values())
    # A secondary sensitivity check. Witness clocks include sampling and hand-off overheads.
    witness_h = [g['elapsed'] * train_positions / g['positions'] / 3600 for g in groups if g['witness']]
    sampler_h = all_sampler_steps * sampling / 3600
    # The diagnostic graph is shared only for forward. Each trajectory needs both
    # raw and centered VJPs. For the larger model only the A clock was measured.
    diag_scale = counts['diagnostic_generated'] / (8 * len(groups))
    diag_tokens = diag_scale * sum(g['tokens'] for g in groups)
    diag_positions = diag_scale * sum(g['positions'] for g in groups)
    forward_s, backward_s = clocks.get('B', clocks['A'])
    mean_reverse_s = mean((clocks['A'][1], backward_s))
    diag_fwd_h = diag_positions * forward_s / 1024 / 3600
    sequence_h = 2 * diag_tokens * mean_reverse_s / 1024 / 3600
    # Linear prefix cost. Eight sequential segment ends sum to 4.5 T.
    # Four stratified positions, each with six VJPs, cost about 12 T.
    local_share = counts['local_responses'] / counts['diagnostic_generated']
    local_h = diag_tokens * local_share * (12 / 4.5) * mean_reverse_s / 1024 / 3600
    return dict(train_by_arm_h=train_by_arm_h, witness_extrapolations_h=witness_h,
                mixed_groups=len(mixed), positions_per_arm=train_positions,
                train_h=train_h, sampler_h=sampler_h, diagnostic_forward_h=diag_fwd_h,
                diagnostic_sequence_reverse_h=sequence_h, diagnostic_local_reverse_h=local_h,
                diagnostics_h=diag_fwd_h + sequence_h + local_h)


def main():
    if sha256(SNAPSHOT.read_bytes()).hexdigest() != SHA:
        raise ValueError('Snapshot B hash changed')
    plans = [('AB', ('shared0', 'A16', 'B16', 'A64', 'B64'), 32, 8),
             ('A', ('shared0', 'A64'), 16, 4)]
    models = {}
    with tarfile.open(SNAPSHOT) as source, archive(TIMING_A) as a, archive(TIMING_B) as b:
        for node, plan in enumerate(plans):
            clocks = {arm: calibration(a if arm == 'A' else b, node, arm)[:2] for arm in plan[0]}
            models[MODELS[node]] = estimate(confirmation(source, node), clocks, scope(*plan))
    totals = {key: sum(row[key] for row in models.values()) for key in ('train_h', 'sampler_h', 'diagnostics_h')}
    core_h = totals['train_h'] + totals['diagnostics_h']
    scenarios = []
    for effective_learners in (1, 3, 4, 5, 8):
        for factor in (1, 2, 4):
            scenarios.append(dict(effective_learners=effective_learners, per_learner_speedup=factor,
                                  core_days=core_h / (24 * effective_learners * factor)))
    print(json.dumps(dict(snapshot_sha256=SHA, models=models, hours=totals, core_h=core_h,
                          effective_speedup_for_72h=core_h / 72, scenarios=scenarios), indent=2))


if __name__ == '__main__':
    main()
