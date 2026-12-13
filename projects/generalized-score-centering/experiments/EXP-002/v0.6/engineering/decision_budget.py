"""EXP-002 v0.6 formal workload, offline only. Run with Python 3.11+.

The code counts one uninterrupted execution of training.py and diagnostics.py.
VJPs are outer backward/grad calls, with unequal cost. The eight-card budget is
an ideal resource envelope. The current formal launcher serializes model runs.
Only archived v0.5 screening D supplies length and mixed-group scenarios.
"""
import argparse
import csv
import hashlib
import json
from math import ceil
from pathlib import Path
import tarfile


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / 'v0.5/logs/screen.tar.gz'
ARCHIVE_SHA256 = '6b6ffcbdcb0cc1618a0bce00bff1f8a71ce4e461f72cf11149af7dbffd11c33f'
SEEDS = 3
GROUP_SIZE = 8
TRAIN_GROUPS = SEEDS * 64 * 8
EVAL_GROUPS = 64
SEGMENTS = 8
LOCAL_SITES = 4
# Local score, numerical, policy, replay, raw conditional, centered residual.
SITE_VJPS = 6


def screening_history(archive, node, model):
    history = []
    for index in range(32):
        path = f'screen/node_{node}/D/group_{index:02d}.json'
        group = json.load(archive.extractfile(path))
        if (group['model'], group['cell'], group['index'], group['batch']) != (model, 'D', index, 8):
            raise ValueError(f'Unexpected screen input {path}')
        lengths = [len(row['tokens']) for row in group['outcomes']]
        if len(lengths) != GROUP_SIZE or min(lengths) < SEGMENTS or max(lengths) > 1024:
            raise ValueError(f'Length assumption failed for {path}')
        history.append((lengths, len(set(group['rewards'])) > 1, group['seconds']))
    return history


def scope(arms, checkpoints, diagnostic, local):
    conditions = SEEDS * len(checkpoints)
    training = TRAIN_GROUPS * GROUP_SIZE
    evaluation = conditions * EVAL_GROUPS * GROUP_SIZE
    replay = conditions * diagnostic * GROUP_SIZE
    return dict(seed_cases=SEEDS, scheduled_batches=SEEDS * 64, arm_steps=SEEDS * 64 * len(arms),
                training=training, evaluation=evaluation, diagnostic_behavior=SEEDS * diagnostic * GROUP_SIZE,
                diagnostic_generated=replay, all_generated=training + evaluation + replay,
                full_sequence_gradients=replay * 2, local_responses=conditions * local * GROUP_SIZE)


def scenario(history, width, counts, arms, timing):
    # Keep within-prompt lengths, ordering and observed reward dependence intact.
    raw_tokens = sum(sum(lengths) for lengths, _, _ in history)
    decode_steps = 0
    mixed_steps = 0
    mixed_batches = 0
    for lengths, mixed, _ in history:
        for start in range(0, GROUP_SIZE, width):
            extent = max(lengths[start:start + width])
            decode_steps += 16 * ceil(extent / 16)
            if mixed:
                mixed_steps += extent
                mixed_batches += 1
    scale = TRAIN_GROUPS // len(history)
    responses = len(history) * GROUP_SIZE
    train_vjps = mixed_batches * scale * len(arms) * SEGMENTS
    sequence_vjps = counts['full_sequence_gradients'] * SEGMENTS
    local_vjps = counts['local_responses'] * LOCAL_SITES * SITE_VJPS
    values = dict(training_valid_tokens=raw_tokens * scale,
                  all_valid_tokens=raw_tokens * counts['all_generated'] / responses,
                  decode_batch_steps=decode_steps * counts['all_generated'] / responses,
                  training_decode_steps=decode_steps * scale,
                  training_learner_batch_steps=mixed_steps * scale * len(arms),
                  training_vjps=train_vjps, sequence_vjps=sequence_vjps, local_vjps=local_vjps,
                  all_vjps=train_vjps + sequence_vjps + local_vjps,
                  sampler_at_historical_batch8_card_hours=sum(s for _, _, s in history)
                  * counts['all_generated'] / (responses * 3600))
    # Keep missing microbatch-specific timings explicit, never substitute a different width.
    values['linear_training_card_hours'] = None
    if all((width, arm) in timing for arm in arms):
        seconds = sum(timing[width, arm] for arm in arms)
        values['linear_training_card_hours'] = mixed_steps * scale * seconds / (1024 * 3600)
    return values


def totals(entries):
    return {key: sum(row[key] for row in entries) if all(row[key] is not None for row in entries) else None
            for key in entries[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--minutes', type=float, default=180, help='available wall time')
    args = parser.parse_args()
    if not 0 < args.minutes < float('inf'):
        parser.error('A finite positive time budget is required')
    seconds = args.minutes * 60
    card_seconds = seconds * 8
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError('Screen archive checksum differs from the audited record')
    with (HERE / 'long_results.csv').open(encoding='utf8') as handle:
        times = list(csv.DictReader(handle))
    layouts = [('Qwen3-0.6B', 'AB', ('shared0', 'A16', 'B16', 'A64', 'B64'), 32, 8),
               ('Qwen3-1.7B', 'A', ('shared0', 'A64'), 16, 4)]
    formal = {}
    scenarios = {2: {}, 4: {}}
    with tarfile.open(ARCHIVE) as archive:
        for node, (model, arms, checkpoints, diagnostic, local) in enumerate(layouts):
            history = screening_history(archive, node, model)
            timing = {(int(row['width']), row['arm']): float(row['seconds'])
                      for row in times if row['model'] == model}
            formal[model] = scope(arms, checkpoints, diagnostic, local)
            for width, results in scenarios.items():
                results[model] = scenario(history, width, formal[model], arms, timing)
    formal['total'] = totals(list(formal.values()))
    for results in scenarios.values():
        total = totals(list(results.values()))
        results['total'] = total
        results['required_rates'] = {
            'valid_tokens_per_second_cluster': total['all_valid_tokens'] / seconds,
            'valid_tokens_per_second_per_card': total['all_valid_tokens'] / card_seconds,
            'train_valid_tokens_per_second_per_card': total['training_valid_tokens'] / card_seconds,
            'decode_batch_steps_per_second_per_card': total['decode_batch_steps'] / card_seconds,
            'learner_batch_steps_per_second_per_card': total['training_learner_batch_steps'] / card_seconds,
            'vjps_per_second_cluster': total['all_vjps'] / seconds,
            'vjps_per_second_per_card': total['all_vjps'] / card_seconds,
            'training_only_speedup_over_linear': (total['linear_training_card_hours'] * 3600 / card_seconds
                                                  if total['linear_training_card_hours'] is not None else None),
        }
    print(json.dumps(dict(cards=8, minutes=args.minutes, planned_formal_counts=formal,
                          historical_D_scenarios=scenarios), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
