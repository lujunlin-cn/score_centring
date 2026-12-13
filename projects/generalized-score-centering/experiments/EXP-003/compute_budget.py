"""Recompute the EXP-002 time window and the provisional EXP-003 budget from archives.

Run with Python 3.11+. Only previously published confirmation and smoke logs
are read. Times are scenario estimates in NPU-hours unless labeled otherwise.
"""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys
import tarfile

ENGINEERING = Path(__file__).resolve().parents[1] / 'EXP-002/v0.6/engineering'
sys.path.insert(0, str(ENGINEERING))
from decision_budget import GROUP_SIZE, SEEDS, TRAIN_GROUPS, scope
from forecast_v06 import SHA, SNAPSHOT, confirmation, estimate
from recovery_budget import MODELS, TIMING_A, TIMING_B, archive, calibration

BEIJING = timezone(timedelta(hours=8))
START = datetime(2026, 12, 14, 8, tzinfo=BEIJING)
END = datetime(2026, 12, 15, 14, tzinfo=BEIJING)
CARDS = 2 * 4
WINDOW_H = (END - START).total_seconds() / 3600
PAPER = dict(train_06=320, train_17=240, diagnostic_06=416, diagnostic_17=120,
             evaluation=184, contingency=64)
EXTENSION = dict(diagnostic_06=128, diagnostic_17=40, contingency=32)
LAYOUTS = [('06', 'AB', ('shared0', 'A16', 'B16', 'A64', 'B64'), 32, 8),
           ('17', 'A', ('shared0', 'A64'), 16, 4)]


def observed_costs(snapshot, timing_a, timing_b, node):
    key, arms, labels, diagnostic, local = LAYOUTS[node]
    groups = confirmation(snapshot, node)
    clocks = {arm: calibration(timing_a if arm == 'A' else timing_b, node, arm)[:2]
              for arm in arms}
    counts = scope(arms, labels, diagnostic, local)
    measured = estimate(groups, clocks, counts)
    # Evaluation currently calls eager generate(). Use both archived clocks
    # because the full eight-response timing also includes host work.
    prefix = f'evidence/engineering-sampling-graph02/node_{node}/'
    hf = json.load(timing_a.extractfile(prefix + 'device_2_hf.json'))
    group_path = f'evidence/engineering-graph-graph01/node_{node}/card_2/group_hf.json'
    smoke = json.load(timing_a.extractfile(group_path))
    if (hf['model'], hf['length'], hf['batch'], hf['mode']) != (MODELS[node], 1024, 2, 'hf'):
        raise ValueError('Unexpected sampling clock')
    steps = sum(16 * math.ceil(max(pair) / 16) for pair in smoke['lengths'])
    decoded = mean(g['padded_steps'] for g in groups)
    active = mean(g['positions'] for g in groups)
    eval_groups = counts['evaluation'] // GROUP_SIZE
    replay_h = active * hf['elapsed_s'] / 1024 / 3600
    draw_h = measured['sampler_h'] / TRAIN_GROUPS
    sequence = measured['diagnostic_forward_h'] + measured['diagnostic_sequence_reverse_h']
    points = len(labels) * SEEDS
    return dict(model=MODELS[node], key=key, points=points, diagnostic=diagnostic, local=local,
                scheduled_steps=counts['scheduled_batches'], train=measured['train_h'],
                train_sampling=measured['sampler_h'], diagnostic_core=measured['diagnostics_h'],
                sequence_per_group=sequence / (points * diagnostic),
                local_extra_per_group=measured['diagnostic_local_reverse_h'] / (points * local),
                diagnostic_sampling=draw_h * points * diagnostic,
                diagnostic_replay=replay_h * points * (diagnostic + local),
                draw_per_group=draw_h, replay_per_group=replay_h,
                eval_groups=eval_groups, eval_decode=eval_groups * decoded * hf['elapsed_s'] / 1024 / 3600,
                eval_group=eval_groups * decoded * smoke['elapsed_s'] / steps / 3600,
                eval_graph_candidate=eval_groups * draw_h)


def diagnostic_capacity(row, speed, efficiency, allowance):
    # At least the reference sequence workload. Larger local cohorts need
    # one matching full sequence per new group at EVERY paired checkpoint.
    sequence = row['sequence_per_group'] / speed + row['draw_per_group'] + row['replay_per_group']
    local = row['local_extra_per_group'] / speed + row['replay_per_group']
    def required(groups):
        return row['points'] * (max(groups, row['diagnostic']) * sequence + groups * local) / efficiency
    if required(row['local']) > allowance:
        return dict(reference_fits=False, groups=None, reference_hours=required(row['local']))
    capacity = allowance * efficiency / row['points']
    # Piecewise cost slopes below and above the reference sequence count.
    groups = min((capacity - row['diagnostic'] * sequence) / local, capacity / (sequence + local))
    even = 2 * math.floor(groups / 2)
    if required(even) > allowance or required(even + 2) <= allowance:
        raise ValueError('Group bound inconsistent')
    return dict(reference_fits=True, groups=even, reference_hours=required(row['local']),
                allocated_hours=required(even), planning_sd_limit=0.05 * math.sqrt(even) / 1.96)


def paper_case(row, speed, efficiency):
    key = row['key']
    budget = PAPER['diagnostic_' + key]
    training = (row['train'] / speed + row['train_sampling']) / efficiency
    limit = PAPER['train_' + key]
    return dict(model=row['model'], training_hours=training, training_fits=training <= limit,
                max_step_minutes=limit * 60 / (CARDS * row['scheduled_steps']),
                base=diagnostic_capacity(row, speed, efficiency, budget),
                extended=diagnostic_capacity(row, speed, efficiency, budget + EXTENSION['diagnostic_' + key]))


def calculate(efficiency, preparation, closing, speeds):
    remaining = WINDOW_H - preparation - closing
    if not (0 < efficiency <= 1 and preparation >= 0 and closing >= 0 and remaining > 0):
        raise ValueError('Invalid efficiency or time allocation')
    if not all(math.isfinite(s) and s > 0 for s in speeds):
        raise ValueError('Speedups must be finite and positive')
    if sum(PAPER.values()) != 7 * 24 * CARDS or sum(EXTENSION.values()) > 200:
        raise ValueError('Allocation outside the research budget')
    if hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest() != SHA:
        raise ValueError('Confirmation snapshot changed')
    with tarfile.open(SNAPSHOT) as source, archive(TIMING_A) as a, archive(TIMING_B) as b:
        rows = [observed_costs(source, a, b, i) for i in range(len(MODELS))]
    def total(field):
        return sum(row[field] for row in rows)
    core = total('train') + total('diagnostic_core')
    fixed = total('train_sampling') + total('diagnostic_sampling') + total('diagnostic_replay')
    modes = {}
    for clock in ('eval_decode', 'eval_group', 'eval_graph_candidate'):
        other = fixed + total(clock)
        capacity = remaining * CARDS * efficiency - other
        modes[clock] = dict(total_at_current_core=core + other, fixed_sampling_and_replay=other,
                            minimum_uniform_speedup_ideal=(core + other) / (WINDOW_H * CARDS),
                            uniform_speedup_after_reserves=(core + other) / (remaining * CARDS * efficiency),
                            core_speedup_after_reserves=core / capacity if capacity > 0 else None,
                            window_hours_by_core_speedup={str(s): preparation + closing +
                                (core / s + other) / (CARDS * efficiency) for s in speeds},
                            paper_eval_hours=total(clock) / efficiency)
    return dict(start=START.isoformat(), end=END.isoformat(), cards=CARDS, hours=WINDOW_H,
                pilot_card_hours=WINDOW_H * CARDS, preparation_h=preparation, closing_h=closing,
                running_h=remaining, assumed_efficiency=efficiency, confirmation_sha256=SHA,
                models=rows, core=core, pilot=modes, paper_base=PAPER, paper_extra=EXTENSION,
                paper_limit=sum(PAPER.values()) + sum(EXTENSION.values()),
                paper_scenarios={str(s): [paper_case(row, s, efficiency) for row in rows] for s in speeds})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--efficiency', type=float, default=0.8, help='Useful fraction of reserved capacity')
    parser.add_argument('--preparation', type=float, default=6, help='Recovery and engineering hours')
    parser.add_argument('--closing', type=float, default=2, help='Analysis and review hours')
    parser.add_argument('--speeds', type=float, nargs='+', default=[1, 2, 3, 4, 8, 16, 32, 34, 40])
    args = parser.parse_args()
    print(json.dumps(calculate(args.efficiency, args.preparation, args.closing, args.speeds),
                     indent=2, allow_nan=False))
