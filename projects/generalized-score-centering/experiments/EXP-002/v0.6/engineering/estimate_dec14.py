"""Offline wall-time sensitivity for the 2026-12-14 EXP-002 v0.6 release.

From v0.6 run python -B engineering/estimate_dec14.py [--csv NEW_FILE].
Add --concurrent for three measured clocks per model, with per-group timing,
checkpoint writes and cache sensitivity. Python 3.11+, standard library only.
No formal train/test data are needed.
Output times are scenarios for one uninterrupted six-case release. Each host
runs three seeds concurrently with a shared sampler and three learners.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import tarfile


LOGS = Path(__file__).resolve().parents[1] / 'logs'
RELEASE = '6837ca77b7792b6eb24f238f2621007942bcf6eb'
SEEDS = (2026121102, 2026121103, 2026121104)
MODELS = ('Qwen3-0.6B', 'Qwen3-1.7B')
UPDATES = 64
GROUPS = 8
LANES = 8
WIDTH = 2
PAIRS = LANES // WIDTH
ARCHIVES = {
    'g03_confirmation_b': 'a4551615ff82980df97c40963b22ac79844353b899daee517b4f938d0071d1f0',
    'acceleration_a': 'f342e0973bb8fb1c31e617a4ded5930a078534affbd24e9944908d94f208d2ce',
    'acceleration_c': 'd177a05f90c32bc703a8f66e32ddad4cd460b91fe2cd276f2923520806c32fb8',
    'acceleration_d': '791ffc993c905b8a01d0f4d271085cb464ac354eaa19fa15e304bcaef98530c1',
}
# One paired engineering step reported by the operator, including SGD.
# Archive C contains the earlier pre-notification run, used only for shape,
# first-sample, SGD and serialization components. Never add SGD twice.
NOTICE_STEP_S = 654.088


# Archive E contains the 6837ca7 paired pressure trial. The 512-position
# diagnostic figures below are separate operator-reported measurements in s.
PIN_E = 'a60b2877c0be8a81a4e16c034437b5ac38155a76ee89deb74e8310d7525164e7'
CACHE_512 = dict(initial_baseline=36.395, initial_cold=36.989, initial_hot=23.385,
                 trained_baseline=36.437, trained_hot=23.663)


def archive(name, prefixes, pin=None):
    path = LOGS / (name + '.tar.gz')
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != (pin or ARCHIVES[name]):
            raise ValueError(f'Changed calibration source {path.name}')
        stream.seek(0)
        records = {}
        with tarfile.open(fileobj=stream, mode='r|gz') as bundle:
            for member in bundle:
                key = member.name
                if key.startswith(prefixes) and key.endswith('.json'):
                    if key in records or not member.isfile():
                        raise ValueError(f'Invalid calibration member {key}')
                    records[key] = json.load(bundle.extractfile(member))
    return records


def group(record):
    lengths = [len(row['tokens']) for row in record['outcomes']]
    rewards = {row['reward'] for row in record['outcomes']}
    if len(lengths) != LANES or min(lengths) < 1 or max(lengths) > 1024 or not rewards <= {0, 1}:
        raise ValueError('Unexpected archived group')
    return dict(tokens=sum(lengths), mixed=len(rewards) == 2,
                extent=sum(max(lengths[i:i+WIDTH]) for i in range(0, LANES, WIDTH)),
                decode_steps=16*math.ceil(max(lengths)/16))


def workload(node, history):
    # One complete seed. Labels include the common initial checkpoint once.
    arms, labels, diagnostic_groups, local_groups = ((2, 5, 32, 8), (1, 2, 16, 4))[node]
    training = UPDATES * GROUPS * LANES
    diagnostic = labels * diagnostic_groups * LANES
    local = labels * local_groups * LANES
    mixed = sum(row['mixed'] for row in history) * UPDATES * GROUPS / len(history)
    return dict(steps=UPDATES, arm_updates=UPDATES*arms, training_responses=training,
                generated_training_responses=training*arms, mixed_groups_est=mixed,
                training_vjp_est_8_segments=mixed*arms*PAIRS*8, labels=labels,
                diagnostic_groups_per_label=diagnostic_groups, diagnostic_responses=diagnostic,
                diagnostic_pairs=diagnostic//WIDTH, local_pairs=local//WIDTH,
                initial_replay_pairs=diagnostic//WIDTH, current_replay_pairs=local//WIDTH,
                sequence_gradients=2*diagnostic, sequence_vjp_max=2*diagnostic*8,
                local_sites_max=local*4, local_vjp_max=local*4*6,
                evaluation_responses=labels*64*LANES, checkpoint_indices=UPDATES//8,
                checkpoint_arm_files=UPDATES//8*arms, normal_recovery_replay_groups=0)


def diagnostic_clock(data, node, state):
    prefix = f'probes/gsc14-ht{state}-{node}-01/'
    summary = data[prefix+'summary.json']
    if (summary['model'] != MODELS[node] or summary['shared'] != (state == 'init')
            or summary['sequence_calls'] != 4 or summary['intervals'] != 32
            or summary['tim']['positions'] != 8 or summary['training_updates']):
        raise ValueError(f'Changed diagnostic workload {prefix}')
    timings = data[prefix+'gradients.json']['stage_times']
    stages = {name: sum(row['seconds'] for row in timings if row['stage'] == name)
              for name in ('replay', 'distributions', 'sequence_gradient', 'local_point')}
    return dict(source=prefix, lengths=summary['lengths'], measurement_s=summary['measurement_s'],
                other_s=summary['measurement_s']-sum(stages.values()), **stages)


def calibration(node, groups, shared, paired, pressure, notice_s):
    history = []
    for i in range(32):
        pair = '0_1' if i < 16 else '2_3'
        path = f'exp002-v06-2x4-run001-g03/node_{node}/reward/pair_{pair}/group_{i:02d}.json'
        row = groups[path]
        if (row['model'], row['index'], row['batch']) != (MODELS[node], i, WIDTH):
            raise ValueError(f'Changed confirmation identity {path}')
        history.append(group(row))
    prefix = f'probes/gsc14-shared-{node}-01/'
    reports = shared[prefix+'paired.json']['reports']
    draws = [group(shared[prefix+f'concurrent_{seed}.json']['trace']) for seed in SEEDS]
    padded = sum(row['decode_steps'] for row in draws)
    # Concurrent wall time covers all three draws. In expectation each lane of
    # the three-worker schedule receives one third of aggregate throughput.
    sample_per_position = reports['concurrent']['seconds']*len(SEEDS)/padded
    evaluation_per_position = reports['single']['seconds']/padded
    clocks = []
    if node == 0:
        old = paired['paired/paired06-one-01/cases/Qwen3-0.6B/2026121102/engineering_summary.json']
        if old['mixed_groups'] != GROUPS or old['seed'] != SEEDS[0]:
            raise ValueError('Unexpected paired smoke calibration')
        arms = list(old['arms'].values())
        sgd = max(arm['sgd_s'] for arm in arms)
        first = max(arm['groups'][0]['sampling_and_verification_s'] for arm in arms)
        extent = sum(max(pair['lengths']) for g in arms[0]['groups'] for pair in g['pair_sha256'])
        if not math.isfinite(notice_s) or notice_s <= sgd + first:
            raise ValueError('Invalid paired update including SGD')
        clocks.append(dict(seed=old['seed'], step_s=notice_s, sgd_s=sgd,
                           learner_s=notice_s-first-sgd, extent=extent,
                           save_s=max(arm['recovery']['save_s'] for arm in arms),
                           source='operator paired notification step + acceleration_c/paired06-one-01 components'))
    else:
        for seed in SEEDS:
            run = f'vectors/engineering-14-pressure-1-{seed}-01/'
            summary = pressure[run+'summary.json']
            arm = summary['arms']['A']
            draws = [group(pressure[run+f'group_{i}.json']) for i in range(GROUPS)]
            if (summary['inputs']['seeds'][0] != seed or not all(g['mixed'] for g in draws)
                    or summary['counts'] != [g['tokens'] for g in draws] or summary['max_q_error'] != 0):
                raise ValueError(f'Changed pressure inputs {run}')
            clocks.append(dict(seed=seed, step_s=summary['training_s']+arm['sgd_s'], sgd_s=arm['sgd_s'],
                               learner_s=sum(t['backward_s']['A'] for t in summary['timings']),
                               extent=sum(g['extent'] for g in draws), save_s=arm['save_s'], source=run))
    return dict(model=MODELS[node], groups=history, clocks=clocks, sampler_source=prefix,
                sample_per_position=sample_per_position, evaluation_per_position=evaluation_per_position,
                initial=diagnostic_clock(pressure, node, 'init'), trained=diagnostic_clock(pressure, node, 'new'))


def overlap_seconds(sample, learn):
    """Single group lookahead within one scheduled update, including drain."""
    if len(sample) != GROUPS or len(learn) != GROUPS:
        raise ValueError('Incomplete update')
    return sample[0]+sum(max(learn[i-1], sample[i]) for i in range(1, GROUPS))+learn[-1]


def estimate_step(cal, length_fraction, clocks):
    seconds = mean(c['learner_s'] for c in clocks)/GROUPS
    extent = mean(c['extent'] for c in clocks)/GROUPS
    rows = cal['groups']
    steps = []
    for start in range(0, len(rows), GROUPS):
        batch = rows[start:start+GROUPS]
        sample = [r['decode_steps']*cal['sample_per_position'] for r in batch]
        learn = [seconds*(1-length_fraction+length_fraction*r['extent']/extent) if r['mixed'] else 0.
                 for r in batch]
        steps.append(overlap_seconds(sample, learn))
    return mean(steps) + max(c['sgd_s'] for c in clocks)


def diagnostic_hours(cal, state, length_fraction, groups, repeat_share):
    """One label. All pairs get raw and centered sequence gradients and p0.

    One quarter also get the independent current replay and four HT positions
    per response. No-site timing is inferred from the measured component clocks.
    """
    clock = cal[state]
    pair_extent = mean(row['extent'] for row in cal['groups'])/PAIRS
    pair_tokens = mean(row['tokens'] for row in cal['groups'])/PAIRS
    by_extent = 1-length_fraction+length_fraction*pair_extent/max(clock['lengths'])
    by_tokens = 1-length_fraction+length_fraction*pair_tokens/sum(clock['lengths'])
    forward = clock['replay'] + clock['distributions']*(1-.75*repeat_share)
    gradient = clock['sequence_gradient'] + .25*clock['local_point']
    return groups*PAIRS*(clock['other_s']+forward*by_extent+gradient*by_tokens)/3600


def stage_hours(node, training, initial, trained):
    if node == 0:
        return training + max(initial+2*trained, 2*trained)
    return max(initial, training+trained)


def scenario(node, cal, fraction, repeat_share, seed=None):
    clocks = cal['clocks']
    if node and seed is not None:
        clocks = [c for c in clocks if c['seed'] == seed]
    step = estimate_step(cal, fraction, clocks)
    training = step*UPDATES/3600
    groups = (32, 16)[node]
    evaluation = 64*mean(r['decode_steps'] for r in cal['groups'])*cal['evaluation_per_position']/3600
    initial = diagnostic_hours(cal, 'initial', fraction, groups, repeat_share)
    trained = diagnostic_hours(cal, 'trained', fraction, groups, repeat_share)
    wall = stage_hours(node, training, initial+evaluation, trained+evaluation)
    return dict(model=cal['model'], seed=seed if seed is not None else 'pooled',
                clock_seeds=','.join(str(c['seed']) for c in clocks), length_fraction=fraction,
                repeat_share=repeat_share, pressure_step_s=max(c['step_s'] for c in clocks),
                estimated_step_s=step, training_h=training, diagnostic_initial_h=initial,
                diagnostic_per_trained_label_h=trained, evaluation_per_label_h=evaluation,
                critical_diagnostic_and_eval_h=wall-training, stage_h=wall,
                extra_save_proxy_h=UPDATES//8*max(c['save_s'] for c in clocks)/3600)


def report(notice_s=NOTICE_STEP_S, repeat_share=.5):
    if not 0 <= repeat_share <= 1:
        raise ValueError('Expected a fraction of probability replay time')
    inputs = [archive('g03_confirmation_b', 'exp002-v06-2x4-run001-g03/node_'),
              archive('acceleration_a', 'probes/gsc14-shared-'),
              archive('acceleration_c', 'paired/paired06-one-01/cases/'),
              archive('acceleration_d', ('vectors/engineering-14-pressure-', 'probes/gsc14-ht'))]
    models = [calibration(i, *inputs, notice_s) for i in range(2)]
    workloads = {c['model']: workload(i, c['groups']) for i, c in enumerate(models)}
    all_cases = {key: len(SEEDS)*sum(w[key] for w in workloads.values())
                 for key in ('steps', 'arm_updates', 'training_responses', 'generated_training_responses',
                             'evaluation_responses', 'diagnostic_responses', 'diagnostic_pairs', 'local_pairs',
                             'initial_replay_pairs', 'current_replay_pairs', 'sequence_gradients',
                             'sequence_vjp_max', 'local_sites_max', 'checkpoint_indices', 'checkpoint_arm_files')}
    all_cases['physical_generated'] = sum(all_cases[key] for key in (
        'generated_training_responses', 'evaluation_responses', 'diagnostic_responses'))
    all_cases['pressure_train_only_h'] = sum(
        max(clock['step_s'] for clock in model['clocks']) * UPDATES / 3600 for model in models)
    rows, totals = [], []
    for fraction in (0., .5, 1.):
        pooled, slowest = [], []
        for i, cal in enumerate(models):
            stage = scenario(i, cal, fraction, repeat_share)
            cases = [scenario(i, cal, fraction, repeat_share, seed) for seed in SEEDS]
            rows.extend([stage, *cases])
            pooled.append(stage)
            slowest.append(max(row['stage_h'] for row in cases))
        wall = sum(row['stage_h'] for row in pooled)
        totals.append(dict(length_fraction=fraction, pooled_h=wall, max_seed_by_stage_h=sum(slowest),
                           with_save_proxy_h=wall+sum(row['extra_save_proxy_h'] for row in pooled),
                           excess_over_23h=wall-23))
    return dict(release=RELEASE, archive_sha256=ARCHIVES, workload_per_seed=workloads, all_cases=all_cases,
                notes=[
                    'Calibration uses the ordered 32 confirmation groups per model and isolated engineering probes.',
                    'length_fraction interpolates fixed cost and linear extent/token scaling. These are scenarios.',
                    '0.6B borrows one operator-reported A/B clock for all seeds. 1.7B adds SGD to each training clock.',
                    'Pooled estimates use mean learner time and extent plus maximum SGD. Seed estimates retain individual clocks.',
                    'Within each stage seeds run concurrently. 0.6B has three vs two labels, 1.7B overlaps shared0 with training.',
                    'Standard case assumes eight segments per trajectory, and diagnostics prefetch hides behavior generation.',
                    'repeat_share is the assumed fraction of distributions time for the second decoder at local sites.',
                    'Checkpoint saving is a separate probe proxy. Restart adds eight replay groups per recovered arm and any tail.',
                    'Excluded costs include initialization, extra contention, recovery, verification, bootstrap, audit and archiving.',
                    '23 hours assumes a December 14 15:00 start and December 15 14:00 deadline in Asia/Shanghai.'
                ], calibration=models, scenarios=rows, totals=totals)


def paired_clock(data, seed):
    root = 'paired/paired06-tri-01/'
    case = f'{root}cases/{MODELS[0]}/{seed}/'
    summary = data[case+'engineering_summary.json']
    update = data[case+'logs/update_01.json']
    if (summary['seed'] != seed or not summary['engineering_only'] or summary['split'] != 'author_smoke'
            or summary['steps'] != 1 or summary['training_s'] != update['elapsed_s']
            or set(summary['arms']) != {'A', 'B'} or data['releases/6837ca7/release.json']['commit'] != RELEASE):
        raise ValueError('Unexpected three-seed pressure trial')
    rows = [group(data[case+f'logs/group_{i:03d}.json']) for i in range(GROUPS)]
    if sum(r['mixed'] for r in rows) != update['mixed_groups']:
        raise ValueError('Unexpected mixed count')
    samples, learners = {}, {}
    for arm, receipt in summary['arms'].items():
        prefix = f'{root}receipts/{seed}/{arm}/'
        if (receipt != data[prefix+'measurements.json'] or receipt['update'] != update['arms'][arm]
                or receipt['visible'] != f'0,{SEEDS.index(seed)+1}' or receipt['recovery']['verified_groups'] != GROUPS):
            raise ValueError('Invalid paired arm receipt')
        samples[arm], learners[arm] = [], []
        for i, (timed, row) in enumerate(zip(receipt['groups'], rows, strict=True)):
            trace = data[case+f'logs/group_{i:03d}.json']
            if (timed['position'] != i or timed['engineering_seed'] != seed+len(SEEDS)*i
                    or timed['q_sha256'] != trace['q_sha256'] or timed['rewards'] != trace['rewards']
                    or timed['valid_tokens'] != row['tokens'] or ('learner_s' in timed) != row['mixed']):
                raise ValueError('Unexpected sampling or learning receipt')
            samples[arm].append(timed['sampling_and_verification_s'])
            learners[arm].append(timed.get('learner_s', 0.))
    sgd = max(r['sgd_s'] for r in summary['arms'].values())
    save = max(r['recovery']['save_s'] for r in summary['arms'].values())
    # The published A/B update already includes SGD, the 1.7B clock below does not.
    return group_clock(seed, rows, samples, learners, update['elapsed_s'], sgd, save, case)


def group_clock(seed, rows, samples, learners, step, sgd, save, source):
    # Each host can start its next draw while the previous group runs backward.
    # The two 0.6B hosts rendezvous before accepting a new group.
    sample = list(map(max, zip(*samples.values(), strict=True)))
    learn = list(map(max, zip(*learners.values(), strict=True)))
    if (len(rows) != GROUPS or set(samples) != set(learners) or not any(r['mixed'] for r in rows)
            or not all(0 < x < math.inf for x in [sgd, save, step])
            or not all(0 < x < math.inf for arm in samples.values() for x in arm)
            or not all((0 < x < math.inf if row['mixed'] else x == 0.)
                       for arm in learners.values() for x, row in zip(arm, rows, strict=True))):
        raise ValueError('Invalid group clocks')
    residual = step - overlap_seconds(sample, learn) - sgd
    return dict(seed=seed, source=source, rows=rows, sample_s=sample, learner_s=learn,
                arm_learner_s=learners, step_s=step, sgd_s=sgd, save_s=save, residual_s=residual)


def large_clock(data, clock):
    prefix = clock['source']
    rows = [group(data[prefix+f'group_{i}.json']) for i in range(GROUPS)]
    timings = data[prefix+'summary.json']['timings']
    if any(row['group'] != i or row['tokens'] != rows[i]['tokens'] for i, row in enumerate(timings)):
        raise ValueError('Unexpected pressure group clock')
    samples = {'A': [t['sampling_s'] for t in timings]}
    learners = {'A': [t['backward_s'].get('A', 0.) for t in timings]}
    return group_clock(clock['seed'], rows, samples, learners, clock['step_s'], clock['sgd_s'], clock['save_s'], prefix)


def concurrent_step(clock, rows, fraction):
    """Transfer measured per-seed sampler and mixed-group learner rates to ordered batches."""
    pressure = clock['rows']
    active = [r for r in pressure if r['mixed']]
    sample_rate = sum(clock['sample_s']) / sum(r['decode_steps'] for r in pressure)
    scale = mean(r['extent'] for r in active)
    cost = sum(clock['learner_s']) / len(active)
    batches = []
    projected_learner = []
    for i in range(0, len(rows), GROUPS):
        batch = rows[i:i+GROUPS]
        sample = [sample_rate*r['decode_steps'] for r in batch]
        learn = [cost*(1-fraction+fraction*r['extent']/scale) if r['mixed'] else 0. for r in batch]
        batches.append(overlap_seconds(sample, learn))
        projected_learner.append(sum(learn))
    return mean(batches) + clock['sgd_s'] + clock['residual_s'], mean(projected_learner)/sum(clock['learner_s'])


def cache_hours(cal):
    """Wall-time proxy for one local 0.6B label. Only frozen replay is reused."""
    blocks = sum(row['extent'] for row in cal['groups']) / 512
    cold = CACHE_512['initial_cold'] - CACHE_512['initial_baseline']
    trained = CACHE_512['trained_baseline'] - CACHE_512['trained_hot']
    return blocks*cold/3600, blocks*trained/3600


def concurrent_case(node, cal, clock, mix, train_fraction, diagnostic_fraction, repeat_share):
    rows = cal['groups']
    if mix not in ('pressure', 'confirmation', 'all_mixed'):
        raise ValueError('Unknown reward scenario')
    if mix == 'pressure':
        step, learner_scale = clock['step_s'], 1.
        target = clock['rows']
    else:
        target = rows if mix == 'confirmation' else [dict(row, mixed=True) for row in rows]
        step, learner_scale = concurrent_step(clock, target, train_fraction)
    train = UPDATES*step/3600
    learner_hours = {arm: UPDATES*sum(times)*learner_scale/3600 for arm, times in clock['arm_learner_s'].items()}
    saves = UPDATES//8*clock['save_s']/3600
    groups = (32, 16)[node]
    evaluation = 64*mean(r['decode_steps'] for r in rows)*cal['evaluation_per_position']/3600
    initial = diagnostic_hours(cal, 'initial', diagnostic_fraction, groups, repeat_share) + evaluation
    trained = diagnostic_hours(cal, 'trained', diagnostic_fraction, groups, repeat_share) + evaluation
    base = stage_hours(node, train+saves, initial, trained)
    hot = cold = base
    if node == 0:
        miss, hit = cache_hours(cal)
        # A owns shared0, A16, A64. B owns B16, B64. Each process fills its
        # own cache once. Every possible hit is on a trained label.
        hot = train+saves+max(initial+miss+2*(trained-hit), trained+miss+trained-hit)
        cold = stage_hours(node, train+saves, initial+miss, trained+miss)
    return dict(model=cal['model'], seed=clock['seed'], mix=mix, train_fraction=train_fraction,
                diagnostic_fraction=diagnostic_fraction, repeat_share=repeat_share,
                pressure_mixed=sum(r['mixed'] for r in clock['rows']), target_mixed_fraction=mean(r['mixed'] for r in target),
                pressure_step_s=clock['step_s'], pressure_sample_max_sum_s=sum(clock['sample_s']),
                pressure_A_learner_s=sum(clock['arm_learner_s']['A']),
                pressure_B_learner_s=sum(clock['arm_learner_s'].get('B', [])),
                pressure_group_max_learner_s=sum(clock['learner_s']), sgd_s=clock['sgd_s'],
                residual_s=clock['residual_s'], estimated_step_s=step, training_h=train,
                A_learner_h=learner_hours['A'], B_learner_h=learner_hours.get('B', 0.),
                checkpoint_writes_h=saves, evaluation_per_label_h=evaluation,
                initial_with_eval_h=initial, trained_with_eval_h=trained,
                stage_h=base, stage_hot_h=hot, stage_all_misses_h=cold,
                hot_saving_h=base-hot, all_misses_saving_h=base-cold)


def concurrent_report(repeat_share=.5):
    original = report(repeat_share=repeat_share)
    models = original['calibration']
    tri = archive('acceleration_e', ('paired/paired06-tri-01/', 'releases/6837ca7/'), PIN_E)
    pressure = archive('acceleration_d', 'vectors/engineering-14-pressure-')
    models[0]['clocks'] = [paired_clock(tri, seed) for seed in SEEDS]
    models[1]['clocks'] = [large_clock(pressure, clock) for clock in models[1]['clocks']]
    workloads = original['all_cases']
    workloads['pressure_train_only_h'] = sum(max(c['step_s'] for c in model['clocks'])*UPDATES/3600
                                            for model in models)
    rows, totals = [], []
    for mix in ('confirmation', 'pressure', 'all_mixed'):
        for train_fraction in ((0., .5, 1.) if mix != 'pressure' else (None,)):
            for diagnostic_fraction in (0., .5, 1.):
                cases = [concurrent_case(node, cal, clock, mix, train_fraction, diagnostic_fraction, repeat_share)
                         for node, cal in enumerate(models) for clock in cal['clocks']]
                total = dict(mix=mix, train_fraction=train_fraction, diagnostic_fraction=diagnostic_fraction)
                for key in ('stage_h', 'stage_hot_h', 'stage_all_misses_h'):
                    total[key.replace('stage_', 'total_')] = sum(
                        max(item[key] for item in cases if item['model'] == name) for name in MODELS)
                totals.append(total)
                rows.extend(dict(item, **total) for item in cases)
    return dict(release=RELEASE, archive_sha256=dict(ARCHIVES, acceleration_e=PIN_E),
                all_cases=workloads, workload_per_seed=original['workload_per_seed'], calibration=models,
                operator_cache_seconds_per_512=CACHE_512, totals=totals, scenarios=rows,
                notes=[
                    'All 64 updates per seed, eight checkpoint writes per arm, evaluation and diagnostics included.',
                    'Confirmation uses the historical 32 groups per model. Pressure repeats the measured step.',
                    'All mixed assigns a nonzero gradient to each confirmation group for a high-workload sensitivity.',
                    'Train and diagnostic fractions independently interpolate fixed and length-proportional costs.',
                    'Paired clocks take the per-group maximum and allow one-group lookahead. Residual is held fixed.',
                    'Sampler seconds per padded step and learner seconds per mixed group are specific to each seed.',
                    'Arm learner hours are busy wall-time proxies from measured group clocks. They overlap across hosts.',
                    'For each model three seeds run concurrently. The slowest seed sets its stage duration.',
                    'Hot reuses the initial model on A16, A64, B64 only. All misses charges a cold write per label.',
                    'Cache deltas scale with paired extent. The initial cold cost is also a proxy for trained misses.',
                    'Diagnostic clocks use one pair per model and state. Prefetch is assumed to hide behavior sampling.',
                    'Startup, further contention, diagnostic restores, restarts, audit, bootstrap and archive work are extra.',
                    'These are sensitivity scenarios from isolated engineering trials. Formal mixed rates are unknown.'
                ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, help='Create a new CSV containing model and seed scenarios')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--notice-step-s', type=float, default=NOTICE_STEP_S)
    modes.add_argument('--concurrent', action='store_true', help='Use paired three-seed timings and cache sensitivity')
    parser.add_argument('--repeat-share', type=float, default=.5)
    args = parser.parse_args()
    result = concurrent_report(args.repeat_share) if args.concurrent else report(args.notice_step_s, args.repeat_share)
    if args.csv:
        with args.csv.open('x', encoding='utf8', newline='') as stream:
            rows = result['scenarios']
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
