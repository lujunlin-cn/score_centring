"""Paired cluster resampling for each seed and checkpoint, preserving missing estimates."""
import csv
from itertools import combinations
import random
from statistics import mean, stdev
import uuid

from analysis_metrics import clustered, estimate, interval, missing_reason
from build_data import MODELS, sha
from policy import seed_for
from precision import sensitivity
from training import SEEDS, publish, read


def condition(case, name):
    folder = case / 'verification' / name
    summary = read(folder / 'summary.json')
    results = folder / summary['attempt']
    groups = [read(results / f'group_{i:03d}.json') for i in summary['order']]
    local = groups[:summary['local']]
    layout = [(g['semantic_id'], [[p['position'] for p in item.get('positions', [])]
                                for item in g['metrics']]) for g in groups]
    half = len(local)//2
    measures = [g['metrics'] for g in local]
    series = clustered(groups, summary['accuracy_by_group'], seed_for(int(case.name), 'bootstrap'),
                       summary['collapse_by_group'])
    return layout, (measures[:half], measures[half:], summary['gram']), summary, series


def paired(first, second, seed):
    if first[0] != second[0]:
        raise ValueError('Prompt or sampled-position pairing changed')
    number = len(first[1][0])
    indices = range(number)
    def difference(ci, ei):
        a = estimate(*first[1], ci, ei)
        b = estimate(*second[1], ci, ei)
        return {k: b[k]-a[k] if a[k] is not None and b[k] is not None else None for k in a}

    point = difference(indices, indices)
    values = {k: [] for k in point}
    rng = random.Random(seed_for(seed, 'bootstrap'))
    for _ in range(1000):
        result = difference(rng.choices(indices, k=number), rng.choices(indices, k=number))
        for key in point:
            if result[key] is not None:
                values[key].append(result[key])
    report = {k: dict(interval(point[k], values[k], missing_reason(point, k)), exploratory=True) for k in point}
    for key, (a, samples_a, exploratory) in first[3].items():
        b, samples_b, _ = second[3][key]
        report[key] = dict(interval(b-a, (samples_b-samples_a).tolist()), exploratory=exploratory)
    return report


def aggregate(root):
    from verify_case import check_case
    summaries, comparisons, table, checkpoints = [], [], [], {}
    planning = {}
    for model in MODELS:
        for seed in SEEDS:
            case = root / model / str(seed)
            outcome = check_case(case)
            conditions = {key: condition(case, key) for key in outcome['conditions']}
            def add_rows(label, metrics):
                for metric, data in metrics.items():
                    table.append([model, seed, label, metric, data['value'], data['sample_sd'],
                                  *(data['ci95'] or [None, None]), data['valid_resamples'],
                                  data['reason'] or 'defined', data['exploratory']])

            primary = conditions['A64']
            calibration, held, _ = primary[1]
            updates = [read(case / 'logs' / f'update_{i:02d}.json') for i in range(1,65)]
            steps = {}
            for arm in updates[0]['arms']:
                arm_updates = [x['arms'][arm] for x in updates]
                steps[arm] = dict(nonzero=sum(u['norm'] > 0 for u in arm_updates),
                                  master_changed=sum(u['delta_l2'] > 0 for u in arm_updates),
                                  bf16_changed=sum(u['bf16_changes'] > 0 for u in arm_updates))
            planning.setdefault(model, []).append(dict(
                seed=seed, tim=primary[2]['tim'], precision=sensitivity(calibration+held),
                sgd=steps, wall_s_training=sum(x['elapsed_s'] for x in updates),
                empty_batches=sum(x['mixed_groups'] == 0 for x in updates)))
            for label, (_, _, summary, _) in conditions.items():
                summaries.append(dict(model=model, seed=seed, **summary))
                add_rows(label, summary['metrics'])
            for before, after in combinations(conditions, 2):
                deltas = paired(conditions[before], conditions[after], seed)
                comparisons.append(dict(model=model, seed=seed, before=before, after=after, deltas=deltas))
                add_rows(f'{after}-{before}', deltas)
            manifest = read(case / 'checkpoint_manifest.json')
            for step in range(8, 65, 8):
                for entry in manifest[str(step)].values():
                    if sha(case / 'checkpoints' / entry['path']) != entry['sha256']:
                        raise ValueError('Checkpoint file changed')
            checkpoints[f'{model}/{seed}'] = manifest
    across = []
    for model in MODELS:
        for metric in ('reward_weighted_cross', 'variance_gap_relative', 'baseline_difference'):
            records = [r for r in summaries if r['model'] == model and r['label'] == 'A64']
            by_seed = {str(r['seed']): r['metrics'].get(metric, {}).get('value') for r in records}
            values = [x for x in by_seed.values() if x is not None]
            across.append(dict(model=model, metric=metric, per_seed=by_seed,
                               mean=mean(values) if values else None,
                               sample_sd=stdev(values) if len(values)>1 else None,
                               same_direction=(min(values)>0 or max(values)<0) if len(values)==3 else None))
    publish(root / 'checkpoint_manifest.json', checkpoints)
    primary = planning[MODELS[0]]
    publish(root / 'planning.json', dict(
        models=planning, tim_seeds=sum(row['tim']['distinguishable'] for row in primary),
        tim_passed=sum(row['tim']['distinguishable'] for row in primary) >= 2))
    publish(root / 'paired_summary.json', dict(conditions=summaries, paired=comparisons, across_seeds=across))
    path = root / 'metrics.csv'
    temporary = root / f'{uuid.uuid4().hex}.csv.pending'
    with temporary.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['model', 'seed', 'condition', 'metric', 'value', 'bootstrap_sd',
                         'ci025', 'ci975', 'valid_resamples', 'status', 'exploratory'])
        writer.writerows(table)
    if path.exists() and sha(path) != sha(temporary):
        raise ValueError('Aggregation changed')
    temporary.replace(path)
