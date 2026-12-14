"""Read-only reconstruction of EXP-002 v0.6 Qwen3-0.6B width and A-minus-B errors.

Run python -B engineering/check_width_error.py from the release's v0.6 directory.
The only output is JSON on stdout. Requires Python 3.11+ and verify_acceleration_14.py.
"""
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import struct

from verify_acceleration_14 import (PIN_A, SEEDS, digest, eos_trace, gradient_norm, learner,
                                    original_gradient, read_archive, require, valid_hash)


LOGS = Path(__file__).resolve().parents[1] / 'logs'
PIN_B = '6d37ed1915b22afd599432a09813e7a2ff5c122a7eacc903c08494ca09e5b319'
LIMIT = 0.015625
SENSITIVITY = 0.02
MODEL = 'Qwen3-0.6B'
FOUR = ['v_proj', 'k_proj', 'q_proj', 'down_proj']
SEVEN = [*FOUR, 'gate_proj', 'up_proj', 'o_proj']
KEYS = ('A', 'B', 'A_minus_B')


def confirm(measured, archived, name):
    # The archive stores rounded FP64 square roots. This check concerns JSON
    # reconstruction accuracy only. Decisions below always use the original bound.
    require(math.isclose(measured, archived, rel_tol=1e-11, abs_tol=2e-12),
            f'{name} differs: {measured} vs {archived}')


def cosine(left, right, distance):
    require(left > 0 and right > 0 and distance >= 0, 'Degenerate triangle')
    value = math.fsum([left**2, right**2, -distance**2]) / (2 * left * right)
    require(-1.000000000001 <= value <= 1.000000000001, 'Invalid cosine')
    return min(1., max(-1., value))


def metrics(rows, key):
    def squares(column):
        return math.fsum(row[key][column]**2 for row in rows.values())

    xx, yy, dd = (squares(k) for k in ('reference_l2', 'candidate_l2', 'delta_l2'))
    left, right, distance = math.sqrt(xx), math.sqrt(yy), math.sqrt(dd)
    projection = math.fsum([yy, -xx, -dd]) / (2 * xx)
    result = dict(reference_l2=left, candidate_l2=right, delta_l2=distance, rel_l2=distance/left,
                  scale=right/left, cosine=cosine(left, right, distance),
                  error_reference_cosine=projection * left / distance, signed_parallel_fraction=projection,
                  orthogonal_fraction=math.sqrt(max(0., dd/xx - projection**2)))
    return result


def contrast(record, names):
    rows, report = record['by_tensor'], record['report']
    require(rows.keys() == names and len(rows) == report['tensors'] == 310 and report['elements'] == 596049920,
            'Incomplete A/B gradient comparison')
    values = {}
    for key in KEYS:
        result = metrics(rows, key)
        for item, value in result.items():
            confirm(value, report[key][item], f'{key}/{item}')
        if key != 'A_minus_B':
            require((result['rel_l2'] <= LIMIT) == report[key]['within_original_limit'], 'Arm gate mismatch')
            result['within_original_limit'] = result['rel_l2'] <= LIMIT
            result['at_002_only_for_sensitivity'] = result['rel_l2'] <= SENSITIVITY
        embedded = rows['model.embed_tokens.weight'][key]['delta_l2']
        result['embedding_fraction_of_squared_error'] = (embedded / result['delta_l2'])**2
        values[key] = result
    a, b, diff = (values[k] for k in KEYS)
    checks = dict(error_cosine_A_B=cosine(a['delta_l2'], b['delta_l2'], diff['delta_l2']),
                  differential_error_over_A=diff['delta_l2']/a['reference_l2'],
                  reference_difference_over_A=diff['reference_l2']/a['reference_l2'])
    for item, value in checks.items():
        confirm(value, report[item], item)
    values.update(checks)
    values['reference_arm_cosine'] = cosine(a['reference_l2'], b['reference_l2'], diff['reference_l2'])
    values['candidate_arm_cosine'] = cosine(a['candidate_l2'], b['candidate_l2'], diff['candidate_l2'])
    return values


def schedule(length, cap):
    cuts = [i * length // 8 for i in range(9)]
    intervals = [[left, right] for left, right in zip(cuts, cuts[1:])]
    spans = [[t, min(t+cap, end)] for start, end in intervals for t in range(max(1, start), end, cap)]
    return dict(block=cap, intervals=intervals, spans=spans, actual_max=max(b-a for a, b in spans))


def varied(originals, records, index, names):
    seed = SEEDS[index]
    selection, summary = records['selection.json'], records['summary.json']
    meta = records['input.json']
    require(meta['model'] == MODEL and meta['engineering_only'] and summary['engineering_only'] and
            meta['training_updates'] == summary['training_updates'] == 0 and
            meta['rel_l2_limit'] == summary['original_limit'] == LIMIT and meta['cap_width'] == 32 and
            meta['seven_all']['order'] == SEVEN and
            meta['seven_all']['dx_widths'] == dict.fromkeys([*SEVEN, 'lm_head'], 4),
            'Unexpected experiment scope or layout')
    require(summary['files'] == {k: v for k, v in records['_hashes'].items() if k != 'summary.json'},
            'Width probe file manifest mismatch')
    archive = f'reference_{seed}.json'
    trace = originals[archive]['trace']
    source = originals['reference_0_input.json']
    require(selection['archive_sha256'] == originals['_hashes'][archive] and records['trace.json'] == trace
            and selection['prompt'] == source['prompt'] and selection['semantic_id'] == source['sid']
            and selection['source_sha256'] == source['source_sha256']
            and selection['prompt_sha256'] == source['prompt_sha256'], 'Changed shared sampler evidence')
    eos_trace(trace, seed, 'training', source['sid'])
    pair = max(range(4), key=lambda i: (max(trace['pairs'][i]['lengths']), sum(trace['pairs'][i]['lengths']), -i))
    chosen = trace['pairs'][pair]
    lengths = chosen['lengths']
    length = max(lengths)
    require(records['lengths.json']['longest'] and seed == selection['seed'] == summary['seed'] == meta['seed']
            and pair == selection['pair'] == summary['pair'] == meta['pair'] and selection['requested_limit'] == 1024
            and length == selection['length'] == summary['length'] and lengths == selection['valid_lengths']
            and lengths == selection['original_lengths'] and chosen['q_sha256'] == selection['q_sha256']
            and chosen['token_sha256'] == selection['tokens_sha256'], 'Selected trajectory changed')
    masks = b''.join(struct.pack('<ff', float(t < lengths[0]), -float(t < lengths[1])) for t in range(length))
    require(selection['engineering_factors'] == [1., -1.] and digest(masks) == selection['factors_sha256'],
            'Changed signed EOS mask')
    schedules = [schedule(length, cap) for cap in (128, 32)]
    same = schedules[0]['spans'] == schedules[1]['spans']
    require(schedules == selection['schedules'] == summary['schedules']
            and same == selection['same_schedule'] == summary['same_schedule'], 'Changed segment boundaries')
    result = dict(seed=seed, pair=pair, lengths=lengths, same_schedule=same,
                  actual_max=[s['actual_max'] for s in schedules], variants={}, alignments={})
    for variant in ('128', '32', 'seven_all'):
        comparison = records[f'delta_{variant}.json']
        require(comparison['report'] == summary['comparisons'][variant], 'Inconsistent comparison summary')
        result['variants'][variant] = contrast(comparison, names)
        for arm in ('A', 'B'):
            base = records[f'g03_{arm}.json']
            current = records[f'{variant}_{arm}.json']
            for observation in (base, current):
                gradient_norm(observation['stats'], MODEL)
                require(valid_hash(observation['gradients']) and observation['q_exact'] is True and
                        len(observation['token_loss']) == length and observation['stats']['data'].keys() == names,
                        'Incomplete gradient or q evidence')
            require(base['token_loss'] == current['token_loss'], 'Different per-token loss')
    for variant, tag in (('32', 'cross_width'), ('seven_all', 'seven_all_vs_128')):
        archived = records[f'alignment_128_{variant}.json']
        require(archived == summary[tag], 'Changed cross-layout report')
        directions = {}
        for arm in ('A', 'B'):
            u = result['variants']['128'][arm]['delta_l2']
            v = result['variants'][variant][arm]['delta_l2']
            distance = archived[arm]['gradient_distance']
            directions[arm] = cosine(u, v, distance)
            confirm(directions[arm], archived[arm]['error_cosine'], 'cross-layout cosine')
            same_digest = records[f'128_{arm}.json']['gradients'] == records[f'{variant}_{arm}.json']['gradients']
            require((distance == 0) == same_digest, 'Inconsistent cross-layout digest')
            if variant == '32' and same:
                require(same_digest, 'Equal schedules differ')
        result['alignments'][tag] = directions
    return result


def fixed(first, second):
    references = {}
    for arm in ('a', 'b'):
        files = first[f'vectors/engineering-14-reference-0-{arm}']
        sha, values = original_gradient(files, {}, [])
        references[sha] = values
    require(len(references) == 2, 'Missing fixed full-gradient reference')
    names = next(iter(references.values()))['stats']['data'].keys()
    trial_names = ('wide-0-a-01', 'wide-0-a-02', 'wide-0-a-03', 'wdx-0-four-all-01',
                   'wdx-0-seven-all-01', 'dx7-0-a-8-single', 'dx7-0-b-4-check')
    runs = []
    controls = []
    for tag in trial_names:
        data = second['probes/gsc14-' + tag]
        control = data['controls.json']
        require(control['options']['cap'] == 'all' and control['options']['cap_width'] == 32
                and data['input.json']['block'] == 128 and control['kv']['strict'] is False,
                'Unexpected fixed replay layout')
        controls.append({k: v for k, v in control.items() if k != 'command'})
        reports = []
        learner(data, {}, references, reports)
        row, = reports
        require(row['q_exact'] and row['loss_max_abs'] == 0., 'Changed fixed q or loss')
        override = data.get('overrides.json', {})
        item = {key: row[key] for key in ('arm', 'gradient_sha256', 'reference_sha256', 'q_sha256',
                                        'rel_l2', 'elapsed_s', 'within_tolerance')}
        item.update(run=tag, device=data['input.json']['device'],
                    at_002_only_for_sensitivity=row['rel_l2'] <= SENSITIVITY,
                    ordered_weights=override.get('order', FOUR),
                    dx_widths=override.get('dx', dict.fromkeys(('gate_proj', 'up_proj', 'o_proj'), 4)))
        runs.append(item)
    require(controls[0] == controls[1] == controls[2], 'Changed repeated layout')
    for key in ('q_sha256', 'reference_sha256', 'gradient_sha256', 'rel_l2'):
        require(len({v[key] for v in runs[:3]}) == 1, f'Fixed replay changed {key}')
    elapsed = [row['elapsed_s'] for row in runs[:3]]
    return names, dict(variants=runs, repeated_mean_s=statistics.mean(elapsed),
                       repeated_sample_sd_s=statistics.stdev(elapsed), repeated_digest=runs[0]['gradient_sha256'])


def main():
    evidence = defaultdict(list)
    first = read_archive(LOGS / 'acceleration_a.tar.gz', PIN_A, evidence)
    second = read_archive(LOGS / 'acceleration_b.tar.gz', PIN_B, evidence)
    archived = {Path(row['member']).name: row['sha256'] for row in evidence['members']
                if row['member'].startswith('sources/gsc14-vary-01/') and row['member'].endswith('.py')}
    for index in range(3):
        source = second[f'probes/gsc14-vary-0-{index}-01']['input.json']['files']
        require(source == archived and 'probe_width_variation.py' in source, 'Width probe source digest mismatch')
    names, repeated = fixed(first, second)
    varying = [varied(first['probes/gsc14-shared-0-01'], second[f'probes/gsc14-vary-0-{i}-01'], i, names)
               for i in range(3)]
    print(json.dumps(dict(archives=evidence['archives'], fixed=repeated, varying=varying), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
