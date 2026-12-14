"""Recompute EXP-002 engineering clocks from the three pinned 14 Dec archives.

    python -B engineering/reduce_dec14.py --output NEW.csv

No model, live job or external data is required. The CSV distinguishes first
calls, medians of measured repeats, and clocks of complete update workloads.
Timing units are seconds, HBM is peak allocated GiB, speedup is reference /
candidate. Single-arm recovery clocks and same-workload update observations
have no speedup unless a paired baseline exists. An empty exact cell means no
byte-level comparison applies. See equality_scope for the bytes compared.
"""
import argparse
import ast
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import struct
import tarfile

from verify_acceleration_14 import (PIN_A, canonical, close, eos_trace, fixed_trace,
                                    read_archive, require, valid_hash)


LOGS = Path(__file__).resolve().parents[1]/'logs'
PINS = {'a': PIN_A, 'b': '6d37ed1915b22afd599432a09813e7a2ff5c122a7eacc903c08494ca09e5b319',
        'c': 'd177a05f90c32bc703a8f66e32ddad4cd460b91fe2cd276f2923520806c32fb8'}
SMALL, LARGE = MODELS = ('Qwen3-0.6B', 'Qwen3-1.7B')
GIB = 1 << 30
COLUMNS = ('numerical_max', 'policy_max', 'kl_qp', 'kl_p0p', 'log_ratio', 'logit_proxy',
           'centered_logit_residual', 'raw_logit_mean_norm', 'tv_qp')


def archives(folder):
    """Use the existing member, size and SHA verifier. Read supervisor text separately."""
    data = {}
    for key, pin in PINS.items():
        path = folder/f'acceleration_{key}.tar.gz'
        data[key] = read_archive(path, pin, defaultdict(list))
    wanted = {f'supervisor/fold06-a-0{i}.log' for i in (2, 3, 4)} | {'supervisor/gsc14-dist-0-04.log'}
    with (folder/'acceleration_c.tar.gz').open('rb') as stream:
        require(hashlib.file_digest(stream, 'sha256').hexdigest() == PINS['c'], 'Supervisor archive changed')
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode='r|gz') as archive:
            logs = {m.name: archive.extractfile(m).read().decode().splitlines() for m in archive if m.name in wanted}
    require(logs.keys() == wanted, 'Missing supervisor log')
    return data, logs


def row(component, model, run, phase, candidate_s=None, baseline_s=None, *, exact=None, **details):
    for value in (candidate_s, baseline_s):
        require(value is None or 0 < value < math.inf, f'Invalid clock for {run}')
    speedup = baseline_s/candidate_s if baseline_s is not None and candidate_s is not None else None
    return dict(component=component, model=model, run=run, phase=phase, baseline_s=baseline_s,
                candidate_s=candidate_s, speedup=speedup, exact=None if exact is None else str(exact).lower(),
                **details)


def fusion(data):
    # Include the slow first 0.6B attempt as well as its follow-up.
    for node, attempt in ((0, 1), (0, 2), (1, 1)):
        run = f'probes/gsc14-fusion-{node}-{attempt:02d}'
        files = data['a'][run]
        require(files['input.json']['model'] == MODELS[node], 'Fusion identity changed')
        for length in (8, 128, 1024):
            baseline = files[f'graph2_{length}.json']
            candidate = files[f'fused8_{length}.json']
            for record in (baseline, candidate):
                fixed_trace(record, length)
            require(candidate['pairs'] == baseline['pairs'], 'Fusion tokens or probabilities differ')
            yield row('fused_sampling', MODELS[node], run, 'capture' if length == 8 else 'fixed_length',
                      candidate['seconds'], baseline['seconds'], archive='a', length=length, repeats=1,
                      exact=True, equality_scope='four width-two token and q digests',
                      baseline_peak_gib=baseline['peak_bytes']/GIB, candidate_peak_gib=candidate['peak_bytes']/GIB)


def linked(data, node):
    run = f'probes/link06-{node}-02'
    files = data['c'][run]
    meta = files['input.json']
    reference = data['a'][f'probes/gsc14-shared-{node}-01']
    key = f"reference_{meta['seed']}.json"
    require(meta['model'] == MODELS[node] and meta['archive_sha256'] == reference['_hashes'][key],
            'Linked reference digest changed')
    trace = reference[key]['trace']
    checked = eos_trace(trace, meta['seed'], 'training', meta['semantic_id'])
    modes = meta['modes']
    require({name for name in files if name.startswith('pass_')} ==
            {f'pass_{n}_{mode}.json' for n in range(3) for mode in modes}, 'Missing sampling trial')
    for phase, trials in [('first', (0,)), ('warm_median', (1, 2))]:
        reference_s = median(files[f'pass_{n}_current.json']['seconds'] for n in trials)
        ref_peak = max(files[f'pass_{n}_current.json']['peak_bytes'] for n in trials)/GIB
        for mode in modes:
            records = [files[f'pass_{n}_{mode}.json'] for n in trials]
            require(all(r['mode'] == mode and r['trace'] == trace and 0 < r['seconds'] < math.inf
                        for r in records), f'Changed sampler or trace in {run}/{mode}')
            duration = median(r['seconds'] for r in records)
            if phase == 'warm_median':
                archived = files['summary.json']['summary'][mode]
                require(archived['repeats'] == len(trials) and duration == archived['median_s'],
                        'Warm median disagrees with archived pass records')
            yield row('sampling_'+mode, MODELS[node], run, phase, duration, reference_s,
                      archive='c', valid_tokens=checked['tokens'], repeats=len(records), seed=meta['seed'],
                      exact=True, equality_scope='tokens, q, EOS, reward, advantages, seeds',
                      baseline_peak_gib=ref_peak, candidate_peak_gib=max(r['peak_bytes'] for r in records)/GIB,
                      reference='a/'+f'probes/gsc14-shared-{node}-01/'+key)


def folded(data, logs):
    """Pair every measurement to the original in its own run, length and trial."""
    for attempt, lengths, limit in [(2, (32, 128, 384), 8), (3, (1024,), 8), (4, (1024,), 4)]:
        run = f'fold06-a-{attempt:02d}'
        log = f'supervisor/{run}.log'
        records = {}
        for line in logs[log]:
            if not line.startswith('FOLD_RESULT '):
                continue
            _, length, trial, variant, total, backward, peak, detail = line.split(maxsplit=7)
            require(detail.endswith(' []'), 'Folded output hash mismatch')
            key = int(length), int(trial), int(variant)
            require(key not in records, 'Duplicate projection trial')
            records[key] = float(total), float(backward), int(peak)
        require(set(records) == {(n, t, k) for n in lengths for t in (0, 1) for k in (0, limit)},
                f'Incomplete folded comparison {run}')
        files = data['c'].get('probes/'+run)
        for length in lengths:
            for trial, phase in enumerate(('first', 'warm')):
                baseline = records[length, trial, 0]
                candidate = records[length, trial, limit]
                source = log
                if files:
                    source = 'probes/'+run
                    first = files[f'{length}_0_0.json']
                    for variant, clock in ((0, baseline), (limit, candidate)):
                        result = files[f'{length}_{trial}_{variant}.json']
                        require((result['elapsed_s'], result['backward_s'], result['peak_bytes']) == clock
                                and clock[0] == result['forward_loss_s'] + result['backward_s']
                                and all(result[k] == first[k] for k in ('q_sha256', 'loss_sha256',
                                         'gradient_sha256', 'tensors', 'elements')), 'Folded JSON differs')
                yield row('folded_projection', SMALL, source, phase, candidate[0], baseline[0],
                          archive='c', arm='A', length=length, limit=limit, repeats=1, exact=True,
                          equality_scope='loss, q, full gradient hashes' if files else 'logged empty mismatch list',
                          baseline_peak_gib=baseline[2]/GIB, candidate_peak_gib=candidate[2]/GIB,
                          baseline_backward_s=baseline[1], candidate_backward_s=candidate[1])


def matrix_digest(rows, length):
    require(len(rows) == length and all(len(step) == 2 for step in rows), 'Missing positions or lanes')
    digest = hashlib.sha256()
    for step in rows:
        for lane in step:
            require(len(lane) == len(COLUMNS) and all(map(math.isfinite, lane)), 'Invalid diagnostic row')
            digest.update(struct.pack('<9d', *lane))
    return digest.hexdigest()


def verify_distribution(files, state, repeat, length):
    meta = files['input.json']
    ref = files[f'{state}_reference.json']
    result = files[f'{state}_{repeat}.json']
    compare = result['comparison']
    sites = {f'{i}_{lane}' for i, lane in meta['sites']}
    require(tuple(meta['numeric_columns']) == COLUMNS and set(compare['columns']) == set(COLUMNS)
            and len(sites) == 8 and sites == ref['q_site_hashes'].keys() == compare['sites'].keys()
            and compare['exact'] and all(v['exact'] and v['max_abs'] == 0 for v in compare['columns'].values()),
            'Incomplete replay evidence')
    require(matrix_digest(ref['rows'], length) == compare['expected'] == compare['observed']
            == matrix_digest(result['rows'], length), 'FP64 replay bytes changed')
    for key, fields in compare['sites'].items():
        require(fields.keys() == {'p0', 'p', 'repeat'} and all(
            r['exact'] and r['max_abs'] == 0 and valid_hash(r['expected']) and r['expected'] == r['observed']
            for r in fields.values()), f'Site probability comparison failed for {key}')
    return ref['clock'], result['timing'], result['detail']


def distribution_log(lines, model, length, q_hash):
    """Only supervisor stdout survives for the 512-position, single-worker 0.6B run."""
    require(f'VERIFIED_G02_PRESSURE {model} {length} {q_hash}' in lines, 'Missing verified q in log')
    summaries = [json.loads(x.split(' ', 1)[1]) for x in lines if x.startswith('PAIRED_DISTRIBUTION_SUMMARY ')]
    summary, = summaries
    records = {}
    for line in lines:
        if not line.startswith('PAIRED_DISTRIBUTIONS '):
            continue
        _, state, repeat, exact, detail = line.split(maxsplit=4)
        clock, timing = ast.literal_eval(detail.replace('} {', '}, {'))
        stored = summary[state]['measured'][repeat]
        require(exact == 'True' and stored['exact'] and clock['seconds'] == stored['seconds']
                and (state, repeat) not in records, 'Supervisor measurement differs from final summary')
        records[state, repeat] = summary[state]['reference'], clock, timing
    return summary, records


def distributions(data, logs, node):
    for attempt, length, workers in [(2, 128, 1), (3, 512, 2 if node == 0 else 1), (4, 512, 1)]:
        if node == 1 and attempt == 4:
            continue
        run = f'gsc14-dist-{node}-{attempt:02d}'
        model = MODELS[node]
        files = data['c'].get('probes/'+run)
        update = data['b'][f'vectors/engineering-14-eight-{node}-01']
        if files:
            source = 'probes/'+run
            meta = files['input.json']
            require((meta['model'], meta['length'], meta['workers']) == (model, length, workers)
                    and files['restore.json']['summary_sha256'] == update['_hashes']['summary.json'],
                    'Unmatched diagnostic identity')
            summary = files['summary.json']['results']
            for member, pin in files['summary.json']['evidence'].items():
                require(pin == files['_hashes'][member], 'Missing or changed probability evidence')
            q_hash = meta['expected_q']
        else:
            source = f'supervisor/{run}.log'
            require((node, attempt) == (0, 4), 'Missing detailed distribution archive')
            q_hash = data['c']['probes/gsc14-dist-0-03']['input.json']['expected_q']
            summary, recorded = distribution_log(logs[source], model, length, q_hash)
        require(summary['restored']['before'] == update['update_A.json']['projected']
                and summary['initial']['before'] != summary['restored']['before'], 'Unexpected restored policy')
        for state in ('initial', 'restored'):
            for repeat in ('first', 'reuse'):
                if files:
                    baseline, candidate, detail = verify_distribution(files, state, repeat, length)
                else:
                    baseline, candidate, detail = recorded[state, repeat]
                require(summary[state]['reference'] == baseline
                        and summary[state]['measured'][repeat]['seconds'] == candidate['seconds']
                        and summary[state]['measured'][repeat]['exact'], 'Distribution timer mismatch')
                require(detail['workers'] == workers and detail['blocks'] == length//8 and detail['sites'] == 8,
                        'Changed CPU reduction or HT layout')
                yield row('paired_distributions', model, source, repeat, candidate['seconds'], baseline['seconds'],
                          archive='c', length=length, workers=workers, state=state, repeats=1, exact=True,
                          equality_scope='FP64 rows and site hashes' if files else 'logged comparison flag',
                          baseline_peak_gib=baseline['peak_gib'], candidate_peak_gib=candidate['peak_gib'],
                          host_wait_s=detail['host_wait_s'], q_sha256=q_hash, bf16_sha256=summary[state]['before'])


def eight_group_run(data, node, archive, run):
    files = data[archive][run]
    summary = files['summary.json']
    inputs = files['input.json']
    arms = ('A', 'B') if node == 0 else ('A',)
    require(inputs == summary['inputs'] and inputs['engineering_only'] and inputs['model'] == MODELS[node]
            and inputs['seeds'] == list(range(2026121102, 2026121110)) and inputs['groups'] == 8
            and set(summary['arms']) == set(arms), 'Invalid update schedule')
    mixed = correct = tokens = 0
    for i, seed in enumerate(inputs['seeds']):
        name = f'group_{i}.json'
        trace = files[name]
        if i < 3:
            previous = data['a'][f'probes/gsc14-shared-{node}-01'][f'reference_{seed}.json']
            require(trace == previous['trace'], 'Eight-group trace differs from archived sampler')
        checked = eos_trace(trace, seed, inputs['purpose'], inputs['question'])
        count = checked['tokens']
        timing = files[f'timing_{i}.json']
        is_mixed = 0 < checked['rewards'] < 8
        require(files['_hashes'][name] == summary['hashes'][i] and timing == summary['timings'][i]
                and count == timing['tokens'] == summary['counts'][i] and timing['group'] == i
                and set(timing['backward_s']) == (set(arms) if is_mixed else set()), 'Eight-group record mismatch')
        mixed += is_mixed
        correct += checked['rewards']
        tokens += count
    require(summary['verified_q'] == mixed*4*len(arms) and summary['max_q_error'] == 0
            and summary['replayed'] == 8 and summary['elapsed_s'] > summary['training_s'] > 0,
            'Missing verified learner forwards or recovery')
    for arm, update in summary['arms'].items():
        step = update['step']
        require(update == files[f'update_{arm}.json'] and tokens == step['valid_tokens']
                and all(0 < step[k] < math.inf for k in ('norm', 'delta_l2', 'bf16_changes'))
                and update['restore_check_s'] > 0, 'Unverified eight-group update')
    return summary, dict(valid_tokens=tokens, mixed_groups=mixed, correct=correct,
                         checked_pairs=summary['verified_q'], replayed=summary['replayed'])


def eight_groups(data, node):
    before = f'vectors/engineering-14-eight-{node}-01'
    after = f'vectors/engineering-14-learn-{node}-01'
    base, checks = eight_group_run(data, node, 'b', before)
    new, observed = eight_group_run(data, node, 'c', after)
    require(checks == observed and base['hashes'] == new['hashes'], 'Workload mismatch across updates')
    shared = dict(archive='c', reference='b/'+before, exact=True,
                  equality_scope='eight behavior trace hashes', **checks)
    for stage in ('training_s', 'elapsed_s'):
        yield row('eight_groups', MODELS[node], after, stage, new[stage], base[stage], **shared,
                  baseline_peak_gib=base['peak_bytes'][1]/GIB, candidate_peak_gib=new['peak_bytes'][1]/GIB)
    for arm in sorted(base['arms']):
        baseline = math.fsum(g['backward_s'].get(arm, 0) for g in base['timings'])
        candidate = math.fsum(g['backward_s'].get(arm, 0) for g in new['timings'])
        yield row('eight_groups', MODELS[node], after, 'learner_s', candidate, baseline, arm=arm, **shared)
        for archive, run, state, summary in [('b', before, 'before', base), ('c', after, 'after', new)]:
            update = summary['arms'][arm]
            step = update['step']
            yield row('eight_group_sgd', MODELS[node], run, state, archive=archive, arm=arm, **checks,
                      norm=step['norm'], delta_l2=step['delta_l2'], bf16_changes=step['bf16_changes'],
                      bf16_sha256=update['projected'], master_sha256=update['master'], sgd_s=update['sgd_s'],
                      save_s=update['save_s'], restore_s=update['restore_check_s'])


def verify_paired_groups(logs, receipts, seed):
    counts, q_hashes = [], []
    mixed = correct = 0
    update = logs['update_01.json']
    for i in range(8):
        key = f'group_{i:03d}.json'
        group = logs[key]
        paired = receipts['A'][key]
        require(paired['trace'] == logs['_hashes'][key] == update['groups_sha256'][i]
                and paired == receipts['B'][key], 'Training trace or A/B pair differs')
        pairs = [dict(token_sha256=p['ids'], q_sha256=p['q'], lengths=p['lengths'],
                      steps=16*((max(p['lengths'])+15)//16)) for p in paired['parts']]
        checked = eos_trace(dict(group, pairs=pairs, max_error=group['row_error']),
                            seed+3*i, 'training', group['semantic_id'])
        q_hash = canonical([r['q_sha256'] for r in group['outcomes']])
        require(group['q_sha256'] == q_hash and group['valid_tokens'] == checked['tokens']
                and group['rewards'] == [r['reward'] for r in group['outcomes']], 'Changed paired denominators')
        for files in receipts.values():
            sampled = files[f'sampled_{i:02d}.json']
            require(files[f'replayed_{i:02d}.json'] == paired and sampled['pair_sha256'] == paired['parts']
                    and sampled['q_sha256'] == q_hash and sampled['rewards'] == group['rewards']
                    and sampled['microbatch_seeds'] == group['seeds'], 'Paired recovery trace mismatch')
        counts.append(checked['tokens'])
        q_hashes.append(q_hash)
        mixed += 0 < checked['rewards'] < 8
        correct += checked['rewards']
    require((correct, mixed, sum(counts), canonical(q_hashes)) == (
        update['correct'], update['mixed_groups'], update['valid_tokens'], update['q_sha256']),
        'Aggregate paired metrics differ')
    return counts


def paired_updates(data):
    run = 'paired/paired06-one-01'
    seed = 2026121102
    root = f'{run}/cases/{SMALL}/{seed}'
    reports = data['c'][root]
    summary = reports['engineering_summary.json']
    logs = data['c'][root+'/logs']
    update = logs['update_01.json']
    checkpoints = data['c'][root+'/checkpoints']
    receipts = {arm: data['c'][f'{run}/receipts/{seed}/{arm}'] for arm in ('A', 'B')}
    counts = verify_paired_groups(logs, receipts, seed)
    require(summary['engineering_only'] and summary['split'] == 'author_smoke'
            and summary['update_sha256'] == logs['_hashes']['update_01.json']
            and summary['checkpoint_index_sha256'] == checkpoints['_hashes']['step_01.json']
            and summary['training_s'] == update['elapsed_s'], 'Paired clock or evidence hash changed')
    common = dict(archive='c', seed=seed, valid_tokens=sum(counts), mixed_groups=update['mixed_groups'],
                  correct=update['correct'], checked_pairs=4*len(counts), replayed=len(counts),
                  q_sha256=update['q_sha256'], exact=True, equality_scope='A/B behavior and recovery hashes')
    yield row('paired_step', SMALL, run, 'training_s', update['elapsed_s'], **common)
    for node, arm in enumerate(('A', 'B')):
        files = receipts[arm]
        receipt = files['measurements.json']
        step = receipt['update']
        recovery = receipt['recovery']
        entry = checkpoints['step_01.json'][arm]
        require(receipt == summary['arms'][arm] and receipt['counts'] == counts
                and step == update['arms'][arm] == files['update_01.json']['result']
                and receipt['denominator'] == step['valid_tokens'] == sum(counts)
                and all(0 < step[k] < math.inf for k in ('norm', 'delta_l2', 'bf16_changes')),
                'Changed learner step')
        require(recovery['optimizer_verified'] and recovery['verified_groups'] == 8
                and recovery['checkpoint_sha256'] == entry['sha256'] and recovery['bf16_sha256'] == entry['bf16']
                and files['restored_step_01.json']['checkpoints'] == canonical(checkpoints['step_01.json'])
                and files['done.json']['summary_sha256'] == reports['_hashes']['engineering_summary.json'],
                'Changed checkpoint recovery')
        supervisor = data['c'][f'{run}/node_{node}']['summary.json']
        require(supervisor['summaries'] == [summary] and supervisor['host'] == receipt['host'],
                'Unexpected paired worker')
        learner = math.fsum(item.get('learner_s', 0) for item in receipt['groups'])
        yield row('paired_step', SMALL, run, 'arm', arm=arm, **common,
                  norm=step['norm'], delta_l2=step['delta_l2'], bf16_changes=step['bf16_changes'],
                  bf16_sha256=entry['bf16'], master_sha256=recovery['master_sha256'],
                  learner_s=learner, sgd_s=receipt['sgd_s'], save_s=recovery['save_s'],
                  restore_s=recovery['restore_s'], replay_s=recovery['replay_s'],
                  supervisor_s=supervisor['started_to_finish_s'],
                  candidate_peak_gib=files['update_01.json']['peak'][1]/GIB)


def repeated_gradient(data):
    run = 'probes/gsc14-dx17-base-02'
    files = data['c'][run]
    first, repeated = files['baseline.json'], files['baseline_repeat.json']
    left, right = first['tensor_sha256'], repeated['tensor_sha256']
    require(len(left) == 310 and left.keys() == right.keys()
            and first['weights_sha256'] == repeated['weights_sha256'], 'Changed repeated-gradient input')
    changed = [name for name in left if left[name] != right[name]]
    require(set(changed) == repeated['details'].keys() and changed == repeated['changed_tensors'],
            'Incomplete repeated-gradient tensor details')
    changes = [repeated['details'][key] for key in changed]
    relative = math.sqrt(math.fsum(x['delta_l2']**2 for x in changes))/first['norm']
    bits = sum(x['bit_changes'] for x in changes)
    require(close(relative, repeated['rel_l2']) and bits == repeated['bit_changes']
            and bool(changed) == (first['gradient_sha256'] != repeated['gradient_sha256']),
            'Changed repeat statistics')
    trace = files['behavior.json']
    checked = eos_trace(trace, trace['seed'], 'training', trace['semantic_id'])
    yield row('full_gradient_repeat', LARGE, run, 'repeat', archive='c', arm='A', seed=trace['seed'],
              exact=not changed, equality_scope='310 parameter gradient hashes', valid_tokens=checked['tokens'],
              first_s=first['elapsed_s'], repeat_s=repeated['elapsed_s'], norm=first['norm'], rel_l2=relative,
              bit_changes=bits, changed_tensors=','.join(changed), max_abs=max(item['max_abs'] for item in changes))
    run = 'probes/gsc14-dx17-embed-02'
    for case in ('decode', 'prompt'):
        result = data['c'][run][f'embedding_{case}.json']
        hashes = [r['sha256'] for r in result['repeats']]
        require(len(hashes) == 4 and all(map(valid_hash, hashes)), 'Missing isolated embedding hashes')
        yield row('embedding_repeat', LARGE, run, case, archive='c', repeats=len(hashes), exact=len(set(hashes)) == 1,
                  equality_scope='isolated embedding VJP hashes')
    for attempt in (1, 2):
        run = f'probes/gsc14-pad-1-a-{attempt:02d}'
        files = data['c'][run]
        first, candidate = files['baseline_0.json'], files['candidate_0.json']
        require(first['valid_tokens'] == candidate['valid_tokens'] and 'failure.json' in files,
                'Missing padded dX comparison')
        yield row('padded_dx', LARGE, run, 'first', candidate['elapsed_s'], first['elapsed_s'], archive='c',
                  valid_tokens=first['valid_tokens'], exact=first['gradient_sha256'] == candidate['gradient_sha256'],
                  equality_scope='full gradient hash', arm='A')


def collect(data, logs):
    yield from fusion(data)
    for node in (0, 1):
        yield from linked(data, node)
        yield from distributions(data, logs, node)
        yield from eight_groups(data, node)
    yield from folded(data, logs)
    yield from paired_updates(data)
    yield from repeated_gradient(data)


def write_csv(rows, destination):
    rows = list(rows)
    headers = list(dict.fromkeys(key for record in rows for key in record))
    with destination.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=headers, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--logs', type=Path, default=LOGS, help='Directory of the three pinned archives')
    parser.add_argument('--output', type=Path, required=True, help='New CSV path')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new CSV path')
    rows = list(collect(*archives(args.logs)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(rows, args.output)
    print('ENGINEERING_METRICS', len(rows), args.output, hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
