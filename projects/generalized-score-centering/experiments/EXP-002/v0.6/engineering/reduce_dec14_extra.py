"""Recompute supplemental 14 December engineering metrics from pinned B/C/D archives.

    python -B engineering/reduce_dec14_extra.py --output NEW.csv

The original 78-row table has its own independent producer, reduce_dec14.py.
All times use seconds. Each speedup uses two observations of the same workload.
An empty baseline denotes a standalone measurement. Recorded equality covers
only the artifacts named by equality_scope. HT probes use one engineering pair.
"""
import argparse
import ast
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
import tarfile

from reduce_dec14 import GIB, LARGE, LOGS, MODELS, PINS, SMALL, row, write_csv
from verify_acceleration_14 import PARAMETERS, SEEDS, canonical, close, eos_trace, read_archive, require, valid_hash


PIN_D = '791ffc993c905b8a01d0f4d271085cb464ac354eaa19fa15e304bcaef98530c1'


def load(folder):
    data = {}
    for key, pin in [('b', PINS['b']), ('c', PINS['c']), ('d', PIN_D)]:
        tables = defaultdict(list)
        data[key] = read_archive(folder/f'acceleration_{key}.tar.gz', pin, tables)
    require(len(tables['members']) == 647, 'Incomplete archive D index')
    data['members'] = {r['member']: r['sha256'] for r in tables['members']}
    logs = {}
    with (folder/'acceleration_d.tar.gz').open('rb') as stream:
        require(hashlib.file_digest(stream, 'sha256').hexdigest() == PIN_D, 'Archive D changed')
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode='r|gz') as archive:
            for m in archive:
                if m.name.startswith('supervisor/'):
                    logs[m.name] = archive.extractfile(m).read().decode('utf8').splitlines()
    data['logs'] = logs
    return data


def pressure(data, seed):
    run = f'vectors/engineering-14-pressure-1-{seed}-01'
    files = data['d'][run]
    source = data['b']['vectors/engineering-14-eight-1-01']
    log = data['logs'][f'supervisor/gsc14-pressure-1-{seed}-01.log']
    inputs, summary = files['input.json'], files['summary.json']
    require(inputs == summary['inputs'] and inputs['model'] == LARGE and inputs['engineering_only']
            and inputs['command'][-2:] == ['--seed', str(seed)] and inputs['seeds'] == [seed+3*i for i in range(8)]
            and inputs['sources']['probe_worker_eight.py'] == data['members']['sources/gsc14-pressure-01/probe_worker_eight.py']
            and all(inputs[k] == source['input.json'][k] for k in ('question', 'prompt', 'purpose', 'batch', 'g03')),
            'Pressure seed, model, source or code mismatch')
    sampling = [line.split(maxsplit=3) for line in log if line.startswith('SAMPLE ')]
    learners = [line.split() for line in log if line.startswith('LEARNER ')]
    require(len(sampling) == 16 and len(learners) == 8, 'Missing sample, replay or learner log')
    counts, mixed, correct, prior, q_hashes = [], 0, 0, 0, []
    for i, group_seed in enumerate(inputs['seeds']):
        name = f'group_{i}.json'
        trace = files[name]
        checked = eos_trace(trace, group_seed, 'training', inputs['question'])
        if group_seed in source['input.json']['seeds']:
            offset = source['input.json']['seeds'].index(group_seed)
            require(trace == source[f'group_{offset}.json'], 'Prior tokens, outcomes or full q hashes differ')
            prior += 1
        timing = files[f'timing_{i}.json']
        require(summary['hashes'][i] == files['_hashes'][name] and timing == summary['timings'][i]
                and timing['tokens'] == checked['tokens'] and timing['group'] == i
                and learners[i][1:3] == [str(i), 'A'] and float(learners[i][3]) == timing['backward_s']['A']
                and int(learners[i][4]) == 4*(i+1), 'Misaligned pressure timing or forward count')
        for _, index, seconds, values in (sampling[i], sampling[i+8]):
            require(int(index) == i and 0 < float(seconds) < math.inf
                    and ast.literal_eval(values) == [r['reward'] for r in trace['outcomes']],
                    'Pressure replay order or grade differs')
        counts.append(checked['tokens'])
        mixed += 0 < checked['rewards'] < 8
        correct += checked['rewards']
        q_hashes.extend(p['q_sha256'] for p in trace['pairs'])
    update = files['update_A.json']
    step = update['step']
    require(summary['arms'] == {'A': update} and summary['counts'] == counts
            and sum(counts) == step['valid_tokens'] and summary['replayed'] == 8
            and mixed == 8 and summary['verified_q'] == len(q_hashes) == 32 and summary['max_q_error'] == 0
            and all(valid_hash(update[k]) for k in ('master', 'projected', 'checkpoint_sha256'))
            and all(0 < step[k] < math.inf for k in ('norm', 'delta_l2', 'bf16_changes')), 'Invalid pressure update')
    ending, = [line.split() for line in log if line.startswith('PAIRED_EIGHT ')]
    training, total = summary['training_s'], summary['elapsed_s']
    require((ending[1], float(ending[2]), float(ending[3]), int(ending[4])) == (LARGE, training, total, sum(counts)),
            'Pressure log and wall clocks differ')
    # The training timer ends before SGD. Sampling overlaps the learner. The
    # post-update draw clocks exclude verification and Python overhead.
    replay = math.fsum(float(item[2]) for item in sampling[8:])
    require(0 < training < total and total-training >= replay+sum(update[k] for k in (
        'sgd_s', 'save_s', 'restore_check_s')), 'Non-overlapping pressure clocks exceed wall time')
    return row('pressure_sgd', LARGE, run, 'one_update', archive='d', arm='A', seed=seed,
               device_pair=f'0,{seed-SEEDS[0]+1}', training_s=training, total_s=total,
               learner_s=math.fsum(item['backward_s']['A'] for item in summary['timings']),
               sampling_s=math.fsum(item['sampling_s'] for item in summary['timings']),
               sgd_s=update['sgd_s'], save_s=update['save_s'], restore_check_s=update['restore_check_s'],
               replay_draw_s=replay, valid_tokens=sum(counts), correct=correct, mixed_groups=mixed,
               checked_pairs=len(q_hashes), prior_groups=prior, replayed=8, max_q_error=summary['max_q_error'],
               norm=step['norm'], delta_l2=step['delta_l2'], bf16_changes=step['bf16_changes'],
               sampler_peak_gib=summary['peak_bytes'][0]/GIB, learner_peak_gib=summary['peak_bytes'][1]/GIB,
               exact=True, equality_scope='runtime q checks and group replay, shared prior traces verified offline',
               q_digest=canonical(q_hashes), checkpoint_sha256=update['checkpoint_sha256'])


def intervals(length):
    return [[i*length//8, (i+1)*length//8] for i in range(8)]


def diagnostic_run(data, node, key):
    archive = 'c' if key == 'ht' else 'd'
    run = f'probes/gsc14-{key}-{node}-01'
    files = data[archive][run]
    meta, results = files['input.json'], files['summary.json']
    trace, parity, gradients = files['trace.json'], files['parity.json'], files['gradients.json']
    shared = key == 'htinit'
    model = MODELS[node]
    for name in ('input.json', 'gradients.json', 'trace.json', 'parity.json'):
        require(files['_hashes'][name] == results['files'][name], 'Changed diagnostic evidence')
    require(meta['model'] == model == results['model'] and meta['node'] == node and meta['engineering_only']
            and results['shared'] == shared and results['training_updates'] == 0 and parity['exact']
            and parity['q_sha256']['1024'] == meta['parity']['q_sha256']
            and trace['lengths'] == results['lengths'] == parity['lengths']
            and gradients['tensors'] == 310 and gradients['elements'] == PARAMETERS[model]
            and valid_hash(results['files']['positions.npz']) and 0 <= results['replay_max_abs'] <= 2e-6,
            'Invalid engineering diagnostics identity')
    origin = data['c'][f'probes/gsc14-dist-{node}-02']
    if key == 'ht':
        require(meta['diagnostics']['distributions'] == 'fast_diagnostics.distributions', 'Unexpected baseline')
    else:
        require(meta['diagnostics']['distributions'] == 'paired_distributions.distributions'
                and meta['diagnostics']['distribution_plan']['workers'] == 1
                and meta['files']['paired_distributions.py'] == origin['input.json']['files']['paired_distributions.py'],
                'Unexpected integrated decoder')
    if shared:
        require(results['checkpoint'] is None and results['fixed_weights'] == origin['initial_reference.json']['current'],
                'Unexpected initial weights')
    else:
        source = data['b'][f'vectors/engineering-14-eight-{node}-01']
        checkpoint = results['checkpoint']
        require(checkpoint['projected'] == results['fixed_weights'] == source['update_A.json']['projected']
                and checkpoint['checkpoint_sha256'] == source['update_A.json']['checkpoint_sha256']
                and checkpoint['summary_sha256'] == source['_hashes']['summary.json']
                and checkpoint['update'] == source['update_A.json']['step'], 'Unmatched restored checkpoint')
    sequence = []
    points = []
    for lane, observed in enumerate(gradients['trajectories']):
        length, outcome = trace['lengths'][lane], trace['outcomes'][lane]
        require(length == observed['response_tokens'] == len(outcome['tokens'])
                and outcome['token_sha256'] == canonical(outcome['tokens'])
                and outcome['reward'] == observed['reward'] == trace['rewards'][lane], 'Changed diagnostic trace')
        for kind in ('raw', 'centered'):
            sequence.append(dict(lane=lane, score=kind, length=length, intervals=intervals(length), gradient_calls=8))
        positions = observed['positions']
        local = math.fsum(p['local_energy']*p['ht_weight'] for p in positions)
        require([[p['position'], p['ht_weight']] for p in positions] == trace['sites'][lane]
                and sum(p['ht_weight'] for p in positions) == length and len(positions) == 4
                and 0 < local == observed['local_energy_ht']
                and observed['full_energy']-local == observed['cross_energy_ht']
                and observed['full_energy']-observed['raw_full_energy'] == observed['paired_energy_delta'],
                'Changed HT positions or energies')
        points.extend(positions)
    require(sequence == gradients['sequence'] and len(sequence) == results['sequence_calls'] == 4
            and results['intervals'] == 32 and len(points) == results['tim']['positions'] == 8,
            'Incomplete full VJP coverage')
    for space, values in results['tim']['rms'].items():
        for component, value in values.items():
            require(close(value, math.sqrt(mean(p[f'{component}_{space}_norm']**2 for p in points))),
                    'TIM summary differs from HT points')
    stages = gradients['stage_times']
    expected = ['replay', 'distributions']+(['sequence_gradient']*2+['local_point']*4)*2
    require([r['stage'] for r in stages] == expected and all(0 < r['seconds'] < math.inf for r in stages)
            and sum(r['seconds'] for r in stages) <= results['measurement_s'], 'Unexpected diagnostic clocks')
    clocks = {key: math.fsum(r['seconds'] for r in stages if r['stage'] == key)
              for key in dict.fromkeys(expected)}
    clocks['measurement'] = results['measurement_s']
    return run, files, clocks


def diagnostics(data, node):
    prior_run, prior, old = diagnostic_run(data, node, 'ht')
    initial_run, initial, first = diagnostic_run(data, node, 'htinit')
    new_run, new, current = diagnostic_run(data, node, 'htnew')
    for name in ('trace.json', 'parity.json'):
        require(prior['_hashes'][name] == initial['_hashes'][name] == new['_hashes'][name],
                'Diagnostic replay inputs, q, tokens or HT sites changed')
    require(prior['summary.json']['files']['positions.npz'] == new['summary.json']['files']['positions.npz']
            and prior['summary.json']['tim'] == new['summary.json']['tim'], 'Position or TIM digest disagreement')
    for key in ('sequence', 'trajectories', 'sum_energy', 'reward_sum_energy'):
        require(canonical(prior['gradients.json'][key]) == canonical(new['gradients.json'][key]),
                f'Changed diagnostic metric {key}')
    for state, run, files, times in [('initial', initial_run, initial, first), ('restored', new_run, new, current)]:
        summary = files['summary.json']
        for phase, duration in times.items():
            baseline = {} if state == 'initial' else dict(
                baseline_s=old[phase], reference='c/'+prior_run, exact=True,
                equality_scope='stored trajectory metrics, gradient energies, TIM and reported HT archive digest',
                baseline_peak_gib=prior['summary.json']['peak_gib'])
            yield row('full_diagnostic', MODELS[node], run, phase, duration, **baseline,
                      archive='d', state=state, valid_tokens=sum(summary['lengths']),
                      lengths=','.join(map(str, summary['lengths'])), candidate_peak_gib=summary['peak_gib'],
                      positions_sha256=summary['files']['positions.npz'], q_digest=files['trace.json']['q_sha256'],
                      policy_rms=summary['tim']['rms']['parameter']['policy'],
                      full_sequence_calls=summary['sequence_calls'], intervals=summary['intervals'],
                      sites=summary['tim']['positions'], max_q_error=summary['replay_max_abs'])


def embedding_group(data, node, label):
    run = f'probes/gsc14-embed-{node}-{label}-01'
    files = data['d'][run]
    controls, trace, summary = files['controls.json'], files['behavior.json'], files['summary.json']
    model = MODELS[node]
    command = controls['command']
    arm = command[command.index('--arm')+1] if '--arm' in command else 'A'
    require(controls['arm'] == arm == summary['arm'] and controls['model'] == model == summary['model']
            and controls['engineering_only'] and controls['updates'] == 0, 'Unmatched embedding arm or model')
    checked = eos_trace(trace, controls['seed'], 'training', trace['semantic_id'])
    prior = data['b'][f'vectors/engineering-14-eight-{node}-01']['group_0.json']
    require(all(trace[key] == value for key, value in prior.items()), 'Embedding workload differs from prior trace')
    q = [part['q_sha256'] for part in trace['pairs']]
    require(q == summary['verified_q_sha256'] and controls['weights_sha256'] == summary['verified_weights_sha256'],
            'Changed embedding control')
    timing = {}
    comparisons = {}
    for mode in ('native', 'deterministic'):
        trials = []
        for trial in (0, 1):
            name = f'{mode}_{trial}'
            observed = files[name+'.json']
            trials.append(observed['elapsed_s'])
            require(observed == summary['runs'][name] and observed['valid_tokens'] == checked['tokens']
                    and observed['q_sha256'] == q and observed['weights_sha256'] == controls['weights_sha256']
                    and observed['tensors'] == 310 and observed['elements'] == PARAMETERS[model]
                    and valid_hash(observed['gradient_sha256']), 'Incomplete embedding VJP')
            coverage = observed['lookup_coverage']
            require(coverage['starts'] == coverage['ends'] and (coverage['starts'] > 0) == (mode == 'deterministic'),
                    'Incomplete embedding control hooks')
            if name == 'native_0':
                continue
            anchor = f'{mode}_0' if trial else 'native_0'
            delta = observed['delta']
            changed = delta['changed_tensors']
            distance = math.sqrt(math.fsum(item['delta_l2']**2 for item in changed.values()))
            different = sum(item['bit_changes'] for item in changed.values())
            identical = files[anchor+'.json']['gradient_sha256'] == observed['gradient_sha256']
            require(observed['against'] == anchor and different == delta['bit_changes']
                    and (different == 0) == identical and close(distance, delta['delta_l2'])
                    and close(distance/delta['reference_l2'], delta['rel_l2']), 'Embedding delta mismatch')
            comparisons[name] = dict(exact=identical, bit_changes=different, rel_l2=delta['rel_l2'],
                                     changed_tensors=','.join(changed), max_abs=delta['max_abs'])
        timing[mode] = mean(trials)
        require(timing[mode] == summary['timing_s'][mode] and comparisons[mode+'_1']['exact']
                == summary['full_gradient_bitwise_repeat'][mode], 'Mismatch in repeat or clock')
        common = dict(archive='d', arm=arm, label_mismatch=str(arm != label.upper()).lower(),
                      valid_tokens=checked['tokens'], q_digest=canonical(q), equality_scope='full gradient hash')
        yield row('embedding_repeat', model, run, mode, first_s=trials[0], repeat_s=trials[1],
                  **comparisons[mode+'_1'], **common)
    delta = comparisons['deterministic_0']
    change = timing['deterministic']/timing['native']-1
    require(close(change, summary['relative_time_change']) and summary['accepted'] == (
        comparisons['deterministic_1']['exact'] and delta['rel_l2'] <= 0.015625), 'Embedding gate differs')
    yield row('embedding_control', model, run, 'two_run_mean', timing['deterministic'], timing['native'],
              relative_time_change=change, **delta, **common)


def tied_segments(data):
    run = 'probes/tied17-all-01'
    files = data['d'][run]
    summary = files['summary.json']
    require(summary['initial_state'] == summary['final_state'] and len(summary['segments']) == 32,
            'Missing repeat or changed control state')
    trace = files['behavior.json']
    require(trace['pairs'] == data['d']['probes/gsc14-embed-1-a-01']['behavior.json']['pairs'],
            'Changed tied-weight replay')
    for mode in ('native', 'deterministic'):
        failed = []
        sources = set()
        for i, result in enumerate(summary['segments']):
            pair, segment = divmod(i, 8)
            record = files[f'pair_{pair}_segment_{segment}.json']
            lengths = trace['pairs'][pair]['lengths']
            require((record['pair'], record['ordinal']) == (pair, segment) == (result['pair'], result['segment'])
                    and record['lengths'] == lengths and record['interval'] == intervals(max(lengths))[segment],
                    'Changed tied-weight interval')
            first, second = record['modes'][mode]
            same = second['full_weight_bitwise_repeat']
            changes = second['against_first_in_mode']['changes']
            require(result['identical_full_weight'][mode] == same == (first['tied_rows_sha256'] == second['tied_rows_sha256'])
                    and result['changed_sources'][mode] == [list(changes)] and result['same_edge_order']
                    and first['edge_order'] == second['edge_order'] == record['modes']['native'][0]['edge_order']
                    and result['reconstruction_exact'] and first['rebuilt_delta'] is None and second['rebuilt_delta'] is None,
                    'Shared embedding reconstruction or repeat disagrees')
            if not same:
                failed.append(f'{pair}/{segment}')
                sources.update(changes)
        yield row('tied_intervals', LARGE, run, mode, archive='d', arm='A', exact=not failed,
                  equality_scope='tied embedding and head weight gradient repeats', intervals=32,
                  failed_intervals=','.join(failed), mismatches=len(failed), changed_tensors=','.join(sorted(sources)))


def checkpoint(data, node):
    model = MODELS[node]
    run = 'cpu/checkpoint/'+model
    files = data['d'][run]
    source, saved, verified = files['source.json'], files['save.json'], files['verified.json']
    prior = data['b'][f'vectors/engineering-14-eight-{node}-01']['update_A.json']
    require(source['model'] == model and source['device'] == 'cpu' and verified['verified']
            and all(verified[k] == value for k, value in source.items()) and saved == verified['save']
            and verified == data['d']['cpu/checkpoint']['summary.json'][model]
            and source['source_sha256'] == prior['checkpoint_sha256'] == saved['sha256'] == verified['reread_sha256']
            and verified['same_archive_as_source'] and verified['master'] == prior['master']
            and verified['projected'] == prior['projected'], 'Checkpoint payload or identity mismatch')
    require(prior['save_s'] == source['historical_save_s'] and prior['restore_check_s'] == source['historical_restore_s']
            and 0 < verified['reread_s'] <= verified['restore_s']
            and close(saved['save_s'], sum(saved[k] for k in ('serialization_write_and_hash_s', 'fsync_and_close_s', 'publish_s'))),
            'Checkpoint timing scope differs')
    # Historical save used the NPU-trained source. Its restore_check_s includes
    # construction of a fresh learner and hashes outside the CPU restore timer.
    return row('checkpoint_stream', model, run, 'cpu_replay', archive='d', arm='A', exact=True,
               equality_scope='serialized archive, FP32 master and BF16 projection hashes',
               checkpoint_sha256=saved['sha256'], checkpoint_bytes=saved['bytes'], save_s=saved['save_s'],
               source_hash_s=source['source_hash_s'], restore_s=verified['restore_s'], reread_s=verified['reread_s'],
               historical_save_s=prior['save_s'], historical_restore_check_s=prior['restore_check_s'],
               serialization_write_and_hash_s=saved['serialization_write_and_hash_s'],
               fsync_and_close_s=saved['fsync_and_close_s'], publish_s=saved['publish_s'])


def cpu_validation(data):
    run = 'cpu/gsc14-cpuoverlap-0-01.json'
    probe = data['d']['cpu'][run[4:]]
    status = data['d']['jobs/gsc14-cpuoverlap-0-01']['status.json']
    require(probe['device'] == 'cpu' and probe['model_updates'] == 0 and probe['vocab'] == 151936
            and status['exit_code'] == 0 and status['script_sha256'] == probe['code_sha256']
            == data['members']['jobs/gsc14-cpuoverlap-0-01/source.py'], 'Unexpected CPU probe source')
    group = data['c']['paired/paired06-one-01/receipts/2026121102/A']['measurements.json']['groups'][probe['group']]
    lengths = [item['lengths'] for item in probe['receipt']]
    counts = [max(p) for p in lengths]
    width = probe['vocab']*4
    require(lengths == [pair['lengths'] for pair in group['pair_sha256']]
            and probe['input_q_bytes'] == sum((k+15)//16*16 for k in counts)*2*width
            and probe['active_lane_q_bytes'] == group['valid_tokens']*width
            and probe['paired_q_bytes'] == sum(counts)*2*width
            and probe['reference_max_lane_copy_bytes'] == max(counts)*width
            and probe['candidate_max_lane_copy_bytes'] == min(probe['chunk'], max(counts))*width,
            'CPU workload or lane copy extent changed')
    require(all(0 <= item['max_error'] <= 2e-6 and len(item['lane_q']) == 2 and
                all(valid_hash(v) for v in (item['ids'], item['q'], *item['lane_q'])) for item in probe['receipt']),
            'Missing paired receipt')
    modes = ('reference', 'strict', 'owned', 'reseal')
    trials = probe['measurements']
    expected = [(trial, mode) for trial in range(probe['repeats']+1)
                for mode in (modes if trial%2 == 0 else reversed(modes))]
    require(expected == [(entry['trial'], entry['mode']) for entry in trials]
            and all(close(entry['ready_s']+entry['consume_s'], entry['wall_s']) for entry in trials),
            'Unexpected CPU trial order or clock')
    for phase, first in [('first', True), ('warm_median', False)]:
        for mode in modes:
            selected = [r for r in trials if r['mode'] == mode and (r['trial'] == 0) == first]
            times = {key: median(r[key] for r in selected) for key in selected[0] if key.endswith('_s')}
            if mode == 'reference':
                reference = times['wall_s']
            if not first:
                require(all(probe['summary'][mode][k] == v for k, v in times.items()), 'CPU median mismatch')
            yield row('cpu_validation', SMALL, run, phase, times.pop('wall_s'), reference,
                      archive='d', mode=mode, repeats=len(selected), valid_tokens=group['valid_tokens'],
                      threads=probe['threads'], chunk=probe['chunk'], active_bytes=probe['active_lane_q_bytes'],
                      pair_bytes=probe['paired_q_bytes'], max_lane_copy_bytes=width*(max(counts) if mode == 'reference'
                      else probe['chunk']), exact=True, equality_scope='runtime synthetic q and token receipts', **times)


def dx_trace(data):
    path = 'supervisor/gsc14-embedsuite-1-01.log'
    conflict, = [line for line in data['logs'][path] if line.startswith('FileExistsError: ')]
    yield row('dx_trace', LARGE, path, 'first_attempt', archive='d', status='OUTPUT_EXISTS', detail=conflict)
    run = 'probes/gsc14-dxtrace-1-02'
    files = data['d'][run]
    summary = files['summary.json']
    require(files['controls.json']['mode'] == 'trace' and sum(summary['widths'].values()) == summary['checked']
            and valid_hash(summary['gradient_sha256']) and summary['norm'] > 0
            and any(line.startswith('DX_DIAGNOSED trace ') for line in data['logs']['supervisor/gsc14-dxtrace-1-02.log']),
            'Missing completed dX retry')
    yield row('dx_trace', LARGE, run, 'retry', archive='d', status='PASS', norm=summary['norm'],
              checked=summary['checked'], detail=json.dumps(summary['widths'], sort_keys=True))


def collect(data):
    require(any(line.startswith('PRESSURE_OK [0, 0, 0]') for line in data['logs']['supervisor/gsc14-pressure-supervisor-01.log']),
            'Concurrent pressure workers did not finish')
    for seed in SEEDS:
        yield pressure(data, seed)
    for node in (0, 1):
        yield from diagnostics(data, node)
        yield checkpoint(data, node)
    for node, label in ((0, 'a'), (0, 'b'), (1, 'a')):
        yield from embedding_group(data, node, label)
    yield from tied_segments(data)
    yield from cpu_validation(data)
    yield from dx_trace(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--logs', type=Path, default=LOGS)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new CSV path')
    records = list(collect(load(args.logs)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(records, args.output)
    print('SUPPLEMENTAL_METRICS', len(records), args.output, hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
