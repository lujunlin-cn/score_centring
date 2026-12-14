"""Verify the remaining Dec 14 engineering comparisons from pinned archives E/F/G.

    python -B engineering/reduce_dec14_final.py --output NEW.csv

All clocks are seconds. Integrity checks cover only the evidence named in each
row. Warm medians exclude capture. A speedup below one records a slowdown.
The synthetic CPU step uses full shapes. Evaluation-overlap wall clocks exclude
replica creation and warmup. No training or remote access is needed to rebuild.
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

from reduce_dec14 import (GIB, LARGE, LOGS, MODELS, SMALL, distribution_log, row,
                          verify_distribution, write_csv)
from reduce_dec14_extra import intervals
from verify_acceleration_14 import PARAMETERS, SEEDS, canonical, close, digest, eos_trace, read_archive, require, valid_hash


PINS = {'e': 'a60b2877c0be8a81a4e16c034437b5ac38155a76ee89deb74e8310d7525164e7',
        'f': '4cb8b6fd69ab23cb4c9aaedcdcf32746324cd769a0efcf5505d5d8a89154a70b',
        'g': '60651fd1ea95ccd1c047da02d401beb72d61357438c2b80b970c004ee85d7545'}
SID = canonical([[19, 60, 65, 77], 221])
SMOKE = '75af791b955bc3af8ff7031e89c1a52f87c670076a6b9c6742f12b98157e0dee'


def load(folder=LOGS):
    result = {'stdout': {}}
    for name, pin in PINS.items():
        path = folder/f'acceleration_{name}.tar.gz'
        tables = defaultdict(list)
        result[name] = read_archive(path, pin, tables)
        hashes = {r['member']: r['sha256'] for r in tables['members']}
        with tarfile.open(path, 'r|gz') as archive:
            for member in archive:
                if member.name.startswith(('supervisor/', 'probes/gsc14-cpusgd-')) and member.name.endswith('.log'):
                    text = archive.extractfile(member).read()
                    require(digest(text) == hashes[member.name], 'Changed worker log')
                    result['stdout'][member.name] = text.decode('utf8', 'replace').splitlines()
    return result


def job(data, archive, label):
    run = 'probes/gsc14-'+label
    return run, data[archive][run], data['stdout']['supervisor/gsc14-'+label+'.log']


def evidence(files, hashes):
    require(hashes == {k: v for k, v in files['_hashes'].items() if k != 'summary.json'},
            'Missing or inconsistent evidence index')


def cache(data, archive, attempt, length):
    run, files, log = job(data, archive, f'logits-0-{attempt:02d}')
    source, summary = files['input.json'], files['summary.json']
    evidence(files, summary['evidence'])
    require(source['model'] == summary['model'] == SMALL and source['engineering_only']
            and source['updates'] == summary['training_updates'] == 0 and '--cache' in source['command']
            and source['workers'] == 1 and source['smoke_sha256'] == SMOKE
            and source['length'] == summary['length'] == length, 'Cache configuration mismatch')
    logged, measurements = distribution_log(log, SMALL, length, source['expected_q'])
    require(logged == summary['results'] and len(measurements) == 4, 'Incomplete cache log')
    restore = files['restore.json']
    require(restore == data['f']['probes/gsc14-logits-0-01']['restore.json'], 'Cache checkpoint changed')
    require(restore['arm'] == 'A' and restore['step'] == 1 and valid_hash(restore['checkpoint_sha256'])
            and restore['projected'] == logged['restored']['before'] != logged['initial']['before']
            and files['initial_reference.json']['q_site_hashes'] == files['restored_reference.json']['q_site_hashes'],
            'Cache did not exercise both policies with the same behavior')
    for state_index, state in enumerate(('initial', 'restored')):
        reference = files[f'{state}_reference.json']
        require(reference['current'] == logged[state]['before'], 'Changed current policy')
        for trial, phase in enumerate(('first', 'reuse')):
            before, after, detail = verify_distribution(files, state, phase, length)
            measured = files[f'{state}_{phase}.json']
            hits = 2*state_index + trial
            ratio = before['seconds']/after['seconds']
            require((before, after, detail) == measurements[state, phase]
                    and logged[state]['measured'][phase] == dict(**after, exact=True, speedup=ratio)
                    and measured['speedup'] == ratio, 'Inconsistent cache timer')
            require(detail['hits'] == hits and detail['misses'] == 1 and detail['workers'] == 1
                    and detail['blocks']*8 == length and detail['sites'] == 8
                    and detail['bytes'] == 2*length*151936*2, 'Unexpected cache coverage or full-vocabulary size')
            yield row('full_vocabulary_cache', SMALL, run, phase, after['seconds'], before['seconds'],
                      archive=archive, state=state, length=length, cache_hit=bool(hits), hits=hits,
                      misses=detail['misses'], cache_bytes=detail['bytes'], host_wait_s=detail['host_wait_s'],
                      baseline_peak_gib=before['peak_gib'], candidate_peak_gib=after['peak_gib'],
                      exact=True, equality_scope='9 FP64 columns x 2 lanes and 8 x 3 full probability digests',
                      q_digest=source['expected_q'], checkpoint_sha256=restore['checkpoint_sha256'] if state_index else '')


def tiles(data, size, tile):
    run, files, log = job(data, 'e', f'dw{size}-01')
    meta, summary = files['controls.json'], files['summary.json']
    require(meta['baseline'] == '32x64' and meta['candidate'] == tile and meta['model'] == SMALL
            and meta['arm'] == 'A' and meta['engineering_only'] and summary['equal']
            and meta['training_updates'] == summary['training_updates'] == 0 and summary['repeats'] == 1,
            'dW configuration changed')
    anchor = files['32x64_0.json']
    keys = ('q_sha256', 'loss_sha256', 'gradient_sha256', 'gradient_norm')
    require(all(valid_hash(anchor[key]) for key in keys[:3]) and anchor['gradient_norm'] > 0
            and anchor['gradient_sha256'] == summary['gradient_sha256'], 'Missing dW gradient reference')
    for trial, phase in enumerate(('warmup', 'measured')):
        before, after = (files[f'{name}_{trial}.json'] for name in ('32x64', tile))
        for name, item in [('32x64', before), (tile, after)]:
            require(item['tile'] == name and item['warmup'] == (trial == 0) and item['length'] == 384
                    and item['arm'] == 'A' and item['tensors'] == 310 and item['elements'] == PARAMETERS[SMALL]
                    and len(item['vjp']) == item['vjp_count'] == 8 and all(item[key] == anchor[key] for key in keys),
                    'dW VJP or complete gradient mismatch')
            if not trial:
                require(item['dw_calls'] == 6916 and 0 < item['carry_calls'] == anchor['carry_calls'] < 6916,
                        'dW warmup did not exercise the expected kernels')
            else:
                require(summary['elapsed_median_s'][name] == item['elapsed_s']
                        and summary['backward_median_s'][name] == item['backward_s'], 'Incorrect dW summary')
            require(item['elapsed_s'] == item['forward_loss_s']+item['backward_s']
                    and item['backward_s'] == item['backward_submit_s']+item['backward_drain_s']
                    and f"TILE {name} {trial} {item['elapsed_s']} {item['backward_s']} {item['gradient_sha256']}" in log,
                    'Changed dW clocks')
        if trial:
            require(summary['speedup'] == before['elapsed_s']/after['elapsed_s']
                    and summary['backward_speedup'] == before['backward_s']/after['backward_s'], 'dW ratio changed')
        yield row('dw_tile', SMALL, run, phase, after['elapsed_s'], before['elapsed_s'], archive='e',
                  arm='A', length=384, reference='32x64', mode=tile, baseline_backward_s=before['backward_s'],
                  candidate_backward_s=after['backward_s'], exact=True, equality_scope='q, loss, 310 gradient tensors',
                  q_digest=anchor['q_sha256'], gradient_sha256=anchor['gradient_sha256'])


def cpu_step(data, model):
    run = 'probes/gsc14-cpusgd-01'
    size = model.split('-')[1]
    result = data['e'][run][size+'.json']
    require(result == json.loads(''.join(data['stdout'][run+'/'+size+'.log'])) and result['model'] == size
            and result['device'] == 'cpu' and result['synthetic'] and result['full_shapes']
            and result['elements'] == PARAMETERS[model] and result['tensors'] == 310, 'Changed full-shape CPU probe')
    verified = result['verified']
    optimizer = verified['optimizer']
    group, = optimizer['param_groups']
    step = verified['step']
    require(optimizer['state'] == {} and group['params'] == list(range(310)) and group['lr'] == .01
            and group['momentum'] == group['weight_decay'] == 0 and group['foreach'] is False
            and all(valid_hash(h) for h in (result['gradient_sha256'], verified['master'], verified['bf16']))
            and step['valid_tokens'] == 12181 and all(0 < step[k] < math.inf for k in ('norm', 'delta_l2', 'bf16_changes')),
            'Missing verified SGD evidence')
    before, after = (result['timings_s'][name] for name in ('baseline', 'candidate'))
    require(len(before) == len(after) == 3 and median(before) == result['baseline_s']
            and median(after) == result['candidate_s'] and median(before)/median(after) == result['speedup'],
            'Incorrect CPU median')
    for i, (ref, trial) in enumerate(zip(before+[median(before)], after+[median(after)], strict=True)):
        yield row('synthetic_cpu_sgd', model, run, f'trial_{i}' if i < 3 else 'median', trial, ref,
                  archive='e', mode='synthetic full shapes', threads=result['threads'], tile=result['tile'],
                  gradient_sha256=result['gradient_sha256'], exact=True, **step,
                  equality_scope='runtime FP32 master, BF16 projection, SGD state and step receipt')


def embedding(data):
    run, files, log = job(data, 'f', 'embed-0-b-02')
    meta, summary, trace = files['controls.json'], files['summary.json'], files['behavior.json']
    require(meta['engineering_only'] and meta['updates'] == 0 and meta['arm'] == summary['arm'] == 'B'
            and meta['command'][-2:] == ['--arm', 'B'] and meta['model'] == summary['model'] == SMALL
            and trace['source_sha256'] == SMOKE and trace['seed'] == meta['seed'] == SEEDS[0],
            'Missing actual B control')
    verified = eos_trace(trace, SEEDS[0], 'training', SID)
    q = [pair['q_sha256'] for pair in trace['pairs']]
    paired = data['e'][f'paired/paired06-tri-01/receipts/{SEEDS[0]}/B']['sampled_00.json']
    require(q == summary['verified_q_sha256'] == [p['q'] for p in paired['pair_sha256']]
            and verified['tokens'] == summary['valid_tokens'] == paired['valid_tokens']
            and meta['weights_sha256'] == summary['verified_weights_sha256'], 'B rollout or weights changed')
    anchor = files['native_0.json']['gradient_sha256']
    require(valid_hash(anchor), 'Invalid B gradient digest')
    times = {}
    for mode in ('native', 'deterministic'):
        times[mode] = []
        for i in range(2):
            key = f'{mode}_{i}'
            item = files[key+'.json']
            coverage = item['lookup_coverage']
            require(item == summary['runs'][key] and item['gradient_sha256'] == anchor
                    and item['weights_sha256'] == meta['weights_sha256'] and item['q_sha256'] == q
                    and item['tensors'] == 310 and item['elements'] == PARAMETERS[SMALL]
                    and item['valid_tokens'] == verified['tokens'] and coverage['starts'] == coverage['ends']
                    and (coverage['starts'] > 0) == (mode == 'deterministic'), 'B gradient or hook coverage changed')
            if key != 'native_0':
                delta = item['delta']
                require(item['against'] == (mode+'_0' if i else 'native_0') and not delta['changed_tensors']
                        and all(delta[field] == 0 for field in ('rel_l2', 'delta_l2', 'max_abs', 'bit_changes')),
                        'Inconsistent B repeat deltas')
            require(any(line.startswith(f"EMBED_GROUP {SMALL} {key} {item['elapsed_s']} {anchor} ") for line in log),
                    'Missing B receipt')
            times[mode].append(item['elapsed_s'])
        require(summary['full_gradient_bitwise_repeat'][mode] and summary['timing_s'][mode] == mean(times[mode]),
                'B repeat summary differs')
    before, after = times['native'], times['deterministic']
    change = mean(after)/mean(before)-1
    require(summary['accepted'] and summary['deterministic_vs_native'] == files['deterministic_0.json']['delta']
            and close(summary['relative_time_change'], change), 'B control acceptance differs')
    for phase, a, b in [('trial_0', before[0], after[0]), ('trial_1', before[1], after[1]),
                        ('two_run_mean', mean(before), mean(after))]:
        yield row('embedding_control', SMALL, run, phase, b, a, archive='f', arm='B', reference='native',
                  mode='deterministic', gradient_sha256=anchor, q_digest=canonical(q), valid_tokens=verified['tokens'],
                  exact=True, equality_scope='same training group and full 310-tensor gradient across all four passes')


def linked(data, label, purpose):
    run, files, log = job(data, 'e', f'link-1-{label}-01')
    meta, summary = files['input.json'], files['summary.json']
    evidence(files, summary['files'])
    modes = ['current', 'copy', 'stream']
    require(meta['engineering_only'] and meta['training_updates'] == summary['training_updates'] == 0
            and meta['model'] == summary['model'] == LARGE and meta['modes'] == modes and meta['semantic_id'] == SID
            and meta['smoke_sha256'] == SMOKE and summary['workload'] == files['workload.json'], 'Bad linked inputs')
    trace = files['pass_0_current.json']['trace']
    checked = eos_trace(trace, meta['seed'], purpose, SID)
    require(meta['seeds'] == trace['seeds'] and (purpose == 'training') == valid_hash(meta['archive_sha256']),
            'Linked seed or original reference differs')
    steps = sum(p['steps'] for p in trace['pairs'])
    q_bytes = steps*2*151936*4
    require(summary['workload']['full_fp32_q_d2h_gib'] == q_bytes/GIB, 'Incorrect FP32 q byte count')
    observed = [json.loads(line.split(' ', 3)[3]) for line in log if line.startswith('LINKED_MEASURED ')]
    modes_log = [json.loads(line.split(' ', 1)[1]) for line in log if line.startswith('LINKED_SUMMARY ')]
    require(observed == summary['measurements'] and len(observed) == 12 and modes_log == [summary['summary']],
            'Linked timing log differs')
    trials = {mode: [] for mode in modes}
    peaks = {mode: [] for mode in modes}
    for entry in observed:
        mode, i = entry['mode'], entry['pass_index']
        item = files[f'pass_{i}_{mode}.json']
        seconds = item['seconds']
        require(i == len(trials[mode]) and item['mode'] == mode and item['trace'] == trace and entry['exact']
                and seconds == entry['seconds'] and 0 < seconds < math.inf and item['detail'] == entry['detail']
                and entry['peak_gib'] == item['peak_bytes']/GIB and entry['tokens'] == checked['tokens']
                and entry['tokens_per_s'] == checked['tokens']/seconds, 'Changed linked sample or timing')
        if mode != 'current':
            # The transfer includes an int64 token per position and lane in addition to the FP32 q rows.
            require(item['detail']['capture'] == (i == 0) and item['detail']['d2h_bytes'] == q_bytes+steps*2*8,
                    'Incorrect linked capture or D2H count')
        trials[mode].append(seconds)
        peaks[mode].append(entry['peak_gib'])
    for mode in modes:
        require(len(trials[mode]) == 4, 'Missing linked trial')
        stats = summary['summary'][mode]
        seconds = median(trials[mode][1:])
        require(stats['repeats'] == 3 and stats['median_s'] == seconds
                and stats['speedup_vs_current'] == median(trials['current'][1:])/seconds
                and stats['peak_gib'] == max(peaks[mode][1:])
                and close(stats['tokens_per_s'], 3*checked['tokens']/sum(trials[mode][1:])), 'Bad linked median')
    for mode in ('copy', 'stream'):
        for phase, indices in [('capture', [0]), ('warm_1', [1]), ('warm_2', [2]), ('warm_3', [3]),
                               ('warm_median', [1, 2, 3])]:
            ref = median(trials['current'][i] for i in indices)
            candidate = median(trials[mode][i] for i in indices)
            yield row('linked_sampling', LARGE, run, phase, candidate, ref, archive='e', seed=meta['seed'],
                      reference='current', mode=mode, purpose=purpose, repeats=len(indices),
                      valid_tokens=checked['tokens'], q_digest=canonical([p['q_sha256'] for p in trace['pairs']]),
                      q_bytes=q_bytes, total_d2h_bytes=q_bytes+steps*2*8,
                      baseline_peak_gib=max(peaks['current'][i] for i in indices),
                      candidate_peak_gib=max(peaks[mode][i] for i in indices),
                      exact=True, equality_scope='same-purpose tokens, stop, q, grade, advantage and RNG trace')


def evaluation(record):
    trace, hashes = record['trace'], record['hashes']
    raw = json.dumps(trace, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()+b'\n'
    require(hashes['trace'] == digest(raw) and record['seed'] == SEEDS[0] and trace['semantic_id'] == SID
            and trace['width'] == 2 and trace['rewards'] == [o['reward'] for o in trace['outcomes']]
            and trace['q_sha256'] == canonical([o['q_sha256'] for o in trace['outcomes']]), 'Evaluation trace changed')
    pairs = [dict(token_sha256=p['ids'], q_sha256=p['q'], lengths=p['lengths'],
                  steps=16*((max(p['lengths'])+15)//16)) for p in hashes['parts']]
    check = eos_trace(dict(trace, pairs=pairs, max_error=trace['row_error']), record['seed'], 'evaluation', SID)
    require(check['tokens'] == trace['valid_tokens'], 'Evaluation token denominator changed')
    return check


def diagnostic(trace, result, ht):
    arrays, gradients = result['probability_hashes'], result['gradients']
    require(len(result['trajectories']) == 2 and gradients['sum_energy'] > 0, 'Invalid paired energy')
    sequence, keys = [], set()
    for lane, item in enumerate(result['trajectories']):
        n, out = trace['lengths'][lane], trace['outcomes'][lane]
        require(item['response_tokens'] == len(out['tokens']) == len(item['log_ratios']) == n
                and item['reward'] == out['reward'] == trace['rewards'][lane]
                and canonical(out['tokens']) == out['token_sha256'] and 0 <= item['max_numerical_error'] <= 2e-6
                and item['full_energy'] > 0 and item['raw_full_energy'] > 0
                and item['paired_energy_delta'] == item['full_energy']-item['raw_full_energy'],
                'Changed diagnostic trajectory')
        if not ht:
            require(not trace['sites'][lane] and 'positions' not in item, 'Unexpected local points')
            continue
        for score in ('raw', 'centered'):
            sequence.append(dict(lane=lane, score=score, length=n, intervals=intervals(n), gradient_calls=8))
        points = item['positions']
        local = math.fsum(p['local_energy']*p['ht_weight'] for p in points)
        require(len(points) == 4 and [[p['position'], p['ht_weight']] for p in points] == trace['sites'][lane]
                and sum(p['ht_weight'] for p in points) == n and local == item['local_energy_ht']
                and item['full_energy']-local == item['cross_energy_ht'], 'HT estimates differ')
        keys.update(f"{lane}_{p['position']}_{kind}" for p in points for kind in ('p', 'p0', 'repeat', 'q'))
    require(arrays.keys() == keys and all(map(valid_hash, arrays.values())), 'Missing site probability digests')
    if ht:
        require(gradients['sequence'] == sequence and gradients['tensors'] == 310
                and gradients['elements'] == PARAMETERS[LARGE], 'Incomplete sequence VJP coverage')


def overlap(data, ht):
    run, files, log = job(data, 'g', f'packdiag-1-0{2 if ht else 1}')
    meta, summary = files['input.json'], files['summary.json']
    trace, parity = files['trace.json'], files['parity.json']
    release = data['e']['releases/6837ca7']
    require(meta['model'] == LARGE and meta['engineering_only'] and meta['training_updates'] == 0
            and meta['with_sites'] == ht and not meta['shared'] and meta['seeds'] == [SEEDS[0]]
            and all(summary[k] == v for k, v in meta.items()) and len(summary['comparisons']) == 2
            and meta['released_commit'] == release['release.json']['commit']
            and meta['release_sha256'] == release['_hashes']['release.json']
            and meta['evaluated_sha256'] == meta['checkpoint']['projected'] != meta['initial_sha256']
            and parity['exact'] and parity['lengths'] == trace['lengths'] and trace['semantic_id'] == SID,
            'Changed overlap probe or input identity')
    comparison_log = [ast.literal_eval(line.split(' ', 1)[1]) for line in log if line.startswith('SCHEDULE_COMPARISON ')]
    require(comparison_log == summary['comparisons'], 'Overlap supervisor clock mismatch')
    anchor = files['0_serial.json']
    if ht:
        control = data['g']['probes/gsc14-packdiag-1-01']
        plain = control['0_serial.json']
        require(meta['checkpoint'] == control['input.json']['checkpoint'] and parity == control['parity.json']
                and dict(trace, sites=[[], []]) == control['trace.json'] and plain['evaluations'] == anchor['evaluations'],
                'HT control changed checkpoint or trajectories')
        for left, right in zip(plain['diagnostic']['trajectories'], anchor['diagnostic']['trajectories'], strict=True):
            require(all(right[k] == value for k, value in left.items()), 'HT control changed sequence statistics')
    diagnostic(trace, anchor['diagnostic'], ht)
    ev, = anchor['evaluations']
    checked = evaluation(ev)
    for i, comparison in enumerate(comparison_log):
        before, after = files[f'{i}_serial.json'], files[f'{i}_concurrent.json']
        for mode, item in [('serial', before), ('concurrent', after)]:
            require(canonical(item['diagnostic']) == canonical(anchor['diagnostic'])
                    and item['evaluations'] == anchor['evaluations'], 'Overlap changed trajectory, q or gradient metrics')
            clock, peak = item['timing'], item['peak_gib']
            require(0 <= clock['overlap_s'] <= min(clock['diagnostic_s'], clock['evaluation_s'])
                    and (clock['overlap_s'] > 0) == (mode == 'concurrent')
                    and clock['wall_s'] >= clock['diagnostic_s'] + clock['evaluation_s'] - clock['overlap_s']
                    and len(peak) == 2 and min(peak) > 0 and f'EVALUATION_LANE {i} {mode} {clock} {peak}' in log,
                    'Invalid diagnostic and evaluation clocks')
        a, b = before['timing'], after['timing']
        require(comparison['exact'] and comparison['speedup'] == a['wall_s']/b['wall_s']
                and comparison['elapsed_saved_s'] == a['wall_s']-b['wall_s'], 'Overlap comparison differs')
        yield row('evaluation_overlap', LARGE, run, f'trial_{i}', b['wall_s'], a['wall_s'], archive='g',
                  state='restored', reference='serial', mode='concurrent', seed=ev['seed'], with_ht=ht,
                  diagnostic_tokens=sum(trace['lengths']), valid_tokens=checked['tokens'],
                  q_digest=ev['trace']['q_sha256'], checkpoint_sha256=meta['checkpoint']['checkpoint_sha256'],
                  baseline_diagnostic_s=a['diagnostic_s'], candidate_diagnostic_s=b['diagnostic_s'],
                  baseline_evaluation_s=a['evaluation_s'], candidate_evaluation_s=b['evaluation_s'],
                  overlap_s=b['overlap_s'], saved_s=comparison['elapsed_saved_s'],
                  replica_load_s=meta['replica_load_s'], replica_copy_and_check_s=meta['replica_copy_and_check_s'],
                  learner_eval_warmup_s=meta['learner_eval_warmup_s'], replica_eval_warmup_s=meta['replica_eval_warmup_s'],
                  baseline_peak_gib=max(before['peak_gib']), candidate_peak_gib=max(after['peak_gib']), exact=True,
                  equality_scope='evaluation tokens, q, grades and full diagnostic outputs across both repeats')


def collect(data):
    for archive, attempt, length in [('f', 3, 128), ('f', 1, 512), ('g', 2, 1024)]:
        yield from cache(data, archive, attempt, length)
    for size, tile in [(64, '64x64'), (128, '32x128')]:
        yield from tiles(data, size, tile)
    yield from embedding(data)
    for model in MODELS:
        yield from cpu_step(data, model)
    for ht in (False, True):
        yield from overlap(data, ht)
    for label, purpose in [('diag', 'diagnostic'), ('eval', 'evaluation'), ('train', 'training')]:
        yield from linked(data, label, purpose)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--logs', type=Path, default=LOGS)
    parser.add_argument('--output', type=Path, required=True, help='A new CSV file')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new CSV path')
    records = list(collect(load(args.logs)))
    write_csv(records, args.output)
    print('ENGINEERING_FINAL', len(records), args.output, hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
