"""Verify an indexed single-host engineering tarball without loading torch or extracting files.

    python -B engineering/verify_single_host.py FILE.tar.gz --paired logs/acceleration_e.tar.gz [--csv NEW.csv]

Reports verify receipts and timings. Original q and parameter tensors remain on the NPU host.
PASS requires all 23 cases, the pinned dual-host control, and exact prefetch pairs.
Missing coverage is PARTIAL. A failed current case or comparison is FAILED (exit 1).
Archived failed-* attempts remain visible alongside the current verification.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
from statistics import median
import tarfile


SEEDS = (2026121102, 2026121103, 2026121104)
SMALL, LARGE = 'Qwen3-0.6B', 'Qwen3-1.7B'
CONTROL_PIN = 'a60b2877c0be8a81a4e16c034437b5ac38155a76ee89deb74e8310d7525164e7'
# Number of groups, within-step lookahead. Only tr01 executes SGD.
TRAINING = {'pre01': (3, 1), 'pre02': (3, 2), 'tr01': (8, 2)}
EXPECTED = {f'{stage}/case{i}' for stage in ('copy01', 'verl01') for i in range(4)}
EXPECTED.update(f'{stage}/{seed}' for stage in (*TRAINING, 'diag07', 'diag17') for seed in SEEDS)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def checked_dict(items):
    result = dict(items)
    require(len(result) == len(items), 'Duplicate JSON key')
    return result


def canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def valid(pin):
    return isinstance(pin, str) and re.fullmatch('[0-9a-f]{64}', pin) is not None


def positive(seconds):
    return type(seconds) in (int, float) and 0 < seconds < math.inf


def read_archive(path, expected):
    observed, payload = {}, {}
    with path.open('rb') as stream:
        sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        require(expected is None or sha == expected, 'Archive SHA-256 mismatch')
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode='r|gz') as archive:
            for member in archive:
                name = member.name
                parts = PurePosixPath(name)
                require(member.isfile() and name not in observed and '\\' not in name and name == str(parts)
                        and not parts.is_absolute() and '..' not in parts.parts, f'Invalid or duplicate member {name}')
                raw = archive.extractfile(member).read()
                require(len(raw) == member.size, f'Truncated member {name}')
                observed[name] = (len(raw), hashlib.sha256(raw).hexdigest())
                if name.endswith('.json') and (not name.startswith('failed') or name.endswith('/failure.json')):
                    payload[name] = json.loads(raw, object_pairs_hook=checked_dict)
    index = payload.pop('index.json')
    observed.pop('index.json')
    entries = index['files']
    require(entries and observed.keys() == entries.keys(), 'Incomplete or changed archive index')
    for name, entry in entries.items():
        require(observed[name] == (entry['size'], entry['sha256']), f'Index mismatch for {name}')
    return sha, entries, payload


def tracing(trace, seed, purpose, semantic_id, parts):
    """Validate token receipts, probabilities, and all four paired RNG substreams."""
    outcomes = trace['outcomes']
    seeds = [int(digest([seed, purpose, semantic_id, i])[:16], 16) & ((1 << 63) - 1) for i in range(0, 8, 2)]
    require(len(outcomes) == 8 and len(parts) == 4 and seeds == trace['seeds'], 'Unexpected group size or seeds')
    require(0 <= trace.get('max_error', trace.get('row_error')) <= 2e-6, 'Invalid q row')
    lengths, rewards = [], []
    for row in outcomes:
        ids = row['tokens']
        require(1 <= len(ids) <= 1024 and all(type(i) is int and 0 <= i < 151936 for i in ids)
                and 151645 not in ids[:-1] and (len(ids) == 1024 or ids[-1] == 151645)
                and row['truncated'] == (ids[-1] != 151645) and digest(ids) == row['token_sha256']
                and valid(row['q_sha256']), 'Invalid tokens, EOS or q digest')
        require(row['reward'] == int(row['reason'] == row['detail'] == 'correct'), 'Inconsistent reward')
        lengths.append(len(ids))
        rewards.append(row['reward'])
    require(trace['advantages'] == [2*r - sum(rewards)/4 for r in rewards], 'Group centering mismatch')
    if 'rewards' in trace:
        require(rewards == trace['rewards'] and sum(lengths) == trace['valid_tokens']
                and digest([r['q_sha256'] for r in outcomes]) == trace['q_sha256'], 'Trace summary mismatch')
    for i, part in enumerate(parts):
        lanes = lengths[2*i:2*i+2]
        require(part['lengths'] == lanes and valid(part.get('q_sha256', part.get('q')))
                and valid(part.get('token_sha256', part.get('ids'))), 'Incomplete paired digests')
        if 'steps' in part:
            require(part['steps'] == 16*((max(lanes)+15)//16), 'Wrong EOS block')
    return sum(lengths)


def transfer(mode, stats, parts):
    if mode == 'current' or mode == 'fused':
        return
    steps = [16*((max(pair['lengths'])+15)//16) for pair in parts]
    require(stats['d2h_bytes'] == sum(steps)*2*(151936*4+8) and stats['chunks'] == sum((s+63)//64 for s in steps)
            and stats.get('verl_offload', False) == (mode == 'verl'), 'Wrong transfer size or backend')


def comparison(case, label, base, candidate):
    require(positive(base) and positive(candidate), f'Invalid timing {case}/{label}')
    return dict(case=case, metric=label, baseline_s=base, candidate_s=candidate, speedup=base/candidate,
                saved_s=base-candidate, status='PASS')


def sampling(case, files, hashes, rows):
    config, summary = files['input.json'], files['summary.json']
    modes = config['modes']
    expected = {'current', 'copy'} if case.startswith('copy') else {'current', 'copy', 'verl'}
    seed = config['seed']
    purpose = 'evaluation' if case.endswith('case3') else 'training'
    require(len(modes) == len(expected) and set(modes) == expected and seed == SEEDS[int(case[-1])%3]
            and config['model'] == summary['model'] == SMALL and summary['training_updates'] == config['training_updates'] == 0,
            'Invalid sampling controls')
    ref = files['pass_0_current.json']['trace']
    count = tracing(ref, seed, purpose, config['semantic_id'], ref['pairs'])
    require(ref['seeds'] == config['seeds'] and summary['workload'] == files['workload.json'], 'Workload mismatch')
    require(summary['files'] == {n: pin for n, pin in hashes.items() if n != 'summary.json'}, 'Changed input or pass')
    timings = {m: [] for m in modes}
    measured = summary['measurements']
    require(len(measured) == 3*len(modes) and set(summary['summary']) == expected, 'Missing sampler repeat')
    for i, row in enumerate(measured):
        repeat, pos = divmod(i, len(modes))
        mode = modes[pos] if repeat % 2 == 0 else modes[-pos-1]
        sample = files[f'pass_{repeat}_{mode}.json']
        seconds = sample['seconds']
        transfer(mode, sample['detail'], ref['pairs'])
        require(sample['trace'] == ref and sample['mode'] == row['mode'] == mode and row['exact'] is True
                and row['pass_index'] == repeat and row['detail'] == sample['detail'] and row['tokens'] == count
                and positive(seconds) and seconds == row['seconds'] and row['tokens_per_s'] == count/seconds
                and positive(sample['peak_bytes']) and row['peak_gib'] == sample['peak_bytes']/(1 << 30),
                f'Trace or clock mismatch {repeat}/{mode}')
        if repeat:
            timings[mode].append(row)
    medians = {m: median(row['seconds'] for row in times) for m, times in timings.items()}
    for mode, times in timings.items():
        report = summary['summary'][mode]
        require(report['repeats'] == 2 and report['median_s'] == medians[mode]
                and report['tokens_per_s'] == 2*count/sum(r['seconds'] for r in times)
                and report['peak_gib'] == max(r['peak_gib'] for r in times)
                and report['speedup_vs_current'] == medians['current']/medians[mode], 'Incorrect timing summary')
        if mode != 'current':
            rows.append(comparison(case, mode, medians['current'], medians[mode]))
    return dict(model=config['model'], seed=seed, purpose=purpose, tokens=count, trace_sha256=digest(ref),
                warm_median_s=medians)


def recovery(files, hashes, update, stats, arms):
    require(files['restored.json'] == stats and stats['optimizer_verified'] is True and positive(stats['save_s'])
            and positive(stats['restore_s']), 'Incomplete recovery')
    for key in ('master_sha256', 'bf16_sha256'):
        require(set(stats[key]) == set(arms) and all(valid(h) for h in stats[key].values()), f'Invalid {key}')
    require(files['logs/update_01.json'] == update and set(update['arms']) == set(arms), 'Incomplete update')
    index = files['checkpoints/step_01.json']
    identity = digest([files['input.json'], files['schedule.json']])
    require(set(index) == set(arms), 'Unexpected checkpoint arms')
    for arm in arms:
        info, entry = update['arms'][arm], index[arm]
        require(info['valid_tokens'] == update['valid_tokens'] and positive(info['norm'])
                and positive(info['delta_l2']) and info['bf16_changes'] > 0, f'Invalid SGD update {arm}')
        metadata = dict(identity=identity, step=1, arm=arm, traces=[hashes['logs/update_01.json']])
        require(entry['metadata'] == metadata and valid(entry['sha256']) and entry['bf16'] == stats['bf16_sha256'][arm]
                and re.fullmatch(f'step_01_[a-f0-9]{{32}}/{arm}\\.pt', entry['path']), f'Checkpoint mismatch {arm}')


def training(case, files, hashes):
    config, summary = files['input.json'], files['summary.json']
    seed = int(case.split('/')[-1])
    model = config['model']
    arms = ['A', 'B']
    stage = case.split('/')[0]
    full = stage == 'tr01'
    n, depth = TRAINING[stage]
    require(model == SMALL and config['arms'] == arms and config['split'] == 'author_smoke'
            and config['mode'] == 'verl'
            and config['group_size'] == 8 and config['width'] == 2 and config['seed'] == seed
            and config['prefetch'] == depth and summary['steps'] == int(full) and config['groups'] == n
            and summary['replayed'] == n and len(summary['timings']) == n and len(files['schedule.json']) == n
            and all(summary[k] == config[k] for k in ('seed', 'model', 'groups', 'mode', 'prefetch')),
            'Mismatched training configuration')
    update = summary['update']
    pins, probs, groups = [], [], []
    tokens = mixed = correct = 0
    for pos, (timing, plan) in enumerate(zip(summary['timings'], files['schedule.json'], strict=True)):
        key = f'group_{pos:03d}.json'
        trace, pairs = files['logs/'+key], files['pairs/'+key]
        sid = trace['semantic_id']
        expected = dict(index=0, semantic_id=sid, engineering_seed=seed+3*pos)
        require(plan == expected and trace['step'] == 1 and trace['position'] == pos and trace['width'] == 2
                and trace['prompt'] == files['logs/group_000.json']['prompt'] and sid == files['schedule.json'][0]['semantic_id']
                and pairs['trace'] == hashes['logs/'+key], f'Unexpected training group {pos}')
        count = tracing(trace, plan['engineering_seed'], 'training', sid, pairs['parts'])
        transfer(config['mode'], timing['backend'], pairs['parts'])
        active = len(set(trace['rewards'])) > 1
        require(timing == files[f'timing_{pos}.json'] and timing['group'] == pos and timing['tokens'] == count
                and timing['rewards'] == trace['rewards'] and set(timing['backward_s']) == (set(arms) if active else set())
                and all(positive(t) for t in timing['backward_s'].values()) and positive(timing['sampling_s'])
                and 0 <= timing['wait_s'] < math.inf, f'Group timing mismatch {pos}')
        tokens += count
        correct += sum(trace['rewards'])
        mixed += int(active)
        pins.append(pairs['trace'])
        probs.append(trace['q_sha256'])
        groups.append(hashes['pairs/'+key])
    totals = dict(model=model, seed=seed, prompt_groups=n, responses=8*n, valid_tokens=tokens, correct=correct,
                  mixed_groups=mixed, groups_sha256=pins, q_sha256=digest(probs), elapsed_s=summary['training_s'])
    require(mixed and all(update[k] == v for k, v in totals.items()) and positive(summary['replay_s'])
            and 0 < summary['sampling_backward_s'] <= summary['training_s'] < summary['elapsed_s'] < math.inf,
            'Training totals or clocks disagree')
    gradients = {}
    if full:
        require(positive(summary['sgd_s']) and summary['sgd_s'] == summary['training_s']-summary['sampling_backward_s'],
                'Incorrect SGD clock')
        recovery(files, hashes, update, summary['recovery'], arms)
    else:
        require(summary['sgd_s'] is None and summary['recovery'] is None and not update['arms']
                and 'logs/update_01.json' not in files and 'restored.json' not in files, 'Unexpected prefetch SGD')
        for arm in arms:
            grad = files[f'backward_{arm}.json']
            require(valid(grad['gradient_sha256']) and positive(grad['norm']), f'Invalid prefetch gradient {arm}')
            gradients[arm] = dict(gradient_sha256=grad['gradient_sha256'], norm=grad['norm'])
    first = summary['timings'][:3]
    wait = sum(r['wait_s'] for r in first)
    backward = sum(sum(r['backward_s'].values()) for r in first)
    return dict(model=model, seed=seed, mode=config['mode'], prefetch=depth, tokens=tokens, groups=n, mixed=mixed,
                correct=correct, steps=int(full), arms=update['arms'], replayed=n, recovery_verified=full,
                training_s=summary['training_s'], wall_s=summary['elapsed_s'], first_three_wait_s=wait,
                sampling_backward_s=summary['sampling_backward_s'], first_three_backward_s=backward,
                first_three_pairs_sha256=digest(groups[:3]), first_three_trace_sha256=digest(pins[:3]),
                first_three_q_sha256=digest(probs[:3]), gradients=gradients, recovery=summary['recovery'])


def check_diagnostic(result, lengths):
    actual = result['diagnostic']
    gradients = actual['gradients']
    records = actual['trajectories']
    require(len(gradients['sequence']) == 4 and len(records) == len(lengths) == 2
            and positive(gradients['elements']) and positive(gradients['tensors']), 'Missing sequence gradients')
    keys = set()
    for i, row in enumerate(gradients['sequence']):
        require(row['lane'] == i//2 and row['length'] == lengths[i//2] and row['score'] == ('raw', 'centered')[i%2]
                and row['gradient_calls'] == len(row['intervals']) == 8, 'Invalid sequence VJP coverage')
    for i, row in enumerate(records):
        sites = row['positions']
        require(row['response_tokens'] == lengths[i] and len(sites) == 4 and 0 <= row['max_numerical_error'] <= 2e-6
                and sum(p['ht_weight'] for p in sites) == lengths[i] and positive(row['full_energy'])
                and positive(row['raw_full_energy']), 'Incomplete local or full gradient measurements')
        energy = math.fsum(p['ht_weight']*p['local_energy'] for p in sites)
        require(positive(energy) and row['local_energy_ht'] == energy
                and row['cross_energy_ht'] == row['full_energy']-energy,
                'Inconsistent energy decomposition')
        keys.update(f"{i}_{p['position']}_{label}" for p in sites for label in ('q', 'p0', 'p', 'repeat'))
    probabilities = actual['probability_hashes']
    require(len(keys) == 32 and keys == set(probabilities) and all(map(valid, probabilities.values())),
            'Missing HT probability receipts')


def diagnostics(case, files, rows):
    config, summary = files['input.json'], files['summary.json']
    overlap = case.startswith('diag17')
    trials = [('A', 0), ('A', 1)] if overlap else [('A', 0), ('B', 0)]
    require(config['model'] == (LARGE if overlap else SMALL) and config['seed'] == int(case.split('/')[-1])
            and config['split'] == 'author_smoke' and config['training_updates'] == 0
            and all(summary[k] == v for k, v in config.items()), 'Diagnostic identity mismatch')
    previous = None
    cache_size = None
    for i, ((arm, trial), entry) in enumerate(zip(trials, summary['comparisons'], strict=True)):
        ref, cand = (files[f'{arm}_{trial}_{mode}.json'] for mode in ('reference', 'candidate'))
        require(canonical(ref['diagnostic']) == canonical(cand['diagnostic']) and ref['evaluations'] == cand['evaluations'],
                'Changed full gradients, evaluation or HT outputs')
        check_diagnostic(ref, config['lengths'])
        source, target = ref['timing'], cand['timing']
        detail = comparison(case, f"{config['comparison']}_{arm}_{trial}", source['wall_s'], target['wall_s'])
        require(entry['arm'] == arm and entry['trial'] == trial and entry['exact'] is True
                and entry['baseline_s'] == detail['baseline_s'] and entry['candidate_s'] == detail['candidate_s']
                and entry['speedup'] == detail['speedup'] and entry['elapsed_saved_s'] == detail['saved_s']
                and all(entry[k] == cand[k] for k in ('cache_hits', 'cache_misses', 'cache_bytes')),
                'Inconsistent diagnostic comparison')
        if overlap:
            require(source['overlap_s'] == 0 < target['overlap_s'] <= min(target['diagnostic_s'], target['evaluation_s']),
                    'Missing concurrent interval')
            record, = ref['evaluations']
            trace = record['trace']
            tracing(trace, config['seed'], 'evaluation', trace['semantic_id'], record['hashes']['parts'])
            trace_hash = hashlib.sha256(canonical(trace)+b'\n').hexdigest()
            require(record['seed'] == config['seed'] and record['hashes']['trace'] == trace_hash
                    and (previous is None or record == previous), 'Changed evaluation receipt')
            previous = record
        else:
            if i == 0:
                cache_size = cand['cache_bytes']
            require(not ref['evaluations'] and ref['cache_hits'] == 0 and ref['cache_misses'] == i
                    and ref['cache_bytes'] == i*cache_size and entry['cache_hits'] == i and entry['cache_misses'] == 1
                    and 0 < entry['cache_bytes'] == cache_size <= 80 << 30, 'Missing cross-arm cache reuse')
        rows.append(detail)
    return dict(model=config['model'], seed=config['seed'], comparison=config['comparison'], lengths=config['lengths'],
                trials=len(trials), elapsed_s=summary['elapsed_s'], cache_bytes=cache_size)


def paired_reference(files, paired, count):
    """Compare against the indexed dual-host smoke run, including all masked lanes."""
    config = files['input.json']
    seed = config['seed']
    base = 'paired/paired06-tri-01'
    path = f'{base}/cases/{SMALL}/{seed}'
    for i in range(count):
        key = f'group_{i:03d}.json'
        require(paired[f'{path}/logs/{key}'] == files[f'logs/{key}'], f'Original group {i} mismatch')
        for arm in ('A', 'B'):
            require(paired[f'{base}/receipts/{seed}/{arm}/{key}'] == files[f'pairs/{key}'],
                    f'Original paired receipt mismatch {i}/{arm}')
    reference = paired[path+'/engineering_summary.json']
    if count == 8:
        require(reference['valid_tokens'] == files['summary.json']['update']['valid_tokens']
                and paired[path+'/logs/update_01.json']['arms'] == files['logs/update_01.json']['arms'],
                'Dual-host SGD statistics differ')
        for arm, entry in reference['arms'].items():
            for key in ('master_sha256', 'bf16_sha256'):
                prior = entry['recovery'][key]
                current = files['restored.json'][key][arm]
                require(prior == current, f'Changed {arm} {key} from {prior} to {current}')
    return reference['training_s']


def compare_prefetch(reports, rows, errors):
    """Compare only matching runs with three groups, no SGD and the same RNG schedule."""
    pairs = {}
    for seed in SEEDS:
        left, right = f'pre01/{seed}', f'pre02/{seed}'
        if left not in reports or right not in reports:
            continue
        baseline, candidate = reports[left], reports[right]
        fields = ('model', 'mode', 'seed', 'first_three_trace_sha256', 'first_three_q_sha256',
                  'first_three_pairs_sha256')
        checks = {k: baseline[k] == candidate[k] for k in fields}
        for arm in ('A', 'B'):
            for key in ('norm', 'gradient_sha256'):
                checks[f'{arm}_{key}'] = baseline['gradients'][arm][key] == candidate['gradients'][arm][key]
        mismatches = [k for k, same in checks.items() if not same]
        status = 'FAILED' if mismatches else 'PASS'
        if mismatches:
            errors[f'prefetch/{seed}'] = 'Changed ' + ', '.join(mismatches)
        pairs[str(seed)] = dict(status=status, baseline=left, candidate=right, checks=checks)
        for field, metric in (('first_three_wait_s', 'first_three_wait'),
                              ('sampling_backward_s', 'three_group_sampling_backward')):
            a, b = baseline[field], candidate[field]
            rows.append(dict(case=right, metric=metric, baseline_s=a, candidate_s=b,
                             speedup=a/b if b else None, saved_s=a-b, status=status))
    return pairs



def independent_replay(entries, data, paired, control_entries):
    """Cross-check fresh NPU recovery against the server CPU audit and both original arms."""
    folder = 'replay01/'
    if folder+'independent.json' not in data:
        return {}
    require(paired is not None, 'Independent replay requires the paired control')
    receipt = data[folder+'independent.json']
    report = {}
    for seed in SEEDS:
        base = f'{folder}{seed}/'
        source = f'tr01/{seed}/'
        prior = f'paired/paired06-tri-01/cases/{SMALL}/{seed}/'
        config = data[base+'input.json']
        out = data[base+'summary.json']
        update = data[source+'logs/update_01.json']
        reference = paired[prior+'engineering_summary.json']
        require(config['seed'] == seed == out['seed'] and out['engineering_only'] and out['model'] == SMALL
                and config['schedule'] == data[source+'schedule.json'] == paired[prior+'schedule.json']
                and config['reference_summary_sha256'] == control_entries[prior+'engineering_summary.json']['sha256'],
                'Changed replay identity or schedule')
        files = {name[len(base):]: row['sha256'] for name, row in entries.items()
                 if name.startswith(base) and name != base+'summary.json' and name.endswith('.json')}
        require(files == out['files'] and out['own_restore_verified'] and out['replay_matches_both']
                and out['replayed'] == 8 and out['responses'] == 64, 'Incomplete independent replay')
        for name, pin in config['source_files'].items():
            require(entries[source+name]['sha256'] == pin, 'Original journal changed')
        q, tokens = [], 0
        for i in range(8):
            key = f'group_{i:03d}.json'
            item = data[base+key]
            trace = item['trace']
            require(trace == data[source+'logs/'+key] == paired[prior+'logs/'+key]
                    and item['hashes'] == data[source+'pairs/'+key] and item['position'] == i
                    and item['engineering_seed'] == seed+3*i, 'Changed fused replay')
            for arm in ('A', 'B'):
                require(item['hashes'] == paired[f'paired/paired06-tri-01/receipts/{seed}/{arm}/{key}'],
                        'Changed original full-vocabulary or token receipt')
            tokens += tracing(trace, seed+3*i, 'training', trace['semantic_id'], item['hashes']['parts'])
            q.append(trace['q_sha256'])
        require(digest(q) == update['q_sha256'] == out['q_sha256'] and tokens == update['valid_tokens']
                == out['valid_tokens'], 'Independent replay q or token totals differ')
        for arm in ('A', 'B'):
            cpu_key = f'{seed}-{arm}.json'
            current = data[base+f'restored_{arm}.json']
            cpu = data['compare02/'+cpu_key]
            candidate = dict(cpu['candidate'])
            require(candidate.pop('cpu_restore_verified') and cpu['reference']['cpu_restore_verified']
                    and data['compare02/summary.json']['files'][cpu_key] == entries['compare02/'+cpu_key]['sha256'],
                    'Incomplete CPU verification')
            require(current['current'] == dict(candidate, cpu_master_verified=True, projection_device='npu:0')
                    and current['reference'] == reference['arms'][arm]['recovery']
                    and current['history'] == out['history'][arm] == {key: cpu[key] for key in
                        ('fp32_equal', 'bf16_equal', 'sgd_equal')} and cpu['optimizer_equal']
                    and candidate['checkpoint_sha256'] == data[source+'checkpoints/step_01.json'][arm]['sha256']
                    and candidate['step'] == update['arms'][arm], 'NPU and CPU recovery results differ')
        same = all(all(checks.values()) for checks in out['history'].values())
        require(same == out['historical_exact'] and receipt['history'][str(seed)] == out['history']
                and receipt['exit_codes'][str(seed)] == (0 if same else 2), 'Incorrect historical comparison')
        report[str(seed)] = dict(replayed=8, tokens=tokens, own_restore_verified=True,
                                 historical_exact=same, history=out['history'])
    return report


def verify(path, expected=None, paired_archive=None):
    sha, entries, payload = read_archive(path, expected)
    history = sorted({n.split('/')[0] for n in entries if n.startswith('failed')})
    historical_errors = {n: v for n, v in payload.items() if n.startswith('failed') and n.endswith('/failure.json')}
    errors = {n.rsplit('/', 1)[0]: str(v.get('error', v)) for n, v in payload.items()
              if n.endswith('/failure.json') and not n.startswith('failed')}
    paired = None
    if paired_archive:
        _, control_entries, paired = read_archive(paired_archive, CONTROL_PIN)
    reports, rows = {}, []
    for case in sorted(EXPECTED):
        if case in errors or case+'/summary.json' not in payload:
            continue
        files = {n[len(case)+1:]: value for n, value in payload.items() if n.startswith(case+'/')}
        hashes = {n: entries[case+'/'+n]['sha256'] for n in files}
        case_rows = []
        try:
            require(files['input.json']['engineering_only'] is True and files['summary.json']['engineering_only'] is True,
                    'Unmarked engineering experiment')
            if case.startswith(('copy', 'verl')):
                result = sampling(case, files, hashes, case_rows)
            elif case.startswith('diag'):
                result = diagnostics(case, files, case_rows)
            else:
                result = training(case, files, hashes)
            reports[case] = result
            rows.extend(case_rows)
        except (KeyError, ValueError, TypeError, IndexError) as error:
            errors[case] = str(error)
            continue
        if case.split('/')[0] in TRAINING and paired is not None:
            try:
                prior = paired_reference(files, paired, result['groups'])
                result['dual_host_receipts_verified'] = True
                if result['steps']:
                    rows.append(comparison(case, 'dual_vs_single_host_step', prior, result['training_s']))
            except (KeyError, ValueError, TypeError, IndexError) as error:
                result['dual_host_receipts_verified'] = False
                errors[case+'/paired'] = str(error)
    for i in range(4):
        ref, other = reports.get(f'copy01/case{i}'), reports.get(f'verl01/case{i}')
        if ref and other and ref['trace_sha256'] != other['trace_sha256']:
            errors[f'verl01/case{i}/paired'] = 'Copy and veRL traces differ'
    pairs = compare_prefetch(reports, rows, errors)
    missing = sorted(EXPECTED - reports.keys() - errors.keys())
    replay = {}
    if paired is not None and 'replay01/independent.json' in payload:
        try:
            replay = independent_replay(entries, payload, paired, control_entries)
            for seed, result in replay.items():
                if not result['historical_exact']:
                    errors['replay01/'+seed] = 'Independent replay matched with a strict historical discrepancy'
        except (KeyError, ValueError, TypeError, IndexError) as error:
            errors['replay01'] = str(error)
    status = 'PASS'
    if errors:
        status = 'FAILED'
    elif missing or paired is None:
        status = 'PARTIAL'
    return dict(archive=path.name, sha256=sha, indexed_members=len(entries), status=status,
                required_cases=len(EXPECTED), verified_count=len(reports), missing_cases=missing,
                paired_sha256=CONTROL_PIN if paired is not None else None, prefetch_pairs=pairs,
                failed_attempts=history, historical_errors=historical_errors, failures=errors,
                verified_cases=reports, independent_replay=replay, comparisons=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--sha256')
    parser.add_argument('--paired', type=Path, help='Original logs/acceleration_e.tar.gz for dual-host receipt checks')
    parser.add_argument('--csv', type=Path, help='Create a new timing CSV')
    args = parser.parse_args()
    result = verify(args.archive, args.sha256, args.paired)
    if args.csv:
        with args.csv.open('x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['case', 'metric', 'baseline_s', 'candidate_s', 'speedup',
                                                        'saved_s', 'status'], lineterminator='\n')
            writer.writeheader()
            writer.writerows(result['comparisons'])
            for case in result['failed_attempts']:
                writer.writerow(dict(case=case, metric='historical_attempt', status='FAILED'))
            for case in result['failures']:
                writer.writerow(dict(case=case, metric='verification', status='FAILED'))
            for case in result['missing_cases']:
                writer.writerow(dict(case=case, metric='coverage', status='PARTIAL'))
            writer.writerow(dict(case='archive', metric='overall', status=result['status']))
    print(json.dumps(result, indent=2, allow_nan=False))
    if result['status'] == 'FAILED':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
