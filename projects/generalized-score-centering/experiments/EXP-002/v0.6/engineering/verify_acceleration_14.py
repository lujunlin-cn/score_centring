"""Recompute the 14 December engineering comparisons from indexed evidence bundles.

    python verify_acceleration_14.py gsc14-evidence-a.tar.gz [more.tar.gz ...] --output NEW_DIR

Add --sha256 once per input to pin all archives in order. The first published
snapshot is pinned automatically. Only the Python standard library is needed.
The audit reads the archive without extracting or executing members. It compares
archived q digests, token sequences and FP64 per-tensor differences. Full FP32 q
and checkpoint tensors are held separately on the server. Each bundle retains
all of its original attempts. Cross-bundle references join only by exact digest.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import struct
import tarfile


PIN_A = 'f342e0973bb8fb1c31e617a4ded5930a078534affbd24e9944908d94f208d2ce'
SEEDS = (2026121102, 2026121103, 2026121104)
PARAMETERS = {'Qwen3-0.6B': 596049920, 'Qwen3-1.7B': 1720574976}
ARMS = {('Qwen3-0.6B', 'A'), ('Qwen3-0.6B', 'B'), ('Qwen3-1.7B', 'A')}
ERROR = re.compile(r'^(?:[\w.]+(?:Error|Exception)|KeyboardInterrupt|Killed|FAILED|FAIL)\b')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    raw = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()
    return digest(raw)


def valid_hash(text):
    return isinstance(text, str) and re.fullmatch('[0-9a-f]{64}', text) is not None


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


def unique_keys(pairs):
    result = dict(pairs)
    require(len(pairs) == len(result), 'Duplicate key in archive index')
    return result


def read_archive(path, expected, tables):
    """Hash all members and verify the exact index, including file sizes."""
    observed, payload = {}, {}
    with path.open('rb') as stream:
        bundle = hashlib.file_digest(stream, 'sha256').hexdigest()
        if path.name == 'gsc14-evidence-a.tar.gz':
            require(bundle == PIN_A, 'Archive A does not match its original SHA-256')
        if expected:
            require(bundle == expected, f'{path.name} SHA-256 mismatch')
        stream.seek(0)
        index = None
        with tarfile.open(fileobj=stream, mode='r|gz') as archive:
            for member in archive:
                name = member.name
                require(member.isfile() and name not in observed, f'Duplicate or non-file member {name}')
                raw = archive.extractfile(member).read()
                require(len(raw) == member.size, f'Truncated member {name}')
                observed[name] = (len(raw), digest(raw))
                if name == 'index.json':
                    index = json.loads(raw, object_pairs_hook=unique_keys)
                elif name.endswith('.json') and not name.startswith('sources/'):
                    payload[name] = json.loads(raw)
                elif name.endswith('/devices.jsonl'):
                    payload[name] = [json.loads(line) for line in raw.splitlines() if line.strip()]
                elif name.endswith('.log'):
                    for line_no, line in enumerate(raw.decode('utf-8', 'replace').splitlines(), 1):
                        if ERROR.match(line):
                            tables['failures'].append(dict(archive=path.name, member=name, line=line_no,
                                                            kind='log', detail=line[:512]))
    require(index and index.get('files'), f'{path.name} has no member index')
    index_hash = observed.pop('index.json')[1]
    require(index['files'].keys() == observed.keys(), f'{path.name} member set mismatch')
    if bundle == PIN_A:
        require(len(observed) == 535, 'Archive A member count mismatch')
    for name, (size, sha) in sorted(observed.items()):
        entry = index['files'][name]
        require((entry['size'], entry['sha256']) == (size, sha), f'Index mismatch in {name}')
        tables['members'].append(dict(archive=path.name, member=name, bytes=size, sha256=sha))
    tables['archives'].append(dict(archive=path.name, sha256=bundle, pinned=expected is not None or bundle == PIN_A,
                                    snapshot_utc=index['snapshot_utc'], index_sha256=index_hash,
                                    verified_members=len(observed), bytes=sum(size for size, _ in observed.values())))
    groups = defaultdict(dict)
    for member, data in payload.items():
        folder, _, filename = member.rpartition('/')
        groups[folder][filename] = data
    for folder, files in groups.items():
        files['_hashes'] = {name: observed[f'{folder}/{name}'][1] for name in files}
    return groups


def micro_seeds(base, purpose, sid):
    return [int(canonical([base, purpose, sid, offset])[:16], 16) & ((1 << 63) - 1)
            for offset in range(0, 8, 2)]


def eos_trace(trace, base, purpose, sid):
    """Reconstruct EOS, microbatch stops, signed rewards and group centering."""
    outcomes = trace['outcomes']
    require(len(outcomes) == 8 and len(trace['pairs']) == 4, 'Incomplete EOS group')
    require(trace['seeds'] == micro_seeds(base, purpose, sid), 'Microbatch seed mismatch')
    require(0 <= trace['max_error'] <= 2e-6, 'Probability normalization outside tolerance')
    lengths, rewards = [], []
    for outcome in outcomes:
        tokens = outcome['tokens']
        require(1 <= len(tokens) <= 1024 and all(type(t) is int and 0 <= t < 151936 for t in tokens),
                'Invalid token sequence')
        stopped = tokens[-1] == 151645
        require(151645 not in tokens[:-1] and (stopped or len(tokens) == 1024)
                and outcome['truncated'] == (not stopped), 'Unexpected EOS or truncation')
        require(canonical(tokens) == outcome['token_sha256'] and valid_hash(outcome['q_sha256']),
                'Invalid outcome digest')
        reward = outcome['reward']
        require(reward in (0, 1) and reward == int(outcome['reason'] == outcome['detail'] == 'correct'),
                'Inconsistent reward labels')
        lengths.append(len(tokens))
        rewards.append(reward)
    signed = [2 * r - 1 for r in rewards]
    require(trace['advantages'] == [v - sum(signed) / 8 for v in signed], 'Centered advantage mismatch')
    for i, pair in enumerate(trace['pairs']):
        lanes = lengths[2*i:2*i+2]
        require(pair['lengths'] == lanes and pair['steps'] == 16 * ((max(lanes) + 15) // 16),
                'Incorrect pair termination boundary')
        require(valid_hash(pair['q_sha256']) and valid_hash(pair['token_sha256']), 'Invalid paired digest')
    return dict(tokens=sum(lengths), rewards=sum(rewards), truncated=sum(o['truncated'] for o in outcomes),
                max_row_error=trace['max_error'])


def fixed_trace(run, length):
    require(run['length'] == length and len(run['pairs']) == 4, 'Unexpected fixed-length group')
    require(close(run['tokens_per_second'], 8 * length / run['seconds']), 'Fixed token throughput mismatch')
    for pair in run['pairs']:
        ids = pair['tokens']
        require(pair['shape'] == [length, 2, 151936] and len(ids) == length and len(pair['lane_q_sha256']) == 2,
                'Unexpected probability shape')
        require(all(len(row) == 2 and all(0 <= t < 151936 for t in row) for row in ids), 'Invalid token IDs')
        raw = b''.join(struct.pack('<qq', *row) for row in ids)
        require(pair['token_sha256'] == digest(raw), 'Token tensor SHA-256 mismatch')
        require(all(valid_hash(h) for h in [pair['q_sha256'], *pair['lane_q_sha256']])
                and 0 <= pair['row_error'] <= 2e-6, 'Invalid fixed probability evidence')
    return dict(tokens=8*length, max_row_error=max(p['row_error'] for p in run['pairs']))


def sampler_pairs(files, run, table):
    """Keep cold and warm results, including every fixed-length and EOS variant."""
    config = files['input.json']
    if config.get('fixed_length'):
        require(config['seeds'] == micro_seeds(SEEDS[0], 'reward', config['semantic_id']), 'Fixed seeds changed')
        cases = []
        for name in sorted(files):
            m = re.fullmatch(r'graph2_(\d+)\.json', name)
            if m:
                length = int(m[1])
                if f'hf2_{length}.json' in files:
                    cases.append((f'hf2_{length}', name[:-5], f'hf_comparison_{length}', length))
                cases.append((name[:-5], f'fused8_{length}', f'comparison_{length}', length))
    else:
        cases = [(purpose + '_reference', purpose + '_' + tag, purpose + '_' + tag + '_comparison', None)
                 for purpose in config['purposes'] for tag in ('fused', 'replay')]
    for ref, trial, report, length in cases:
        base, tested = files.get(ref + '.json'), files.get(trial + '.json')
        comparison = files.get(report + '.json')
        item = dict(**run, model=config['model'], kind='fixed' if length else 'eos', reference=ref, variant=trial)
        if not base or not tested:
            table.append(dict(**item, status='PARTIAL'))
            continue
        if length:
            fixed_trace(base, length)
            metrics = fixed_trace(tested, length)
            exact = base['pairs'] == tested['pairs']
        else:
            purpose = ref.removesuffix('_reference')
            eos_trace(base, config['seed'], purpose, config['semantic_id'])
            metrics = eos_trace(tested, config['seed'], purpose, config['semantic_id'])
            exact = all(base[k] == tested[k] for k in ('outcomes', 'pairs', 'advantages', 'seeds', 'max_error'))
        ratio = base['seconds'] / tested['seconds']
        if comparison is not None:
            pairs = comparison if isinstance(comparison, list) else comparison['pairs']
            require([r['offset'] for r in pairs] == [0, 2, 4, 6] and all(r['exact'] for r in pairs) == exact,
                    'Conflicting sampler pair checks')
            if isinstance(comparison, dict):
                require(comparison['exact'] == exact and close(ratio, comparison['speedup']), 'Sampling summary changed')
        status = 'FAIL' if not exact else 'PASS' if comparison else 'PARTIAL'
        table.append(dict(**item, **metrics, status=status, reference_s=base['seconds'], seconds=tested['seconds'],
                          tokens_per_s=metrics['tokens']/tested['seconds'], speedup=ratio,
                          peak_bytes=tested['peak_bytes'], exact=exact))


def shared_sampler(files, run, table):
    meta = files['reference_0_input.json']
    require(tuple(files['input.json']['seeds']) == SEEDS, 'Changed shared seeds')
    shared = files.get('paired.json', {})
    modes = {}
    for mode in ('reference', 'single', 'locked', 'concurrent'):
        item = dict(**run, model=meta['model'], kind='shared', reference='reference', variant=mode)
        rows = [files.get(f'{mode}_{seed}.json') for seed in SEEDS]
        if not all(rows) or mode != 'reference' and 'reference' not in modes:
            table.append(dict(**item, status='PARTIAL'))
            continue
        exact, metrics = True, []
        for seed, row in zip(SEEDS, rows, strict=True):
            require(row['mode'] == mode and row['seed'] == seed and row['start'] <= row['begin'] < row['end'],
                    'Invalid sampler identity or timing')
            metrics.append(eos_trace(row['trace'], seed, 'training', meta['sid']))
            exact &= row['trace'] == files[f'reference_{seed}.json']['trace']
        pids = {row['pid'] for row in rows}
        require(len(pids) == (3 if mode in ('locked', 'concurrent') else 1), 'Unexpected worker count')
        order = sorted(rows, key=lambda row: row['begin'])
        begin, end = order[0]['begin'], max(row['end'] for row in rows)
        wall = end - begin
        worker = sum(row['end'] - row['begin'] for row in rows)
        overlap = max(0., min(row['end'] for row in rows) - order[-1]['begin'])
        if mode == 'concurrent':
            require(overlap > 0, 'No three-way overlap')
        else:
            require(all(a['end'] <= b['begin'] for a, b in zip(order, order[1:])), 'Serial jobs overlap')
        samples = [(card, data) for snap in files.get('devices.jsonl', []) if begin <= snap['t'] <= end
                   for card, data in snap.get('devices', {}).items() if 'hbm_mb' in data and pids.intersection(data['pids'])]
        cards = {card for card, _ in samples}
        require(len(cards) <= 1, 'Shared sampler spanned multiple NPUs')
        utilization = [r['ai_core_percent'] for _, r in samples if r.get('ai_core_percent') is not None]
        tokens = sum(m['tokens'] for m in metrics)
        measurements = dict(seconds=wall, worker_seconds=worker, shared_window_s=overlap,
                            valid_tokens=tokens, tokens_per_second=tokens/wall,
                            decode_tokens_per_second=tokens/(wall if mode == 'concurrent' else worker),
                            sampled_peak_hbm_mb=max((r['hbm_mb'] for _, r in samples), default=None),
                            sampled_ai_core_percent=statistics.mean(utilization) if utilization else None,
                            samples=len(samples), pid_matched_card=next(iter(cards), None))
        summary = shared.get('reports', {}).get(mode)
        if summary:
            for key, value in measurements.items():
                require(close(summary[key], value) if isinstance(value, float) else summary[key] == value,
                        f'Concurrent sampling summary mismatch in {key}')
        modes[mode] = measurements
        result = dict(**item, exact=exact, tokens=tokens, seconds=wall, tokens_per_s=tokens/wall,
                      reference_s=modes['reference']['seconds'], speedup=modes['reference']['seconds']/wall,
                      peak_bytes=max(r['peak_allocated_bytes'] for r in rows), overlap_s=overlap,
                      worker_s=worker, decode_tokens_per_s=measurements['decode_tokens_per_second'],
                      ai_core_pct=measurements['sampled_ai_core_percent'], sampled_hbm_mb=measurements['sampled_peak_hbm_mb'],
                      samples=len(samples), card=measurements['pid_matched_card'],
                      max_row_error=max(m['max_row_error'] for m in metrics),
                      rewards=sum(m['rewards'] for m in metrics), truncated=sum(m['truncated'] for m in metrics))
        if mode == 'concurrent' and 'locked' in modes:
            result['speedup_vs_locked'] = modes['locked']['seconds']/wall
            result['decode_speedup_vs_locked'] = modes['locked']['worker_seconds']/wall
            if summary:
                require(close(shared['concurrent_over_locked'], result['speedup_vs_locked']) and
                        close(shared['decode_concurrent_over_locked'], result['decode_speedup_vs_locked']),
                        'Concurrent speedup changed')
        result['status'] = 'FAIL' if not exact else 'PASS' if summary else 'PARTIAL'
        table.append(result)


def gradient_norm(stats, model):
    data = stats['data']
    require(len(data) == stats['tensors'] == 310 and stats['elements'] == PARAMETERS[model],
            'Incomplete parameter set')
    require(all(math.isfinite(row[0]) and row[0] >= 0 for row in data.values()), 'Nonfinite tensor norm')
    total = math.hypot(*(row[0] for row in data.values()))
    require(total > 0 and close(total, stats['norm']), 'Gradient norm mismatch')
    return total


def recompute_delta(data, reported, ref, update=False):
    """Aggregate independent per-parameter FP64 statistics, including tied embeddings once."""
    require(data.keys() == ref['stats']['data'].keys(), 'Changed gradient tensors')
    values = list(data.values())
    for row in values:
        require(0 <= row['bit_changes'] <= row['elements'] and all(math.isfinite(row[k]) and row[k] >= 0
                for k in ('reference_l2', 'delta_l2', 'max_abs')), 'Invalid tensor statistics')
    total = math.hypot(*(r['reference_l2'] for r in values))
    error = math.hypot(*(r['delta_l2'] for r in values))
    require(total > 0, 'Empty reference')
    computed = dict(tensors=len(values), elements=sum(r['elements'] for r in values), reference_l2=total,
                    delta_l2=error, rel_l2=error/total, max_abs=max(r['max_abs'] for r in values),
                    bit_changes=sum(r['bit_changes'] for r in values))
    if update:
        computed['bf16_bit_changes'] = sum(r['bf16_bit_changes'] for r in values)
    require(computed['elements'] == ref['stats']['elements'], 'Missing parameter elements')
    for key, value in computed.items():
        require(close(value, reported[key]) if isinstance(value, float) else value == reported[key],
                f'Tensor aggregation mismatch in {key}')
    return computed


def original_gradient(files, run, table):
    ref = files['reference.json']
    ident = ref['identity']
    model, arm = ident['model'], ident['arm']
    require((model, arm) in ARMS and ident == files['input.json']['identity'], 'Unexpected reference identity')
    require(ident['length'] == len(ref['per_token']) == 1024 and ident['batch'] == 2 and
            all(math.isfinite(v) for v in ref['per_token']), 'Incomplete reference')
    require(all(valid_hash(v) for v in (ref['gradient_sha256'], ref['archive_sha256'], ident['q_sha256'])),
            'Reference digest missing')
    require(ident['seed'] == int(canonical([SEEDS[0], 'parity', model, 2])[:16], 16) & ((1 << 63) - 1),
            'Unrecognized reference seed')
    source = files['_hashes']['reference.json']
    table.append(dict(**run, model=model, arm=arm, scope='incremental_reference', status='REFERENCE',
                      reference_sha256=source, q_sha256=ident['q_sha256'], gradient_sha256=ref['gradient_sha256'],
                      gradient_norm=gradient_norm(ref['stats'], model), tensors=ref['stats']['tensors'],
                      elements=ref['stats']['elements'], forward_s=ref['forward_s'], backward_s=ref['backward_s'],
                      elapsed_s=ref['forward_s'] + ref['backward_s'], peak_bytes=ref['peak_bytes']))
    return source, ref


def learner(files, run, references, table, prefix=''):
    meta = files['input.json']
    ident = meta['identity']
    model, arm = ident['model'], ident['arm']
    tested = files.get(prefix + 'gradient.json')
    forward, loss = files.get(prefix + 'forward.json'), files.get('loss.json')
    if prefix:
        matching = [sha for sha, report in references.items() if report['gradient_sha256'] == tested['reference_sha256']
                    and report['identity'] == ident]
        require(len(matching) == 1, 'Missing or ambiguous layout reference')
        origin = matching[0]
    else:
        origin = meta['reference_sha256']
    require(origin in references, 'Supply the matching original reference bundle')
    ref = references[origin]
    require(ref['identity'] == ident and (prefix or meta['reference_gradients'] == ref['gradient_sha256']),
            'Wrong reference identity or gradient hash')
    command = files.get('controls.json', {}).get('command', meta['command'])
    row = dict(**run, model=model, arm=arm, scope='layout_diagnostic' if prefix else 'full_gradient',
               reference_sha256=origin, variant=prefix.rstrip('_') or Path(command[0]).name,
               block=meta.get('block', (forward or {}).get('block')), preset=meta.get('preset'),
               vectorized=meta.get('vectorized'), command=json.dumps(command, separators=(',', ':')),
               reference_s=ref['forward_s'] + ref['backward_s'], scalar_error=meta.get('scalar_grad_error'))
    failures = []
    if not prefix and not 0 <= meta['scalar_grad_error'] <= 1e-12:
        failures.append('scalar')
    if forward:
        exact = forward['q_sha256'] == ident['q_sha256']
        require(exact == forward['exact' if prefix else 'exact_probability'], 'Contradictory full q check')
        row.update(q_sha256=forward['q_sha256'], q_exact=exact, forward_s=forward['forward_s'])
        if not exact:
            failures.append('q')
    if loss:
        diffs = [abs(a-b) for a, b in zip(ref['per_token'], loss['per_token'], strict=True)]
        require(all(math.isfinite(v) for v in diffs) and close(max(diffs), loss['max_abs'])
                and (max(diffs) == 0) == loss['exact_loss'], 'Contradictory per-token loss check')
        row.update(loss_max_abs=max(diffs), loss_s=loss['loss_s'])
        if max(diffs) != 0:
            failures.append('loss')
    if tested:
        delta = recompute_delta(tested['by_tensor'], tested['delta'], ref)
        within = delta['rel_l2'] <= 0.015625
        require(within == tested['within_tolerance'], 'Contradictory threshold check')
        require(valid_hash(tested['gradient_sha256']), 'Missing measured gradient digest')
        if not within:
            failures.append('relative_l2')
        timing = tested.get('timing', tested)
        elapsed = row['forward_s'] + row.get('loss_s', 0) + timing['backward_s']
        row.update(**delta, gradient_sha256=tested['gradient_sha256'], backward_s=timing['backward_s'],
                   peak_bytes=timing['peak_bytes'], elapsed_s=elapsed, within_tolerance=within)
        if not prefix:
            row.update(speedup=row['reference_s']/elapsed, gradient_norm=gradient_norm(tested['stats'], model))
            require(close(elapsed, timing['elapsed_s']) and close(row['speedup'], timing['speedup']),
                    'Learner elapsed time or speedup changed')
    if 'update.json' in files:
        update = files['update.json']
        result = update['result']
        update_delta = recompute_delta(update['by_tensor'], result['delta'], ref, update=True)
        base, actual = result['reference'], result['candidate']
        require(base['valid_tokens'] == actual['valid_tokens'] == 2048 and
                min(base['delta_l2'], actual['delta_l2']) > 0, 'Invalid isolated update')
        relative = update_delta['delta_l2'] / base['delta_l2']
        require(close(relative, result['relative_update_error']), 'Update discrepancy changed')
        row.update(update_l2=actual['delta_l2'], update_relative_error=relative,
                   bf16_update_differences=update_delta['bf16_bit_changes'])
    completed = bool(prefix) or ('summary.json' in files and loss and ('--sgd' not in command or 'update.json' in files))
    if not prefix and 'summary.json' in files:
        summary = files['summary.json']
        require(summary['metadata'] == meta and summary['delta'] == tested['delta'] and
                summary['runtime'] == tested['timing'], 'Learner summary mismatch')
        if '--checkpoint' in command:
            completed = completed and valid_hash((summary.get('update') or {}).get('reloaded_sha256'))
    row['status'] = 'FAIL' if failures else 'PASS' if completed and tested and forward else 'PARTIAL'
    if prefix and row['status'] == 'PASS':
        row['status'] = 'PARTIAL'  # Layout-only probes omit the original per-token loss check.
    row['reason'] = ','.join(failures) or ('incomplete' if row['status'] == 'PARTIAL' else '')
    table.append(row)


def diagnostics(files, run, table):
    """Check standalone layout and Triton parity, keeping failed probes as rows."""
    inp = files.get('input.json', {})
    ref = files.get('reference.json', {})
    identity = inp.get('identity') or files.get('baseline.json', {}).get('identity', {})
    model = identity.get('model') or ref.get('model') or inp.get('model')
    device = model if model and model.startswith('Ascend') else None
    if device:
        model = None
    if not device and not model and inp.get('host'):
        model = 'Qwen3-1.7B' if 'worker' in inp['host'] else 'Qwen3-0.6B'
    for name, record in sorted(files.items()):
        if not isinstance(record, dict):
            continue
        row = dict(**run, model=model, device=device, variant=name)
        if name.endswith('_gradient.json') and 'reference_sha256' in record:
            continue
        if name == 'failure.json':
            table.append(dict(**row, status='FAIL', reason=record.get('error', 'failure')))
        elif name.endswith('_parity.json') and 'comparison' in record:
            comparison = record['comparison']
            same = comparison['expected_sha256'] == comparison['actual_sha256']
            require(same == (comparison['bit_changes'] == 0), 'Inconsistent kernel digest comparison')
            good = same and record.get('immutable', True)
            table.append(dict(**row, status='PASS' if good else 'FAIL', reason='' if good else 'kernel_parity',
                              bit_changes=comparison['bit_changes'], max_abs=comparison['max_abs']))
        elif 'q_sha256' in record and 'exact' in record:
            length = record.get('length', ref.get('length', identity.get('length')))
            expected = record.get('expected', ref.get('expected', identity.get('q_sha256')))
            if isinstance(expected, dict):
                expected = expected.get(str(length))
            equal = record['q_sha256'] == expected
            complete = equal and not record.get('mismatches')
            if expected:
                require(complete == record['exact'], 'Conflicting standalone layout evidence')
            maximum = record.get('max_probability_error')
            if 'per_token' in record and maximum is not None:
                require(close(max(record['per_token']), maximum), 'Probability maximum changed')
            status = 'PARTIAL' if not expected else 'PASS' if complete else 'FAIL'
            table.append(dict(**row, status=status, block=record.get('block'), length=length,
                              reason='' if complete else 'forward_layout', exact=record['exact'],
                              q_sha256=record['q_sha256'], expected_sha256=expected,
                              max_probability_error=maximum, seconds=record.get('seconds', record.get('forward_s'))))
        elif 'by_tensor' in record and 'delta' in record and 'reference_l2' in record['delta']:
            # Graph and diagnostic VJPs compare with their own local baseline.
            data = record['by_tensor']
            elements = sum(row['elements'] for row in data.values())
            require(len(data) == 310 and elements in PARAMETERS.values(), 'Incomplete local VJP')
            if model not in PARAMETERS:
                row['model'] = next(k for k, count in PARAMETERS.items() if count == elements)
            vector = {'stats': {'data': data, 'elements': PARAMETERS[row['model']]}}
            delta = recompute_delta(data, record['delta'], vector)
            passed = delta['rel_l2'] <= 0.015625
            require(record.get('within_tolerance', passed) == passed, 'VJP threshold mismatch')
            base = files.get('baseline.json', {})
            if base.get('q_sha256') and 'q_sha256' in record:
                passed &= base['q_sha256'] == record['q_sha256']
                timing = 'total_s' if 'total_s' in base else 'elapsed_s'
                require(close(record['speedup'], base[timing] / record[timing]), 'VJP timing mismatch')
                row.update(speedup=base[timing] / record[timing], length=len(base.get('losses', [])))
            table.append(dict(**row, status='PASS' if passed else 'FAIL', reason='local_vjp', **delta))
        elif any(record.get(k) is False for k in ('exact', 'exact_probability', 'within_tolerance', 'passed')):
            table.append(dict(**row, status='FAIL', reason='reported_check'))
    if not any(k not in ('input.json', '_hashes', 'controls.json') for k in files):
        table.append(dict(**run, model=model, variant='input_only', status='PARTIAL', reason='no_result'))


def verify(paths, pins):
    require(len(pins) in (0, len(paths)), 'Pin every input or none')
    require(len({p.name for p in paths}) == len(paths), 'Use distinct archive names')
    tables = defaultdict(list)
    snapshots = []
    references = {}
    for i, path in enumerate(paths):
        groups = read_archive(path, pins[i] if pins else None, tables)
        for folder, files in sorted(groups.items()):
            if not folder.startswith(('probes/', 'vectors/')):
                continue
            run = dict(archive=path.name, folder=folder)
            snapshots.append((run, files))
            if 'archive_sha256' in files.get('reference.json', {}):
                key, report = original_gradient(files, run, tables['gradients'])
                references[key] = report
    if any(r['sha256'] == PIN_A for r in tables['archives']):
        require({(r['identity']['model'], r['identity']['arm']) for r in references.values()} == ARMS,
                'Missing a full reference gradient')
    for run, files in snapshots:
        meta = files.get('input.json', {})
        for filename, expected in files.get('paired.json', {}).get('files', {}).items():
            if filename in files['_hashes']:
                require(files['_hashes'][filename] == expected, f'Paired digest mismatch in {filename}')
        if 'reference_0_input.json' in files:
            shared_sampler(files, run, tables['sampling'])
        elif meta.get('fixed_length') or meta.get('purposes') and meta.get('semantic_id'):
            sampler_pairs(files, run, tables['sampling'])
        elif 'reference_gradients' in meta:
            learner(files, run, references, tables['gradients'])
        else:
            for name, record in files.items():
                if name.endswith('_gradient.json') and 'reference_sha256' in record:
                    learner(files, run, references, tables['gradients'], name.removesuffix('gradient.json'))
            diagnostics(files, run, tables['variants'])
    errors = {(r['archive'], Path(r['member']).stem): r['detail'] for r in tables['failures']}
    for kind in ('sampling', 'gradients', 'variants'):
        for row in tables[kind]:
            stem = Path(row['folder']).name.replace('engineering-14-', 'gsc14-')
            logged = errors.get((row['archive'], stem))
            if logged and row['status'] == 'PARTIAL':
                row.update(status='FAIL', reason=logged.split(':', 1)[0])
            if row['status'] in ('FAIL', 'PARTIAL'):
                tables['failures'].append(dict(archive=row['archive'], member=row['folder'], kind=kind,
                                               model=row.get('model'), arm=row.get('arm'), status=row['status'],
                                               variant=row.get('variant'), detail=row.get('reason', 'comparison')))
    return tables


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives', nargs='+', type=Path)
    parser.add_argument('--sha256', action='append', default=[])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output directory')
    tables = verify(args.archives, args.sha256)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in sorted(tables.items()):
        write_csv(args.output / (name + '.csv'), rows)
        print(name, len(rows), dict(Counter(r.get('status', 'recorded') for r in rows)))


if __name__ == '__main__':
    main()
