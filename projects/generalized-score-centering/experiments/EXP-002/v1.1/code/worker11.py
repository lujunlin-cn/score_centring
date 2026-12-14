"""One seed and one independent learner per configured NPU pair."""
from functools import partial
from pathlib import Path
import math
import os
import re
import time

import runtime11
from runtime11 import MODEL, SEEDS, check_time, digest, draw, publish, read


POINTS = ('initial', 'A32', 'B32')
RELEASE = Path(__file__).resolve().parents[1]


def selection(data, pins, seed, tier):
    from build_data import rows
    questions = rows(data/'train.jsonl')
    prompts = rows(data/f'{MODEL}_train.jsonl')
    test = rows(data/'test.jsonl')
    tokens = rows(data/f'{MODEL}_test.jsonl')
    if len(questions) != len(prompts) or len(test) != len(tokens):
        raise RuntimeError('Number of prompts changed')
    order = sorted(range(len(questions)), key=lambda i: digest(['v1.0', seed, 'schedule', questions[i]['semantic_id']]))
    selection = {}
    def select(key, indices, source, rendered, pin):
        entries = [(source[i], rendered[i]) for i in indices]
        ids = [row['semantic_id'] for row, _ in entries]
        if len(set(ids)) != pin['count'] or len(entries) != pin['count'] or digest(ids) != pin['ids_sha256']:
            raise ValueError(f'Data order or ID mismatch in {key}')
        selection[key] = entries
    select('train', order[:256], questions, prompts, pins['training'][str(seed)])
    plan = pins['tiers'][tier]['seeds'][str(seed)]
    for name, pin in [('cal',plan['calibration']), ('hold',plan['holdout']),
                      ('eval', pins['shared']['eval_initial_A32_B32'])]:
        select(name, range(*pin['interval']), test, tokens, pin)
    for name, count in [('detailed_A32', 8), ('detailed_initial', 4), ('repeat_ht2', 2)]:
        ids = [q['semantic_id'] for split in ('cal', 'hold') for q, _ in selection[split][:count]]
        if len(ids) != plan[name]['count'] or digest(ids) != plan[name]['ids_sha256']:
            raise ValueError(f'Detailed schedule mismatch in {name}')
    combined = [q['semantic_id'] for seq in selection.values() for q, _ in seq]
    if len(set(combined)) != len(combined):
        raise ValueError('Split overlap')
    return selection


def record(path, data):
    publish(path, {'data':data, 'sha256':digest(data)})


def retrieve(path):
    try:
        envelope = read(path)
    except FileNotFoundError as exc:
        raise ValueError(f'Missing committed receipt {path}') from exc
    if digest(envelope['data']) != envelope['sha256']:
        raise ValueError(f'Invalid diagnostic receipt {path}')
    return envelope['data']


def _policy_hash(model):
    from recovery_gate import tensor_digest
    return tensor_digest(dict(model.named_parameters()))


def _policies(identity, seed, updates, inputs, sampler_hash, tokenizer):
    # Actual BF16 tensors are compared with these hashes on every worker restart.
    files = inputs['model_check']['hashes']
    formal = 'protocol' in identity
    devices = dict(initial='npu:0', A32='npu:1', B32='npu:1') if formal else dict.fromkeys(POINTS, 'cpu')
    return dict(seed=seed, execution=digest(identity), model=MODEL, devices=devices,
                weights=files['model.safetensors'],
                tokenizer=digest({key: files[key] for key in ('tokenizer.json', 'tokenizer_config.json',
                                                               'vocab.json', 'merges.txt')}),
                runtime_tokenizer=digest([tokenizer.get_vocab(), tokenizer.eos_token_id, tokenizer.chat_template]),
                initial=sampler_hash, A32=updates[-1]['arms']['A']['state']['bf16_sha256'],
                B32=updates[-1]['arms']['B']['state']['bf16_sha256'])


def _binding(policies, label, index, question, prompt, *, purpose='probe'):
    return dict(policies_sha256=digest(policies), seed=policies['seed'], label=label, index=index,
                purpose=purpose, device=policies['devices'][label if purpose == 'eval' else 'initial'],
                semantic_id=question['semantic_id'], question_sha256=digest(question),
                prompt_sha256=digest(prompt),
                policy_sha256=policies[label] if label in POINTS else policies['A32'])


def _verify_trace(trace, row, prompt, seed, purpose, tokenizer, valid, *, device='cpu'):
    import torch
    from interfaces import advantages, decode
    from policy import seed_for
    from stats11 import valid_hash
    sid = row['semantic_id']
    keys = [seed_for('v1.0', seed, purpose, sid, offset) for offset in range(0, 8, 2)]
    outcomes = trace['outcomes']
    if (trace['rng']['torch'] != str(torch.__version__) or trace['semantic_id'] != sid
            or trace['prompt'] != prompt or trace['seeds'] != keys
            or trace['width'] != 2 or len(outcomes) != 8 or not 0 <= trace['row_error'] <= 2e-6):
        raise ValueError('Trace prompt, seed, width or probability mismatch')
    for item in outcomes:
        decoded = decode(tokenizer, valid, item['tokens'], row)
        if not valid_hash(item['q_sha256']) or any(item[k] != v for k, v in decoded.items()):
            raise ValueError('Trajectory or reward receipt mismatch')
    rewards = [item['reward'] for item in outcomes]
    lengths = [len(item['tokens']) for item in outcomes]
    if (rewards != trace['rewards'] or trace['advantages'] != advantages(rewards)
            or trace['valid_tokens'] != sum(lengths)
            or digest([item['q_sha256'] for item in outcomes]) != trace['q_sha256']):
        raise ValueError('Trace reward, token count or probability digest mismatch')
    for i, (key, part, stream) in enumerate(zip(keys, trace['normalization'], trace['rng']['streams'], strict=True)):
        pair = lengths[2*i:2*i+2]
        n = max(pair)
        if (part['lengths'] != pair or part['shape'] != [n, 2, 151936]
                or not valid_hash(part['effective_sha256']) or not valid_hash(part['raw_sha256'])
                or stream['seed'] != key or stream['draws'] != 16*((n+15)//16)
                or stream['device'] != str(device) or stream['start'] == stream['end']
                or len(stream['start']) != len(stream['end'])
                or any(not re.fullmatch('(?:[a-f0-9]{2})+', stream[k]) for k in ('start', 'end'))):
            raise ValueError('Microbatch or random stream mismatch')
        for field in ('normalization_error', 'rounding_error'):
            errors = part[field]
            if len(errors) != n or any(len(pair) != 2 or not all(abs(x) <= 2e-6 for x in pair) for pair in errors):
                raise ValueError('Invalid normalization receipt')


def _check_row(row, binding, trace):
    import stats11
    initial = binding['label'] == 'initial'
    if (row['binding'] != binding or row['trace_sha256'] != digest(trace)
            or row['semantic_id'] != trace['semantic_id'] or row['rewards'] != trace['rewards']
            or row['lengths'] != [len(item['tokens']) for item in trace['outcomes']]
            or row['truncated'] != [item['truncated'] for item in trace['outcomes']]
            or (row['local'] is not None) != (binding['index'] < 8)
            or (row['local2'] is not None) != (binding['index'] < 2 and not initial)
            or row['cache_hits'] + row['cache_misses'] != (4 if initial or binding['index'] < 4 else 0)
            or min(row['cache_hits'], row['cache_misses']) < 0
            or not 0 <= row['sample_s'] <= row['elapsed_s'] < math.inf):
        raise ValueError('Diagnostic identity or paired evidence mismatch')
    stats11.verify_diagnostic(row, binding['seed'], initial=initial)
    stats11.check_gram(row['gram'], 8)


def _batch_receipt(seed, name, start, group, basis):
    import stats11
    receipt = dict(seed=seed, split=name, start=start, rows_sha256=[digest(row) for row in group])
    if name == 'hold':
        if basis is None or basis['tokens'] != sum(sum(row['lengths']) for row in group):
            raise ValueError('H5 denominator mismatch')
        stats11.check_gram(basis['gram'], 2)
        receipt['basis'] = basis
    return receipt


def _load_row(folder, binding, question, prompt, tokenizer, valid):
    name, i = binding['label'], binding['index']
    row = retrieve(folder/name/f'row_{i:03d}.json')
    trace = retrieve(folder/'traces'/f"{question['semantic_id']}.json")
    _verify_trace(trace, question, prompt, binding['seed'], 'probe', tokenizer, valid, device=binding['device'])
    _check_row(row, binding, trace)
    return row


def _load_batch(folder, name, start, entries, policies, tokenizer, valid):
    receipt = retrieve(folder/name/f'batch_{start//8:02d}.json')
    rows = []
    for i, (question, prompt) in enumerate(entries, start):
        binding = _binding(policies, name, i, question, prompt)
        rows.append(_load_row(folder, binding, question, prompt, tokenizer, valid))
    expected = _batch_receipt(policies['seed'], name, start, rows, receipt.get('basis'))
    if receipt != expected:
        raise ValueError('Batch does not match the individual diagnostic receipts')
    return rows, receipt.get('basis')


def _summarize_row(row):
    # Recovery recomputes the same measurement using a fresh clock and possibly a cold cache.
    timing = {'elapsed_s', 'sample_s', 'repeat_s', 'gram_s', 'cache_hits', 'cache_misses'}
    return {k: v for k, v in row.items() if k not in timing}


def _activate(model):
    import torch
    device = next(model.parameters()).device
    if device.type == 'npu':
        torch.npu.set_device(device.index)
    return device


def diagnose(folder, name, entries, seed, sampler, tokenizer, valid, model, initial, cache, *, parallel=None):
    import gram11
    import stats11
    measure = gram11.measure if parallel is None else partial(gram11.measure, parallel=parallel)
    policies = retrieve(folder.parent/'policies.json')
    label = 'initial' if name == 'initial' else 'A32'
    if (name not in ('cal', 'hold', 'initial') or len(entries) % 8 or seed != policies['seed']
            or _policy_hash(model) != policies[label] or _policy_hash(initial) != policies['initial']
            or _policy_hash(sampler) != policies['initial']):
        raise ValueError('Diagnostic schedule or active weights mismatch')
    rows = sorted((folder/name).glob('row_*.json'))
    batches = sorted((folder/name).glob('batch_*.json'))
    if (len(rows) > len(entries) or not 0 <= len(rows)-8*len(batches) <= 8
            or any(path.name != f'row_{i:03d}.json' for i, path in enumerate(rows))
            or any(path.name != f'batch_{i:02d}.json' for i, path in enumerate(batches))):
        raise ValueError('Noncontiguous diagnostic journal')
    phase = 'calibration' if name == 'cal' else name
    if (folder.parents[2]/'barriers'/phase/f'{seed}.json').exists() and len(batches)*8 != len(entries):
        raise ValueError('Missing sealed diagnostic batch')
    if name == 'hold':
        _check_barrier(folder.parents[2], 'calibration', policies['execution'], seed,
                       retrieve(folder.parent/'calibration.json'))
    results = []
    for start in range(0, len(entries), 8):
        check_time()
        path = folder/name/f'batch_{start//8:02d}.json'
        segment = entries[start:start+8]
        if path.exists():
            completed, _ = _load_batch(folder, name, start, segment, policies, tokenizer, valid)
            results.extend(completed)
            continue
        runtime11.budget_event(folder.parent, name, start, len(entries))
        accumulator = gram11.BatchAccumulator() if name == 'hold' else None
        group = []
        for i, (question, prompt) in enumerate(segment, start):
            check_time()
            single = folder/name/f'row_{i:03d}.json'
            binding = _binding(policies, name, i, question, prompt)
            previous = None
            if single.exists():
                previous = _load_row(folder, binding, question, prompt, tokenizer, valid)
                if accumulator is None:
                    group.append(previous)
                    continue
            begin = time.monotonic()
            trace_path = folder/'traces'/f"{question['semantic_id']}.json"
            if name == 'initial' and not trace_path.is_file():
                raise ValueError('Missing paired A32 rollout')
            device = _activate(sampler)
            if str(device) != binding['device']:
                raise ValueError('Unexpected diagnostic sampling device')
            trace, parts = draw(sampler, tokenizer, valid, question, prompt, seed, 'probe')
            _verify_trace(trace, question, prompt, seed, 'probe', tokenizer, valid, device=device)
            # Initial replays and interrupted H5 batches must reproduce every byte.
            record(trace_path, trace)
            elapsed = time.monotonic() - begin
            _activate(model)
            use_cache = cache if i < 4 or name == 'initial' else None
            hits, misses, _ = gram11.cache_totals(cache, parallel)
            row = measure(model, initial, trace, parts, seed=seed, detailed=i < 8,
                          repeat=i < 2 and name != 'initial', batch=accumulator, cache=use_cache)
            del parts
            after_hits, after_misses, _ = gram11.cache_totals(cache, parallel)
            row.update(trace_sha256=digest(trace), elapsed_s=time.monotonic()-begin, sample_s=elapsed,
                       binding=binding, truncated=[item['truncated'] for item in trace['outcomes']],
                       cache_hits=after_hits-hits, cache_misses=after_misses-misses)
            _check_row(row, binding, trace)
            if name == 'initial':
                paired = retrieve(folder/('cal' if i < 4 else 'hold')/f'row_{i%4:03d}.json')
                stats11.verify_pair(paired, row, seed)
            if previous is not None:
                # Only the unfinished H5 batch needs full-vector reconstruction.
                if _summarize_row(previous) != _summarize_row(row):
                    raise ValueError('Changed diagnostic during H5 reconstruction')
                row = previous
            else:
                record(single, row)
            group.append(row)
            print('DIAGNOSTIC', seed, name, i, row['elapsed_s'], flush=True)
        basis = accumulator.result() if accumulator is not None else None
        record(path, _batch_receipt(seed, name, start, group, basis))
        results.extend(group)
        del accumulator
    return results


def _eval_trace(path, binding, question, prompt, tokenizer, valid):
    receipt = retrieve(path)
    trace = receipt['trace']
    if receipt['binding'] != binding:
        raise ValueError('Changed self-evaluation policy, seed, prompt or position')
    _verify_trace(trace, question, prompt, binding['seed'], 'eval', tokenizer, valid, device=binding['device'])
    return trace


def evaluate(case, entries, sampler, tokenizer, valid, identity, seed):
    from train11 import restore_arm
    import torch
    policies = retrieve(case/'policies.json')
    actual = _policies(identity, seed, retrieve(case/'updates.json'), read(RELEASE/'input_check.json'),
                       _policy_hash(sampler), tokenizer)
    if policies != actual or len(entries) != 32:
        raise ValueError('Changed frozen evaluation inputs')
    for point, label in enumerate(POINTS):
        policy = sampler if label == 'initial' else restore_arm(case, identity, seed, label[0], 32)
        policy.requires_grad_(False)
        device = _activate(policy)
        if str(device) != policies['devices'][label]:
            raise ValueError('Unexpected evaluation sampling device')
        if policy.training or _policy_hash(policy) != policies[label]:
            raise ValueError('Evaluation weights do not match the policy receipt')
        folder = case/'eval'/label
        sealed = folder/'complete.json'
        receipts = sorted(folder.glob('[0-9]*.json'))
        if (len(receipts) > len(entries) or any(path.name != f'{i:02d}.json' for i, path in enumerate(receipts))
                or (case/'finished.json').exists() and not sealed.is_file()):
            raise ValueError('Missing or reordered sealed self-evaluation receipt')
        hashes = []
        for index, (question, prompt) in enumerate(entries):
            check_time()
            path = folder/f'{index:02d}.json'
            binding = _binding(policies, label, index, question, prompt, purpose='eval')
            if path.exists():
                trace = _eval_trace(path, binding, question, prompt, tokenizer, valid)
            else:
                if sealed.exists():
                    raise ValueError('Missing previously sealed evaluation')
                if index % 8 == 0:
                    runtime11.budget_event(case, 'eval', 32*point+index, 96)
                trace, parts = draw(policy, tokenizer, valid, question, prompt, seed, 'eval')
                del parts
                _verify_trace(trace, question, prompt, seed, 'eval', tokenizer, valid, device=device)
                record(path, dict(trace=trace, binding=binding))
            hashes.append(digest(trace))
        if _policy_hash(policy) != policies[label]:
            raise ValueError('Evaluation policy changed during sampling')
        record(sealed, dict(label=label, policy=digest(policies), traces=hashes))
        del policy
        if device.type == 'npu':
            torch.npu.empty_cache()
        print('EVAL', seed, label, len(entries), flush=True)


def _participants(folder, execution):
    members = [retrieve(folder/f'{seed}.json') for seed in SEEDS]
    for member, expected in zip(members, SEEDS, strict=True):
        if (member['seed'] != expected or member['execution'] != execution
                or member['phase'] != folder.name):
            raise ValueError('Wrong phase, freeze or barrier participant')
        if folder.name == 'calibration':
            fit = retrieve(folder.parents[1]/'seeds'/str(expected)/'calibration.json')
            if member['sha256'] != digest(fit):
                raise ValueError('Stale calibration receipt at the holdout barrier')
    return members


def _check_barrier(root, name, execution, seed, value):
    folder = root/'barriers'/name
    members = _participants(folder, execution)
    if (retrieve(folder/'complete.json') != [digest(m) for m in members]
            or members[SEEDS.index(seed)]['sha256'] != digest(value)):
        raise ValueError('Barrier seal mismatch')


def barrier(root, name, seed, value):
    folder = root/'barriers'/name
    execution = digest(read(root/'execution_freeze.json'))
    if (folder/'complete.json').exists():
        _check_barrier(root, name, execution, seed, value)
        return
    record(folder/f'{seed}.json', dict(seed=seed, execution=execution, phase=name, sha256=digest(value)))
    while not all((folder/f'{s}.json').exists() for s in SEEDS):
        check_time()
        time.sleep(1)
    members = _participants(folder, execution)
    record(folder/'complete.json', [digest(m) for m in members])


def _selection_ids(plan):
    return {key: [row['semantic_id'] for row, _ in entries] for key, entries in plan.items()}


def _inputs(seed, identity):
    from transformers import AutoTokenizer
    info = read(RELEASE/'input_check.json')
    plan = selection(Path(info['dataset_check']['root']), read(RELEASE/'split_summary.json'), seed, identity['tier'])
    tokenizer = AutoTokenizer.from_pretrained(info['model_check']['model'], local_files_only=True)
    return plan, tokenizer, set(tokenizer.get_vocab().values())


def _finish(case, execution, seed):
    return dict(seed=seed, execution=execution, steps=32,
                records={name: digest(retrieve(case/name)) for name in
                         ('selection.json', 'policies.json', 'updates.json', 'calibration.json')},
                batches={p.relative_to(case).as_posix(): digest(retrieve(p)) for p in
                         sorted((case/'diagnostics').glob('*/batch_*.json'))},
                evaluation={point: digest(retrieve(case/'eval'/point/'complete.json')) for point in POINTS})


def run(root, release, slot):
    import torch
    import torch_npu
    import verl.utils.activation_offload
    from policy import load
    from train11 import restore_arm, train
    import gram11
    import stats11
    seed = SEEDS[slot]
    case = root/'seeds'/str(seed)
    identity = read(root/'execution_freeze.json')
    if (torch.npu.device_count() != 2 or os.environ['EXP002_PAIR'] != runtime11.pair_for(slot)
            or release.resolve() != RELEASE.resolve()):
        raise RuntimeError('Unexpected release or device pair')
    plan, tokenizer, valid = _inputs(seed, identity)
    record(case/'selection.json', _selection_ids(plan))
    sampler = load(MODEL, 0, learner=False)
    questions, prompts = zip(*plan['train'])
    update = train(case, identity, seed, sampler, tokenizer, valid, questions, prompts, 32)
    record(case/'updates.json', update['updates'])
    policies = _policies(identity, seed, update['updates'], read(release/'input_check.json'),
                         _policy_hash(sampler), tokenizer)
    record(case/'policies.json', policies)
    barrier(root, 'training', seed, update['last_index_sha256'])
    torch.npu.empty_cache()
    learner = restore_arm(case, identity, seed, 'A', 32)
    initial = load(MODEL, 1, learner=False)
    cache = gram11.FrozenLogits(initial)
    parallel = gram11.parallel_replay(learner, initial, case, identity, seed, 32)
    diagnostics = case/'diagnostics'
    cal = diagnose(diagnostics, 'cal', plan['cal'], seed, sampler, tokenizer, valid,
                   learner, initial, cache, parallel=parallel)
    calibration = stats11.fit(cal)
    record(case/'calibration.json', calibration)
    barrier(root, 'calibration', seed, calibration)
    hold = diagnose(diagnostics, 'hold', plan['hold'], seed, sampler, tokenizer, valid,
                   learner, initial, cache, parallel=parallel)
    barrier(root, 'hold', seed, hold)
    del learner
    learner = load(MODEL, 1, learner=True)
    if parallel is not None:
        parallel = parallel.original(learner, initial)
    repeated = diagnose(diagnostics, 'initial', plan['cal'][:4]+plan['hold'][:4], seed, sampler,
                         tokenizer, valid, learner, initial, cache, parallel=parallel)
    for row, replay in zip(cal[:4]+hold[:4], repeated, strict=True):
        stats11.verify_pair(row, replay, seed)
    barrier(root, 'initial', seed, repeated)
    print('CACHE', seed, *gram11.cache_totals(cache, parallel), flush=True)
    del cache, learner, initial, parallel
    torch.npu.empty_cache()
    evaluate(case, plan['eval'], sampler, tokenizer, valid, identity, seed)
    record(case/'finished.json', _finish(case, digest(identity), seed))


def collect(root, seed):
    """Re-open each raw trace and sealed row before permitting bootstrap analysis."""
    from train11 import _history
    import stats11
    if seed not in SEEDS:
        raise ValueError('Unexpected seed')
    case = root/'seeds'/str(seed)
    identity = read(root/'execution_freeze.json')
    execution = digest(identity)
    if retrieve(case/'finished.json') != _finish(case, execution, seed):
        raise ValueError('Seed completion seal mismatch')
    plan, tokenizer, valid = _inputs(seed, identity)
    if retrieve(case/'selection.json') != _selection_ids(plan):
        raise ValueError('Frozen prompt selection changed')
    expected_schedule = dict(ids=[row['semantic_id'] for row, _ in plan['train']],
                             prompts_sha256=digest([prompt for _, prompt in plan['train']]))
    if (read(case/'schedule.json') != expected_schedule
            or read(case/'training_identity.json') != dict(seed=seed, identity=identity, engineering=False)):
        raise ValueError('Training identity or prompt schedule mismatch')
    updates = retrieve(case/'updates.json')
    history = _history(case, identity, seed)
    if len(updates) != 32 or len(history) != 32:
        raise ValueError('Incomplete paired SGD journal')
    for entry, update in zip(history, updates, strict=True):
        expected = dict(entry['update'], save_s=entry['save_s'], save_end=entry['save_end'],
                        finished=entry['finished'], elapsed_s=entry['update']['compute_s']+entry['save_s'])
        if update != expected:
            raise ValueError('Training summary disagrees with checkpoint index')
    _check_barrier(root, 'training', execution, seed, digest(history[-1]))
    policies = retrieve(case/'policies.json')
    if policies != _policies(identity, seed, updates, read(RELEASE/'input_check.json'), policies['initial'], tokenizer):
        raise ValueError('Diagnostic policy or tokenizer identity changed')
    result = dict(seed=seed, calibration=retrieve(case/'calibration.json'), batches=[], eval={}, updates=updates)
    plan['initial'] = plan['cal'][:4]+plan['hold'][:4]
    for name in ('cal', 'hold', 'initial'):
        result[name] = []
        for start in range(0, len(plan[name]), 8):
            segment = plan[name][start:start+8]
            rows, basis = _load_batch(case/'diagnostics', name, start, segment, policies, tokenizer, valid)
            result[name].extend(rows)
            if name == 'hold':
                result['batches'].append(basis)
        if name == 'cal':
            if result['calibration'] != stats11.fit(result['cal']):
                raise ValueError('Invalid sealed calibration')
            _check_barrier(root, 'calibration', execution, seed, result['calibration'])
        else:
            _check_barrier(root, name, execution, seed, result[name])
    for row, initial in zip(result['cal'][:4]+result['hold'][:4], result['initial'], strict=True):
        stats11.verify_pair(row, initial, seed)
    for label in POINTS:
        folder = case/'eval'/label
        traces = []
        for index, (row, prompt) in enumerate(plan['eval']):
            binding = _binding(policies, label, index, row, prompt, purpose='eval')
            traces.append(_eval_trace(folder/f'{index:02d}.json', binding, row, prompt, tokenizer, valid))
        seal = dict(label=label, policy=digest(policies), traces=[digest(t) for t in traces])
        if retrieve(folder/'complete.json') != seal:
            raise ValueError('Invalid self-evaluation seal')
        result['eval'][label] = traces
    return result
