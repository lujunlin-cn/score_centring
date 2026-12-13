"""Verify the same raw evidence at publication, resumption, handoff and aggregation."""
import math
import re

import numpy as np

from build_data import MODELS, digest, encode, rows, sha
from diagnostics import ordered_rows, positions
from policy import ATOL, DATA, VOCAB, seed_for
from reward_gate import arms, decode_outcome
from training import GROUPS, SEEDS, UPDATES, check_update, read, schedule
from interfaces import advantages


def verify_trace(trace, question, prompt, config, purpose, tokenizer, valid):
    sid = question['semantic_id']
    width = config['width']
    seeds = [seed_for(config['seed'], purpose, sid, offset) for offset in range(0, 8, width)]
    if (trace['semantic_id'] != sid or trace['prompt'] != prompt or trace['width'] != width
            or trace['seeds'] != seeds or len(trace['outcomes']) != 8 or not 0 <= trace['row_error'] <= ATOL):
        raise ValueError('Mismatched prompt, sampler or group')
    rewards, lengths, hashes = [], [], []
    for item in trace['outcomes']:
        decoded = decode_outcome(tokenizer, valid, item['tokens'], question)
        if any(item[k] != v for k, v in decoded.items()) or not re.fullmatch('[a-f0-9]{64}', item['q_sha256']):
            raise ValueError('Reward, token or q hash mismatch')
        rewards.append(decoded['reward'])
        lengths.append(len(item['tokens']))
        hashes.append(item['q_sha256'])
    if (trace['rewards'] != rewards or trace['advantages'] != advantages(rewards)
            or trace['valid_tokens'] != sum(lengths) or trace['q_sha256'] != digest(encode(hashes))):
        raise ValueError('Incorrect group statistics')
    return lengths


def verify_training(case, config, tokenizer, valid, completed, manifest=None):
    seed, name = config['seed'], config['model']
    questions = rows(DATA / 'train.jsonl')
    prompts = rows(DATA / f'{name}_train.jsonl')
    plan = schedule(seed, questions)
    if read(case / 'schedule.json') != plan:
        raise ValueError('Changed training schedule')
    identity = digest(encode([config, plan]))
    checkpoints = case / 'checkpoints'
    initial = read(DATA / 'weights.json')[name]
    if read(checkpoints / 'initial.json') != initial:
        raise ValueError('Unrecognized initial checkpoint')
    history, index = [], {'shared0': initial}
    streak = 0
    for step in range(1, completed+1):
        hashes, probabilities = [], []
        tokens = correct = mixed = collapsed = 0
        for pos in range((step-1)*GROUPS, step*GROUPS):
            path = case / 'logs' / f'group_{pos:03d}.json'
            group = read(path)
            i = plan[pos]['index']
            if group['position'] != pos or group['step'] != step:
                raise ValueError('Training log out of order')
            tokens += sum(verify_trace(group, questions[i], prompts[i], config, 'training', tokenizer, valid))
            correct += group['rewards'].count(1)
            collapsed += len({r['token_sha256'] for r in group['outcomes']}) == 1
            mixed += len(set(group['rewards'])) > 1
            hashes.append(sha(path))
            probabilities.append(group['q_sha256'])
        path = case / 'logs' / f'update_{step:02d}.json'
        update = read(path)
        streak = check_update(correct, mixed, streak)
        expected = dict(step=step, model=name, seed=seed, responses=64, prompt_groups=8, correct=correct,
                        collapse_rate=collapsed/8,
                        mixed_groups=mixed, empty_streak=streak, valid_tokens=tokens, mean_length=tokens/64, positive_rate=correct/64,
                        groups_sha256=hashes, q_sha256=digest(encode(probabilities)))
        if (any(update[k] != v for k, v in expected.items()) or list(update['arms']) != config['arms']
                or not 0 < update['elapsed_s'] < math.inf or len(update['peak_bytes']) != 2
                or min(update['peak_bytes']) <= 0 or not update['finished']):
            raise ValueError(f'Invalid training update {step}')
        for info in update['arms'].values():
            if not mixed and any(info[k] for k in ('norm', 'delta_l2', 'bf16_changes')):
                raise ValueError('Nonzero empty batch')
            if mixed and min(info['norm'], info['delta_l2']) <= 0:
                raise ValueError('Zero gradient or update on mixed batch')
            if (info['valid_tokens'] != tokens or not 0 <= info['norm'] < math.inf
                    or not 0 <= info['delta_l2'] < math.inf or info['bf16_changes'] < 0):
                raise ValueError('Invalid SGD record')
        history.append(sha(path))
        if step % 8 == 0:
            pair = read(checkpoints / f'step_{step:02d}.json')
            if list(pair) != config['arms']:
                raise ValueError('Missing paired checkpoint')
            for arm, entry in pair.items():
                expected = dict(identity=identity, step=step, arm=arm, traces=history)
                if (entry['metadata'] != expected or not re.fullmatch(f'step_{step:02d}_[a-f0-9]{{32}}/{arm}\\.pt', entry['path'])
                        or not re.fullmatch('[a-f0-9]{64}', entry['bf16'])
                        or sha(checkpoints / entry['path']) != entry['sha256']):
                    raise ValueError('Changed paired checkpoint or training history')
            index[str(step)] = pair
    if manifest is not None and manifest != index:
        raise ValueError('Unexpected checkpoint manifest')


def verify_positions(path, group, expected):
    if sha(path) != group['probability_sha256']:
        raise ValueError('Changed position archive')
    keys = {f'{lane}_{t}_{kind}' for lane, points in enumerate(expected) for t, _ in points
            for kind in ('q', 'p0', 'p', 'repeat')}
    with np.load(path, allow_pickle=False) as arrays:
        if set(arrays.files) != keys:
            raise ValueError('Missing local distribution')
        for key in keys:
            p = arrays[key]
            if (p.shape != (VOCAB,) or p.dtype != np.float32 or not np.isfinite(p).all()
                    or p.min() < 0 or abs(p.sum(dtype=np.float64)-1.) > ATOL):
                raise ValueError('Invalid local distribution')


def verify_condition(case, label, config, questions, prompts, tokenizer, valid):
    folder = case / 'verification' / label
    report = read(folder / 'summary.json')
    seed, name = config['seed'], config['model']
    order, local = ordered_rows(questions, seed, name)
    if (report['label'] != label or report['local'] != local or report['order'] != order
            or report['trajectories'] != len(order)*8 or not re.fullmatch('[0-9a-f]{32}', report['attempt'])
            or np.shape(report['gram']) != (local//2, local//2)):
        raise ValueError('Incomplete diagnostic condition')
    attempt = folder / report['attempt']
    files = {f'accuracy_{i:03d}.json' for i in range(64)}
    files.update(f'group_{i:03d}.json' for i in order)
    files.update(f'positions_{i:03d}.npz' for i in order[:local])
    if report['file_hashes'] != {file: sha(attempt / file) for file in files}:
        raise ValueError('Incomplete or changed diagnostic evidence')
    accuracy, collapse = [], []
    for i in range(64):
        trace = read(attempt / f'accuracy_{i:03d}.json')
        verify_trace(trace, questions[i], prompts[i], config, 'evaluation', tokenizer, valid)
        accuracy.append(trace['rewards'].count(1)/8)
        collapse.append(int(len({r['token_sha256'] for r in trace['outcomes']}) == 1))
    if report['collapse_by_group'] != collapse or report['collapse_rate'] != sum(collapse)/64:
        raise ValueError('Invalid collapse rate')
    if report['accuracy_by_group'] != accuracy or report['accuracy'] != sum(accuracy)/64:
        raise ValueError('Invalid evaluation accuracy')
    behaviors = {}
    for number, i in enumerate(order):
        path = case / 'verification' / f'behavior_{i:03d}.json'
        behaviors[str(i)] = sha(path)
        trace = read(path)
        lengths = verify_trace(trace, questions[i], prompts[i], config, 'diagnostic', tokenizer, valid)
        group = read(attempt / f'group_{i:03d}.json')
        sid = questions[i]['semantic_id']
        if group['index'] != i or group['semantic_id'] != sid or len(group['metrics']) != 8:
            raise ValueError('Changed diagnostic group')
        expected = []
        for lane, item in enumerate(group['metrics']):
            points = positions(lengths[lane], seed_for(seed, 'positions', sid, lane)) if number < local else []
            expected.append(points)
            if (item['response_tokens'] != lengths[lane] or item['reward'] != trace['rewards'][lane]
                    or not 0 <= item['full_energy'] < math.inf
                    or [(p['position'], p['ht_weight']) for p in item.get('positions', [])] != points):
                raise ValueError('Mismatched diagnostic trajectory')
        if number < local:
            verify_positions(attempt / f'positions_{i:03d}.npz', group, expected)
    if behaviors != report['behavior_hashes']:
        raise ValueError('Changed behavior traces')
    return sha(folder / 'summary.json')


def check_case(case, candidate=None):
    from transformers import AutoTokenizer
    root, name, seed = case.parents[1], case.parent.name, int(case.name)
    freeze = read(root / 'execution_freeze.json')
    config = read(case / 'run_manifest.json')
    if (name not in MODELS or seed not in SEEDS or case.name != str(seed)
            or config != dict(model=name, seed=seed, arms=list(arms(name)), width=freeze['gates']['widths'][name],
                              execution_sha256=sha(root / 'execution_freeze.json'))):
        raise ValueError('Wrong model, seed, arm or execution freeze')
    weights = read(DATA / 'weights.json')[name]
    tokenizer = AutoTokenizer.from_pretrained(weights['path'], local_files_only=True)
    valid = set(tokenizer.get_vocab().values())
    verify_training(case, config, tokenizer, valid, UPDATES, read(case / 'checkpoint_manifest.json'))
    labels = ['shared0', 'A16', 'B16', 'A64', 'B64'] if name == MODELS[0] else ['shared0', 'A64']
    test = rows(DATA / 'test.jsonl')
    prompts = rows(DATA / f'{name}_test.jsonl')
    hashes = {label: verify_condition(case, label, config, test, prompts, tokenizer, valid) for label in labels}
    outcome = read(case / 'outcome.json') if candidate is None else candidate
    if outcome != dict(status='MEASURED', conditions=labels, measurements=hashes, updates=64,
                       responses=4096, checkpoints=sha(case / 'checkpoint_manifest.json')):
        raise ValueError('Incomplete case outcome')
    return outcome
