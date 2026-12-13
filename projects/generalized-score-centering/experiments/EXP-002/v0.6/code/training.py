"""Frozen-sampler SGD and restartable paired training for EXP-002 v0.6."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import sys
import time
import uuid

import torch

from build_data import digest, encode, rows, sha
from policy import DATA, load, seed_for
from interfaces import advantages
from recovery_gate import TrialLearner, tensor_digest
from reward_gate import arms, generate

# These modules are packaged beside this file. The source tree keeps the reviewed probes in engineering/.
if not Path(__file__).with_name('kv_replay.py').exists():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'engineering'))
from graph_sampling import generate as generate_behavior
from kv_replay import accumulate_prefix as accumulate_group

SEEDS = (2026121102, 2026121103, 2026121104)
UPDATES = 64
GROUPS = 8


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def publish(path, value):
    """Commit a new record, or require an exact replay of a committed record."""
    payload = encode(value) + b'\n'
    if path.exists():
        if path.read_bytes() != payload:
            raise RuntimeError(f'Replay mismatch at {path}')
        return
    temporary = path.with_suffix(f'.{uuid.uuid4().hex}.pending')
    with temporary.open('xb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.rename(path)


def schedule(seed, train):
    order = random.Random(seed_for(seed, 'schedule')).sample(range(len(train)), GROUPS * UPDATES)
    return [dict(index=i, semantic_id=train[i]['semantic_id']) for i in order]


def rollout(model, tokenizer, valid, question, prompt, width, seed, purpose):
    sample_group = generate_behavior if width == 2 and purpose in ('training', 'diagnostic') else generate
    outcomes, parts, seeds, error = sample_group(model, tokenizer, valid, prompt, question, width,
                                                 seed=seed, purpose=purpose)
    rewards = [item['reward'] for item in outcomes]
    trace = dict(semantic_id=question['semantic_id'], prompt=prompt, seeds=seeds, width=width,
                 outcomes=outcomes, row_error=error, rewards=rewards,
                 advantages=advantages(rewards),
                 valid_tokens=sum(len(item['tokens']) for item in outcomes),
                 q_sha256=digest(encode([item['q_sha256'] for item in outcomes])))
    return trace, parts


def checkpoint(folder, learners, identity, step, traces):
    # Publish the paired index last. An interrupted save leaves an unreferenced attempt.
    directory = folder / f'step_{step:02d}_{uuid.uuid4().hex}'
    directory.mkdir()
    result = {}
    for arm, learner in learners.items():
        file = directory / f'{arm}.pt'
        metadata = dict(identity=identity, step=step, arm=arm, traces=traces)
        result[arm] = dict(path=file.relative_to(folder).as_posix(), sha256=learner.save(file, metadata),
                           metadata=metadata, bf16=tensor_digest(dict(learner.model.named_parameters())))
    publish(folder / f'step_{step:02d}.json', result)
    return result


def restore(folder, learners, identity, step, traces):
    index = read(folder / f'step_{step:02d}.json')
    if set(index) != set(learners):
        raise ValueError('Incomplete paired checkpoint')
    for arm, learner in learners.items():
        entry = index[arm]
        expected = dict(identity=identity, step=step, arm=arm, traces=traces)
        if entry['metadata'] != expected:
            raise ValueError('Wrong training identity or history')
        learner.restore(folder / entry['path'], entry['sha256'], expected)
        if tensor_digest(dict(learner.model.named_parameters())) != entry['bf16']:
            raise ValueError('Restored learner does not match BF16 state')
    return index


def check_update(correct, mixed, streak):
    if not 0 <= mixed <= GROUPS or not mixed <= correct <= 64 - mixed:
        raise ValueError('Invalid training batch statistics')
    if mixed:
        return 0
    if correct % 8:
        raise ValueError('Nonconstant rewards with zero mixed groups')
    if streak >= 3:
        raise RuntimeError('Four consecutive batches with zero advantage, stopped before SGD')
    return streak + 1


def take_step(learner, gradients, counts, mixed):
    # Identical rewards in all eight groups give exactly zero advantages.
    if bool(gradients) != bool(mixed):
        raise ValueError('Accumulated gradients disagree with mixed groups')
    if not mixed:
        gradients = {key: torch.zeros_like(p) for key, p in learner.master.items()}
    info = learner.step(gradients, counts, require_signal=bool(mixed))
    if not mixed and any(info[key] != 0 for key in ('norm', 'delta_l2', 'bf16_changes')):
        raise ValueError('A zero-advantage batch changed parameters')
    return info


def train(case, sampler, tokenizer, valid, config):
    name, seed, width = config['model'], config['seed'], config['width']
    train_rows = rows(DATA / 'train.jsonl')
    prompts = rows(DATA / f'{name}_train.jsonl')
    plan = schedule(seed, train_rows)
    publish(case / 'schedule.json', plan)
    identity = digest(encode([config, plan]))
    learners = {arm: TrialLearner(load(name, 1)) for arm in arms(name)}
    folder = case / 'checkpoints'
    folder.mkdir(exist_ok=True)
    logs = case / 'logs'
    base = read(DATA / 'weights.json')[name]
    publish(folder / 'initial.json', base)
    index = {'shared0': base}
    traces = []
    saved = sorted(folder.glob('step_??.json'))
    completed = 8 * len(saved)
    if completed > UPDATES or [p.name for p in saved] != [f'step_{n:02d}.json' for n in range(8, completed+1, 8)]:
        raise ValueError('Non-contiguous recovery history')

    def draw(position):
        i = plan[position]['index']
        trace, parts = rollout(sampler, tokenizer, valid, train_rows[i], prompts[i], width, seed, 'training')
        trace.update(position=position, step=position // GROUPS + 1)
        publish(logs / f'group_{position:03d}.json', trace)
        return trace, parts

    for step in range(1, completed+1):
        group_hashes = [sha(logs / f'group_{i:03d}.json') for i in range((step-1)*GROUPS, step*GROUPS)]
        update = read(logs / f'update_{step:02d}.json')
        if update['groups_sha256'] != group_hashes:
            raise ValueError('Changed training log')
        traces.append(sha(logs / f'update_{step:02d}.json'))
        if step % 8 == 0:
            index[str(step)] = read(folder / f'step_{step:02d}.json')
    if completed:
        from verify_case import verify_training
        verify_training(case, config, tokenizer, valid, completed)
        restore(folder, learners, identity, completed, traces)
        for position in range((completed-1)*GROUPS, completed*GROUPS):
            draw(position)
        print('RESTORED', name, seed, completed, flush=True)

    # The hashed update journal carries the streak across every paired checkpoint.
    streak = read(logs / f'update_{completed:02d}.json')['empty_streak'] if completed else 0
    for step in range(completed + 1, UPDATES + 1):
        started = time.monotonic()
        for device in (0, 1):
            torch.npu.reset_peak_memory_stats(device)
        accumulators = {arm: {} for arm in learners}
        counts, group_hashes, q_hashes = [], [], []
        mixed = correct = collapsed = 0
        for position in range((step-1)*GROUPS, step*GROUPS):
            trace, parts = draw(position)
            counts.append(trace['valid_tokens'])
            group_hashes.append(sha(logs / f'group_{position:03d}.json'))
            q_hashes.append(trace['q_sha256'])
            correct += trace['rewards'].count(1)
            collapsed += len({r['token_sha256'] for r in trace['outcomes']}) == 1
            if trace['advantages'] != advantages(trace['rewards']):
                raise RuntimeError('Rollout advantages mismatch')
            if len(set(trace['rewards'])) > 1:
                mixed += 1
                for arm, learner in learners.items():
                    accumulate_group(learner.model, trace['prompt'], parts, trace['rewards'], arm, accumulators[arm])
            del parts
        if not mixed and streak == 3:
            publish(logs / 'stopped.json', dict(step=step, seed=seed, model=name, empty_streak=4,
                                               groups_sha256=group_hashes, reason='zero_advantage'))
        streak = check_update(correct, mixed, streak)
        steps = {arm: take_step(learner, accumulators.pop(arm), counts, mixed) for arm, learner in learners.items()}
        update = dict(model=name, seed=seed, step=step, prompt_groups=8, responses=64,
                      correct=correct, positive_rate=correct/64, mixed_groups=mixed, empty_streak=streak, collapse_rate=collapsed/8,
                      valid_tokens=sum(counts), mean_length=sum(counts)/64, arms=steps,
                      groups_sha256=group_hashes, q_sha256=digest(encode(q_hashes)))
        path = logs / f'update_{step:02d}.json'
        if path.exists():
            previous = read(path)
            for key in ('elapsed_s', 'peak_bytes', 'finished'):
                update[key] = previous[key]
        else:
            update.update(elapsed_s=time.monotonic()-started, finished=datetime.now(timezone.utc).isoformat(),
                          peak_bytes=[torch.npu.max_memory_allocated(i) for i in (0, 1)])
        publish(path, update)
        traces.append(sha(path))
        print('UPDATE', name, seed, step, correct, mixed, steps, flush=True)
        if step % 8 == 0:
            index[str(step)] = checkpoint(folder, learners, identity, step, list(traces))
    publish(case / 'checkpoint_manifest.json', index)
    return index
