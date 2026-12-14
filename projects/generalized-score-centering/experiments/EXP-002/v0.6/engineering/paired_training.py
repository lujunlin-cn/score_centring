"""One EXP-002 0.6B seed split across two hosts, with the original paired journal.

Run both arms within the same fresh ``rounds/<session>/pairs/<seed>`` directory.
The frozen training entry point supplies the identical config and supervision.
Only the A process publishes the case manifest, group logs, paired SGD updates,
checkpoint indices and final training manifest. The B process owns its local
model, FP32 master and gradients and writes B.pt in the agreed directory.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import math
import os
import time
import uuid

import torch

from accelerated_learner import accumulate_group
from build_data import MODELS, digest, encode, rows, sha
from fused_behavior import tensor_hash
from fused_rollout import generate
from interfaces import advantages
from policy import DATA, load
from preflight_8card import now
from recovery_gate import TrialLearner, tensor_digest
from training import GROUPS, SEEDS, UPDATES, check_update, publish, read, schedule, take_step
from verify_case import verify_trace, verify_training


class Pair:
    """Append-only per-arm receipts. A separate session is required on restart."""
    def __init__(self, directory, arm, timeout=1200, *, roles=('A', 'B')):
        if len(roles) != 2 or roles[0] == roles[1] or arm not in roles:
            raise ValueError('Expected one of two distinct worker roles')
        self.arm = arm
        self.publisher = roles[0]
        self.folder = directory / arm
        self.peer = directory / roles[1-roles.index(arm)]
        self.timeout = timeout
        self.folder.mkdir(parents=True, exist_ok=False)
        self.channel = self.folder / 'published.log'
        self.channel.touch(exist_ok=False)

    def _notify(self, path):
        # One writer per fresh arm directory. Reopening an existing file avoids
        # caching ENOENT for a receipt name before its atomic rename on NFS.
        notice = digest(os.fsencode(path.absolute())).encode() + b'\n'
        with self.channel.open('ab') as stream:
            stream.write(notice)
            stream.flush()
            os.fsync(stream.fileno())

    def _announced(self, path):
        try:
            notices = (self.peer / 'published.log').read_bytes()
        except FileNotFoundError:
            return False
        # A partial trailing line never authorizes a read. Every receipt still
        # goes through the original JSON, value and digest checks.
        finished = notices.split(b'\n')[:-1]
        failure = digest(os.fsencode((self.peer / 'failure.json').absolute())).encode()
        if failure in finished:
            raise RuntimeError(f'Partner failed while waiting for {path.name}')
        return digest(os.fsencode(path.absolute())).encode() in finished

    @contextmanager
    def guard(self):
        try:
            yield
        except BaseException as error:
            marker = self.folder / 'failure.json'
            publish(marker, dict(time=now(), error=repr(error)))
            self._notify(marker)
            raise

    def wait(self, path, *, notified=False):
        deadline = time.monotonic()+self.timeout
        while True:
            if (self.peer / 'failure.json').exists():
                raise RuntimeError(f'Partner failed while waiting for {path.name}')
            if (not notified or self._announced(path)) and path.exists():
                value = read(path)
                if (self.peer / 'failure.json').exists():
                    raise RuntimeError(f'Partner failed while reading {path.name}')
                return value
            if time.monotonic() >= deadline:
                raise TimeoutError(f'Missing paired receipt {path.name}')
            time.sleep(.05)

    def exchange(self, key, value):
        path = self.folder / f'{key}.json'
        publish(path, value)
        self._notify(path)
        return self.wait(self.peer / path.name, notified=True)

    def agree(self, key, value):
        if self.exchange(key, value) != value:
            raise RuntimeError(f'Paired A/B mismatch at {key}')

    def commit(self, path, value):
        if self.arm == self.publisher:
            publish(path, value)
            self._notify(path)
        elif self.wait(path, notified=True) != value:
            raise RuntimeError(f'Committed evidence differs at {path.name}')
        pin = digest(encode(value) + b'\n')
        if sha(path) != pin:
            raise RuntimeError(f'Unexpected publication bytes at {path.name}')
        return pin


def group_hashes(trace, parts):
    """Hash actual full CPU pairs including the masked tail of the shorter lane."""
    if len(parts) != 4 or trace['width'] != 2:
        raise ValueError('Expected four independent pairs')
    hashes = []
    for i, (tokens, q, lengths) in enumerate(parts):
        if (len(lengths) != 2 or tokens.dtype != torch.long or tokens.shape != (max(lengths), 2, 1)
                or q.dtype != torch.float32 or q.ndim != 3 or q.shape[:2] != tokens.shape[:2]
                or q.requires_grad or tokens.device.type != 'cpu' or q.device.type != 'cpu'):
            raise ValueError('Malformed pair or connected sampler distribution')
        for lane, length in enumerate(lengths):
            if (not 1 <= length <= 1024 or tokens[:length, lane, 0].tolist() != trace['outcomes'][2*i+lane]['tokens']):
                raise ValueError('Behavior token and replay input differ')
        hashes.append(dict(ids=tensor_hash(tokens), q=tensor_hash(q), lengths=lengths))
    return dict(trace=digest(encode(trace)+b'\n'), parts=hashes)


def draw(sampler, tokenizer, valid, question, prompt, config, position):
    device = next(sampler.parameters()).device
    if device.type == 'npu':
        torch.npu.set_device(device.index)
    outcomes, parts, seeds, error = generate(sampler, tokenizer, valid, prompt, question,
                                           config['width'], seed=config['seed'], purpose='training')
    rewards = [item['reward'] for item in outcomes]
    trace = dict(semantic_id=question['semantic_id'], prompt=prompt, seeds=seeds, width=config['width'],
                 outcomes=outcomes, row_error=error, rewards=rewards, advantages=advantages(rewards),
                 valid_tokens=sum(len(item['tokens']) for item in outcomes),
                 q_sha256=digest(encode([item['q_sha256'] for item in outcomes])),
                 position=position, step=position//GROUPS+1)
    verify_trace(trace, question, prompt, config, 'training', tokenizer, valid)
    return trace, parts, group_hashes(trace, parts)


def checkpoint(pair, folder, learner, identity, step, history):
    """Publish the original paired checkpoint index only after both files are durable."""
    key = f'step_{step:02d}'
    if pair.arm == 'A':
        directory = folder / f'{key}_{uuid.uuid4().hex}'
        directory.mkdir()
        announced = pair.folder / f'{key}_directory.json'
        publish(announced, directory.name)
        pair._notify(announced)
    else:
        directory = folder / pair.wait(pair.peer / f'{key}_directory.json', notified=True)
        if directory.parent != folder or directory.is_symlink() or not directory.name.startswith(key+'_'):
            raise ValueError('Unexpected paired checkpoint directory')
    metadata = dict(identity=identity, step=step, arm=pair.arm, traces=list(history))
    path = directory / f'{pair.arm}.pt'
    entry = dict(path=path.relative_to(folder).as_posix(), sha256=learner.save(path, metadata),
                 metadata=metadata, bf16=tensor_digest(dict(learner.model.named_parameters())))
    other = pair.exchange(key, entry)
    entries = dict(A=entry, B=other) if pair.arm == 'A' else dict(A=other, B=entry)
    for arm, saved in entries.items():
        expected = dict(identity=identity, step=step, arm=arm, traces=history)
        if (saved['metadata'] != expected or saved['path'] != f'{directory.name}/{arm}.pt'
                or sha(folder / saved['path']) != saved['sha256']):
            raise RuntimeError(f'Invalid paired checkpoint {arm} at {step}')
    pair.agree(f'{key}_verified', digest(encode(entries)))
    pair.commit(folder / f'{key}.json', entries)
    return entries


def restore(pair, case, learner, config, identity, tokenizer, valid):
    folder = case / 'checkpoints'
    saved = sorted(folder.glob('step_??.json'))
    completed = 8*len(saved)
    if completed > UPDATES or [p.name for p in saved] != [f'step_{i:02d}.json' for i in range(8, completed+1, 8)]:
        raise ValueError('Non-contiguous recovery history')
    index = {'shared0': read(folder / 'initial.json')}
    history = []
    streak = 0
    if completed:
        verify_training(case, config, tokenizer, valid, completed)
        history = [sha(case / 'logs' / f'update_{i:02d}.json') for i in range(1, completed+1)]
        for step in range(8, completed+1, 8):
            index[str(step)] = read(folder / f'step_{step:02d}.json')
        entry = index[str(completed)][pair.arm]
        metadata = dict(identity=identity, step=completed, arm=pair.arm, traces=history)
        learner.restore(folder / entry['path'], entry['sha256'], metadata)
        if tensor_digest(dict(learner.model.named_parameters())) != entry['bf16']:
            raise RuntimeError('Restored policy changed')
        streak = read(case / 'logs' / f'update_{completed:02d}.json')['empty_streak']
    pair.agree('restore', dict(identity=identity, step=completed, history=history,
                               checkpoints=digest(encode(index)), streak=streak))
    return index, history, streak


def gradient_ready(learner, gradients, mixed):
    if not mixed:
        if gradients:
            raise RuntimeError('Nonempty gradient on a zero-advantage step')
        return
    if gradients.keys() != learner.master.keys():
        raise RuntimeError('Incomplete local gradient')
    for name, value in gradients.items():
        if value.dtype != torch.float32 or value.shape != learner.master[name].shape:
            raise ValueError(f'Invalid FP32 gradient {name}')
    norm = torch.stack([v.norm() for v in gradients.values()]).norm().item()
    if not 0 < norm < math.inf:
        raise RuntimeError('Zero or non-finite local gradient')


def update(pair, logs, learner, gradients, counts, batch, started):
    step = batch['step']
    mixed = batch['mixed_groups']
    gradient_ready(learner, gradients, mixed)
    pair.agree(f'ready_{step:02d}', dict(batch=batch, counts=counts))
    result = take_step(learner, gradients, counts, mixed)
    peak = [torch.npu.max_memory_allocated(i) for i in (0, 1)]
    entry = dict(result=result, peak=peak)
    other = pair.exchange(f'update_{step:02d}', entry)
    a, b = (entry, other) if pair.arm == 'A' else (other, entry)
    arms = dict(A=a['result'], B=b['result'])
    for stats in arms.values():
        values = (stats['norm'], stats['delta_l2'])
        if (stats['valid_tokens'] != sum(counts) or any(not 0 <= x < math.inf for x in values)
                or (mixed and min(values) <= 0) or (not mixed and any((*values, stats['bf16_changes'])))):
            raise RuntimeError('Invalid paired SGD result')
    event = dict(batch, arms=arms)
    path = logs / f'update_{step:02d}.json'
    if pair.arm == 'A' and not path.exists():
        event.update(elapsed_s=time.monotonic()-started, finished=now(),
                     peak_bytes=[max(x, y) for x, y in zip(a['peak'], b['peak'], strict=True)])
    else:
        # After a crash between checkpoints the publisher verifies the prior
        # journal and then announces it again in this new session.
        committed = read(path) if pair.arm == pair.publisher else pair.wait(path, notified=True)
        for key in ('elapsed_s', 'finished', 'peak_bytes'):
            event[key] = committed[key]
    pin = pair.commit(path, event)
    pair.agree(f'journal_{step:02d}', pin)
    print('PAIRED_UPDATE', pair.arm, batch['seed'], step, mixed, arms, flush=True)
    return pin


def train(case, sampler, tokenizer, valid, config, pair):
    """Split training.train across two hosts, keeping the original publication format."""
    name, seed = config['model'], config['seed']
    if (name != MODELS[0] or seed not in SEEDS or config['width'] != 2 or config['arms'] != ['A', 'B']
            or case.name != str(seed) or case.parent.name != name):
        raise ValueError('Expected a frozen 0.6B A/B case')
    logs, checkpoints = case / 'logs', case / 'checkpoints'
    logs.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(exist_ok=True)
    if (logs / 'stopped.json').exists():
        raise RuntimeError('A frozen training stop was recorded')
    questions = rows(DATA / 'train.jsonl')
    prompts = rows(DATA / f'{name}_train.jsonl')
    plan = schedule(seed, questions)
    identity = digest(encode([config, plan]))
    pair.agree('identity', dict(identity=identity, weights=sha(DATA / 'weights.json')))
    pair.commit(case / 'run_manifest.json', config)
    pair.commit(case / 'schedule.json', plan)
    pair.commit(checkpoints / 'initial.json', read(DATA / 'weights.json')[name])
    learner = TrialLearner(load(name, 1))
    index, history, streak = restore(pair, case, learner, config, identity, tokenizer, valid)
    completed = len(history)

    def sample(position):
        i = plan[position]['index']
        return draw(sampler, tokenizer, valid, questions[i], prompts[i], config, position)

    def accept(position, result):
        trace, parts, hashes = result
        key = f'group_{position:03d}'
        pair.agree(key, hashes)
        path = logs / f'{key}.json'
        if pair.commit(path, trace) != hashes['trace']:
            raise RuntimeError(f'Published rollout differs from the paired trace at {position}')
        return trace, parts, hashes['trace']

    # At most one already scheduled group may be prefetched, within a single SGD step.
    # Keep the sampler device context on its own thread, including the resume check.
    with ThreadPoolExecutor(max_workers=1) as pool:
        if completed:
            for position in range((completed-1)*GROUPS, completed*GROUPS):
                accept(position, pool.submit(sample, position).result())
            print('PAIRED_RESTORED', seed, pair.arm, completed, flush=True)
        for step in range(completed+1, UPDATES+1):
            started = time.monotonic()
            for device in (0, 1):
                torch.npu.reset_peak_memory_stats(device)
            gradients = {}
            counts, group_hashes, q_hashes = [], [], []
            correct = mixed = collapsed = 0
            start = (step-1)*GROUPS
            pending = pool.submit(sample, start)
            for position in range(start, start + GROUPS):
                trace, parts, pin = accept(position, pending.result())
                pending = pool.submit(sample, position+1) if position+1 < start+GROUPS else None
                counts.append(trace['valid_tokens'])
                group_hashes.append(pin)
                q_hashes.append(trace['q_sha256'])
                correct += trace['rewards'].count(1)
                collapsed += len({item['token_sha256'] for item in trace['outcomes']}) == 1
                if len(set(trace['rewards'])) > 1:
                    mixed += 1
                    accumulate_group(learner.model, trace['prompt'], parts, trace['rewards'], pair.arm, gradients)
                del parts
            if not mixed and streak == 3:
                pair.commit(logs / 'stopped.json', dict(step=step, seed=seed, model=name, empty_streak=4,
                            groups_sha256=group_hashes, reason='zero_advantage'))
            streak = check_update(correct, mixed, streak)
            batch = dict(model=name, seed=seed, step=step, prompt_groups=GROUPS, responses=GROUPS*8,
                         correct=correct, positive_rate=correct/(GROUPS*8), mixed_groups=mixed,
                         empty_streak=streak, collapse_rate=collapsed/GROUPS, valid_tokens=sum(counts),
                         mean_length=sum(counts)/(GROUPS*8), groups_sha256=group_hashes,
                         q_sha256=digest(encode(q_hashes)))
            history.append(update(pair, logs, learner, gradients, counts, batch, started))
            del gradients
            if step % 8 == 0:
                index[str(step)] = checkpoint(pair, checkpoints, learner, identity, step, history)
    manifest = pair.commit(case / 'checkpoint_manifest.json', index)
    verify_training(case, config, tokenizer, valid, UPDATES, index)
    pair.agree('complete', dict(identity=identity, history=history, manifest=manifest))
    return index
