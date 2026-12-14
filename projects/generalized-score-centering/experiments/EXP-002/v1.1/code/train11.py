"""One single-host seed. Each step becomes visible only after both arms are durable."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
import math
from pathlib import Path
import re
import time
import uuid

import torch

from build_data import sha
from interfaces import advantages, decode
from policy import load, seed_for
from recovery_gate import TrialLearner, tensor_digest
from runtime11 import MODEL, SEEDS, budget_event, check_time, digest, draw, dual, publish, read
from single_training import prefetched
from training import check_update, take_step


ARMS = ('A', 'B')
# Record comparable Unix seconds while using a monotonic high-resolution clock
# for each process. The target job uses a single host for all three seeds.
EPOCH = time.time() - time.perf_counter()


def _learner(device=1):
    model = load(MODEL, 0, learner=True) if device == 0 else load(MODEL, 1)
    return TrialLearner(model)


def training_device(arm):
    return 0 if arm == 'A' and dual() else 1


def _model_receipt(learner):
    return dict(master_sha256=tensor_digest(learner.master),
                bf16_sha256=tensor_digest(dict(learner.model.named_parameters())),
                optimizer_sha256=digest(learner.optimizer.state_dict()))


def _metadata(identity, seed, entry, arm):
    return dict(identity=digest(identity), seed=seed, arm=arm, step=entry['step'],
                previous=entry['previous'], update_sha256=entry['update_sha256'])


def _weights(case, entry, arm):
    return case / 'checkpoints' / entry['directory'] / (arm + '.pt')


def _load_arm(case, identity, seed, entry, arm, *, device=1):
    learner = _learner(device)
    record = entry['arms'][arm]
    if digest(learner.optimizer.state_dict()) != record['state']['optimizer_sha256']:
        raise ValueError('SGD configuration changed')
    learner.restore(_weights(case, entry, arm), record['sha256'], _metadata(identity, seed, entry, arm))
    if _model_receipt(learner) != record['state']:
        raise ValueError(f'Restored master, BF16 or optimizer mismatch: {seed} {arm}')
    return learner


def _verify_trace(trace, row, prompt, seed, tokenizer, valid):
    sid = row['semantic_id']
    expected = [seed_for('v1.0', seed, 'train', sid, i) for i in range(0, 8, 2)]
    if (trace['semantic_id'] != sid or trace['prompt'] != prompt or trace['seeds'] != expected
            or trace['width'] != 2 or len(trace['outcomes']) != 8 or not 0 <= trace['row_error'] <= 2e-6):
        raise ValueError('Changed prompt, RNG or sampling probability')
    outcomes = trace['outcomes']
    for item in outcomes:
        decoded = decode(tokenizer, valid, item['tokens'], row)
        if (any(item[key] != value for key, value in decoded.items())
                or not re.fullmatch('[0-9a-f]{64}', item['q_sha256'])):
            raise ValueError('Reward replay or probability hash mismatch')
    rewards = [item['reward'] for item in outcomes]
    lengths = [len(item['tokens']) for item in outcomes]
    if (rewards != trace['rewards'] or trace['advantages'] != advantages(rewards)
            or trace['valid_tokens'] != sum(lengths)
            or digest([item['q_sha256'] for item in outcomes]) != trace['q_sha256']
            or len(trace['normalization']) != 4):
        raise ValueError('Group receipt mismatch')
    for i, part in enumerate(trace['normalization']):
        if (part['lengths'] != lengths[2*i:2*i+2]
                or not re.fullmatch('[0-9a-f]{64}', part['effective_sha256'])):
            raise ValueError('Behavior microbatch mismatch')


def _batch(traces, streak):
    correct = sum(sum(t['rewards']) for t in traces)
    mixed = sum(len(set(t['rewards'])) > 1 for t in traces)
    tokens = sum(t['valid_tokens'] for t in traces)
    collapsed = sum(len({o['token_sha256'] for o in t['outcomes']}) == 1 for t in traces)
    return dict(correct=correct, mixed_groups=mixed, empty_streak=check_update(correct, mixed, streak),
                valid_tokens=tokens, positive_rate=correct / 64, collapse_rate=collapsed / 8,
                q_sha256=digest([t['q_sha256'] for t in traces]))


def _witness(entry):
    return dict(step=entry['step'], index_sha256=digest(entry))


def _seal(folder, entry):
    # If interrupted after publishing the index, prepared.json authenticates the
    # unfinished commit. Once sealed, loss of either independent record is fatal.
    receipt = _witness(entry)
    publish(folder / f"witness_{entry['step']:02d}.json", receipt)
    publish(folder / entry['directory'] / 'sealed.json', receipt)


def _verify_index(entry, directory, *, last, recovering, legacy):
    update = entry['update']
    step = entry['step']
    seconds = (update['compute_s'], update['sgd_s'], entry['save_s'])
    if (entry['milestone'] is not (step % 8 == 0)
            or not all(0 < value < math.inf for value in seconds)
            or update['sgd_s'] > update['compute_s']):
        raise ValueError('Invalid checkpoint milestone or timing')
    witness = directory.parent / f'witness_{step:02d}.json'
    prepared = directory / 'prepared.json'
    sealed = directory / 'sealed.json'
    if (legacy and 'compute_start' not in update and 'save_end' not in entry
            and not any(path.exists() for path in (witness, prepared, sealed))):
        return
    expected = _witness(entry)
    if not prepared.exists() or read(prepared) != expected:
        raise ValueError('Checkpoint index differs from prepared digest')
    for path in (witness, sealed):
        if path.exists():
            if read(path) != expected:
                raise ValueError('Checkpoint witness digest mismatch')
        elif not (last and recovering and not sealed.exists()):
            raise ValueError('Missing checkpoint witness')
    if not 0 < update['compute_start'] < update['compute_end'] < entry['save_end'] < math.inf:
        raise ValueError('Invalid step clock order')


def _history(case, identity, seed, *, verify_files=False, recovering=False):
    """Verify the contiguous commit chain. Orphan attempt directories are retained."""
    folder = case / 'checkpoints'
    previous = digest([identity, seed])
    streak = 0
    committed = []
    indexes = sorted(folder.glob('step_*.json'))
    expected = {f'witness_{i:02d}.json' for i in range(1, len(indexes)+1)}
    if any(p.name not in expected for p in folder.glob('witness_*.json')):
        raise ValueError('Missing index for committed checkpoint witness')
    sealed = {p.parent.name for p in folder.glob('attempt_*/sealed.json')}
    # Pre-witness engineering checkpoints may only be inspected or loaded for diagnostics.
    legacy = not recovering and identity.get('engineering') is True
    for step, path in enumerate(indexes, 1):
        entry = read(path)
        if (path.name != f'step_{step:02d}.json' or step != entry['step'] or step > 32
                or entry['previous'] != previous or set(entry['arms']) != set(ARMS)
                or not re.fullmatch(f'attempt_{step:02d}_[0-9a-f]{{32}}', entry['directory'])
                or digest(entry['update']) != entry['update_sha256']):
            raise ValueError('Broken paired checkpoint chain')
        update = entry['update']
        directory = folder / entry['directory']
        _verify_index(entry, directory, last=step == len(indexes), recovering=recovering, legacy=legacy)
        sealed.discard(directory.name)
        if read(directory / 'states.json') != entry['arms']:
            raise ValueError('Paired state receipt mismatch')
        traces = [read(directory / f'group_{i}.json') for i in range(8)]
        if (update['seed'] != seed or update['step'] != step or set(update['arms']) != set(ARMS)
                or update['groups_sha256'] != [digest(t) for t in traces]
                or any(update[k] != v for k, v in _batch(traces, streak).items())):
            raise ValueError('Changed group or training receipt')
        for arm in ARMS:
            weight = _weights(case, entry, arm)
            record = entry['arms'][arm]
            if (weight.stat().st_size != record['bytes'] or record['state'] != update['arms'][arm]['state']
                    or (verify_files and sha(weight) != record['sha256'])):
                raise ValueError('Invalid paired checkpoint contents')
        streak = update['empty_streak']
        previous = digest(entry)
        committed.append(entry)
    if sealed:
        raise ValueError('Sealed checkpoint has no paired index')
    return committed


def restore_arm(case, identity, seed, arm, step, *, device=1):
    entries = _history(Path(case), identity, seed)
    if arm not in ARMS or not 1 <= step <= len(entries):
        raise ValueError('Uncommitted learner requested')
    return _load_arm(Path(case), identity, seed, entries[step-1], arm, device=device).model


def _commit(case, identity, seed, directory, previous, learners, update):
    started = time.perf_counter()
    step = update['step']
    entry = dict(step=step, milestone=step % 8 == 0, previous=previous, directory=directory.name,
                 update=update, update_sha256=digest(update), arms={})
    for arm in ARMS:
        path = _weights(case, entry, arm)
        checksum = learners[arm].save(path, _metadata(identity, seed, entry, arm))
        entry['arms'][arm] = dict(sha256=checksum, bytes=path.stat().st_size,
                                 state=update['arms'][arm]['state'])
    # This receipt fsyncs the directory containing A.pt and B.pt before publication.
    publish(directory / 'states.json', entry['arms'])
    end = time.perf_counter()
    entry['save_s'] = end - started
    entry['save_end'] = EPOCH + end
    entry['finished'] = datetime.fromtimestamp(entry['save_end'], timezone.utc).isoformat()
    publish(directory / 'prepared.json', _witness(entry))
    publish(case / 'checkpoints' / f'step_{step:02d}.json', entry)
    _seal(case / 'checkpoints', entry)
    return entry


def _accumulate(learner, trace, parts, arm, gradients):
    from accelerated_learner import accumulate_group
    accumulate_group(learner.model, trace['prompt'], parts, trace['rewards'], arm, gradients)
    device = next(learner.model.parameters()).device
    if device.type == 'npu':
        torch.npu.synchronize(device.index)


def _update(learner, gradients, counts, mixed):
    info = take_step(learner, gradients, counts, mixed)
    if not math.isfinite(info['norm']) or not math.isfinite(info['delta_l2']):
        raise ValueError('Non-finite gradient or displacement')
    clip = min(1., 1. / (info['norm'] + 1e-6))
    info['clipped'] = clip < 1.
    info['post_clip_norm'] = info['norm'] * clip
    info['state'] = _model_receipt(learner)
    return info


def train(case, identity, seed, sampler, tokenizer, valid, questions, prompts, steps, *, engineering=False):
    """Run or resume a prefix. Only the isolated engineering path allows shorter schedules."""
    check_time()
    if (seed not in SEEDS or len(questions) != len(prompts) or len(questions) < steps * 8
            or not 1 <= steps <= 32 or not engineering and (steps != 32 or len(questions) != 256)):
        raise ValueError('Unexpected paired training schedule')
    case = Path(case)
    folder = case / 'checkpoints'
    folder.mkdir(exist_ok=True, parents=True)
    if (case / 'stopped.json').exists():
        raise RuntimeError('Refusing to bypass recorded training stop')
    ids = [q['semantic_id'] for q in questions]
    if len(set(ids)) != len(ids):
        raise ValueError('Training group keys must be distinct')
    publish(case / 'training_identity.json', dict(seed=seed, identity=identity, engineering=engineering))
    if not engineering:
        publish(case / 'schedule.json', dict(ids=ids, prompts_sha256=digest(prompts)))
    start = time.perf_counter()
    history = _history(case, identity, seed, verify_files=True, recovering=True)
    completed = len(history)
    if completed > steps:
        raise ValueError('Requested step precedes current progress')
    prior = history[-1] if history else None
    streak = prior['update']['empty_streak'] if prior else 0
    previous = digest(prior) if prior else digest([identity, seed])
    learners = {}
    for arm in ARMS:
        index = training_device(arm)
        learners[arm] = _load_arm(case, identity, seed, prior, arm, device=index) if prior else _learner(index)
    device = next(sampler.parameters()).device
    npu = device.type == 'npu'

    def sample(position):
        if npu:
            torch.npu.set_device(device.index)
        before = time.perf_counter()
        row, prompt = questions[position], prompts[position]
        trace, parts = draw(sampler, tokenizer, valid, row, prompt, seed, 'train')
        _verify_trace(trace, row, prompt, seed, tokenizer, valid)
        trace.update(position=position, step=position // 8 + 1)
        return trace, parts, time.perf_counter() - before

    def backward(arm, trace, parts, gradients):
        if npu:
            torch.npu.set_device(training_device(arm))
        before = time.perf_counter()
        _accumulate(learners[arm], trace, parts, arm, gradients[arm])
        return time.perf_counter() - before

    with ThreadPoolExecutor(max_workers=1) as pool, ThreadPoolExecutor(max_workers=1) as second:
        # Each seed owns its sampler and independent parameter/optimizer copies.
        if prior:
            for i in range(8):
                trace, parts, _ = pool.submit(sample, (completed-1)*8+i).result()
                del parts
                if digest(trace) != prior['update']['groups_sha256'][i]:
                    raise ValueError('Fresh rollout mismatches last committed token or probability receipt')
            if not (folder / prior['directory'] / 'sealed.json').exists():
                _seal(folder, prior)
            print('PAIRED_RESTORED', seed, completed, flush=True)
        # Recovery after a crash between the milestone commit and its independent reload.
        if completed >= 8:
            milestone = case / 'verified_08.json'
            expected = dict(index_sha256=digest(history[7]), arms=list(ARMS))
            if not milestone.exists():
                for arm in ARMS:
                    _load_arm(case, identity, seed, history[7], arm)
            publish(milestone, expected)
        startup = time.perf_counter() - start
        for step in range(completed+1, steps+1):
            budget_event(case, 'train', step-1, steps)
            directory = folder / f'attempt_{step:02d}_{uuid.uuid4().hex}'
            directory.mkdir()
            gradients = {arm: {} for arm in ARMS}
            traces, timings = [], []
            if npu:
                for index in (0, 1):
                    torch.npu.reset_peak_memory_stats(index)
            started = time.perf_counter()
            with closing(prefetched(sample, (step-1)*8, step*8, pool, depth=2)) as groups:
                for position, (trace, parts, sample_s), wait_s in groups:
                    check_time()
                    publish(directory / f'group_{position % 8}.json', trace)
                    traces.append(trace)
                    times = dict(position=position, sample_s=sample_s, wait_s=wait_s, backward_s={})
                    if any(trace['advantages']):
                        other = second.submit(backward, 'B', trace, parts, gradients) if dual() else None
                        times['backward_s']['A'] = backward('A', trace, parts, gradients)
                        times['backward_s']['B'] = (other.result() if other is not None
                                                  else backward('B', trace, parts, gradients))
                    del parts
                    timings.append(times)
                    print('PAIRED_GROUP', seed, step, position, trace['valid_tokens'], times, flush=True)
            if streak == 3 and not any(any(t['advantages']) for t in traces):
                publish(case / 'stopped.json', dict(reason='zero_advantage', step=step, seed=seed,
                                                    directory=directory.name, empty_streak=4))
            stats = _batch(traces, streak)
            streak = stats['empty_streak']
            counts = [trace['valid_tokens'] for trace in traces]
            check_time()
            sgd_start = time.perf_counter()
            arms = {}
            for arm in ARMS:
                if npu:
                    torch.npu.set_device(training_device(arm))
                arms[arm] = _update(learners[arm], gradients.pop(arm), counts, stats['mixed_groups'])
            computed = time.perf_counter()
            update = dict(model=MODEL, seed=seed, step=step, groups_sha256=[digest(t) for t in traces],
                          prompt_groups=8, responses=64, arms=arms, timings=timings, **stats,
                          sgd_s=computed-sgd_start, compute_s=computed-started,
                          compute_start=EPOCH+started, compute_end=EPOCH+computed,
                          peak_bytes=[torch.npu.max_memory_allocated(i) for i in (0, 1)] if npu else [])
            entry = _commit(case, identity, seed, directory, previous, learners, update)
            history.append(entry)
            previous = digest(entry)
            print('PAIRED_UPDATE', seed, step, update['compute_s'], entry['save_s'], flush=True)
            if step == 8:
                for arm in ARMS:
                    fresh = _load_arm(case, identity, seed, entry, arm)
                    del fresh
                publish(case / 'verified_08.json', dict(index_sha256=previous, arms=list(ARMS)))
    updates = [dict(row['update'], save_s=row['save_s'], save_end=row['save_end'], finished=row['finished'],
                    elapsed_s=row['update']['compute_s']+row['save_s']) for row in history]
    return dict(seed=seed, steps=steps, resumed_from=completed, startup_s=startup, updates=updates,
                compute_s=sum(row['compute_s'] for row in updates), save_s=sum(row['save_s'] for row in updates),
                elapsed_s=time.perf_counter()-start, last_index_sha256=previous)
