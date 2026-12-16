"""Run one real Qwen3-1.7B paired engineering update on the isolated author_smoke split.

The baseline uses one interpreter, thread overlap and the released learner.
The candidate uses separate learner processes and one shared frozen sampler.
Both commit and reload paired master weights using EXP-003's storage format.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback

from probe import NAME, PARAMS, ROOT, initialize, pair_slot, sample_group, smoke

STORE = Path('/root/work/filestorage/ckpt/exp003/engineering-opt2-20261215')
ARMS = ('A', 'B')


def learner_for(arm):
    import torch
    from accelerated_learner import _graphs
    from policy import load
    from recovery_gate import TrialLearner
    index = ARMS.index(arm)
    model = load(NAME, index, learner=True)
    _graphs(model, torch.device(f'npu:{index}'))
    return TrialLearner(model)


def paired_store(name):
    from checkpoints import Checkpoints, digest, file_hash
    from policy_storage import Policy
    from runtime11 import SEEDS
    files = {path.name: file_hash(path) for path in sorted(Path(__file__).parent.glob('*.py'))}
    policy = Policy.for_model('1.7B', name, SEEDS[pair_slot()], digest(files), milestones=(1,))
    if 'GSC_ACCEPT17_SLOT' in os.environ:
        return Checkpoints(STORE.with_name('engineering-six-20261216'), policy, hash_workers=2)
    return Checkpoints(STORE, policy)


def checked_draw(inputs, index):
    from runtime11 import digest
    start = time.perf_counter()
    trace, parts = sample_group(inputs, index)
    trace.update(position=index, step=1 + index // 8)
    return trace, parts, time.perf_counter()-start, digest(trace)


def consume(learner, arm, trace, parts, key, gradients, *, optimized):
    import torch
    from accelerated_learner import _check_group
    from fast_learner import replay
    from objective import backward_fp32
    from runtime11 import digest
    index = ARMS.index(arm)
    torch.npu.set_device(index)
    device = next(learner.model.parameters()).device
    start = time.perf_counter()
    if digest(trace) != key:
        raise ValueError('Rollout changed during handoff')
    _check_group(parts, learner.model.config.vocab_size)
    for i, (ids, center, lengths) in enumerate(parts):
        ref = trace['normalization'][i]
        if (list(center.shape) != ref['shape'] or lengths != ref['lengths']
                or sha256(memoryview(center.numpy()).cast('B')).hexdigest() != ref['effective_sha256']):
            raise ValueError('Changed normalized q or lengths')
        for lane, length in enumerate(lengths):
            if ids[:length, lane, 0].tolist() != trace['outcomes'][i*2+lane]['tokens']:
                raise ValueError('Changed token')
    verified = time.perf_counter()
    if any(trace['advantages']):
        prefix = torch.tensor([trace['prompt']]*2, device=device)
        for i, (cpu_ids, cpu_q, lengths) in enumerate(parts):
            ids = cpu_ids.to(device)
            q = cpu_q.to(device) if arm == 'B' else None
            weights = torch.tensor(trace['advantages'][2*i:2*i+2], device=device)
            factors = weights * (torch.arange(len(ids), device=device)[:, None] <
                                 torch.tensor(lengths, device=device))
            if optimized:
                terms = replay(learner.model, prefix, ids, q, factors, arm, tail=True, vector_b=True)
            else:
                import accelerated_learner
                if arm == 'B':
                    # The released B path for this size exposes scores only.
                    outputs = accelerated_learner.replay(learner.model, prefix, ids, q, None, arm, trace=True)
                    terms = [-(s * f).sum() for (s, _), f in zip(outputs, factors, strict=True)]
                    del outputs
                else:
                    terms = accelerated_learner.replay(learner.model, prefix, ids, None, factors, arm)
            backward_fp32(learner.model, terms, gradients)
            del terms, ids, q
    torch.npu.synchronize()
    return dict(position=trace['position'], trace_sha256=key, check_s=verified-start,
                backward_s=time.perf_counter()-verified, peak=torch.npu.max_memory_allocated())


def step(learner, arm, gradients, traces, streak=0):
    import torch
    from recovery_gate import tensor_digest
    from train11 import _batch, _update
    torch.npu.set_device(ARMS.index(arm))
    start = time.perf_counter()
    stats = _batch(traces, streak)
    if stats['mixed_groups'] and (len(gradients) != 310 or sum(t.numel() for t in gradients.values()) != PARAMS):
        raise ValueError('Missing gradient')
    grad = tensor_digest(gradients)
    count = [trace['valid_tokens'] for trace in traces]
    info = _update(learner, gradients, count, stats['mixed_groups'])
    if info['valid_tokens'] != stats['valid_tokens'] or (
            stats['mixed_groups'] and min(info['norm'], info['delta_l2']) <= 0):
        raise ValueError('Update failed')
    return dict(arm=arm, grad_sha256=grad, update=info, seconds=time.perf_counter()-start)


def save(learner, arm, directory, traces):
    import torch
    from learner_state import save_rank
    rng = {str(i): [torch.tensor(list(bytes.fromhex(row['end'])), dtype=torch.uint8)
                    for row in trace['rng']['streams']] for i, trace in enumerate(traces)}
    return save_rank(directory, arm, 0, learner.master, learner.optimizer, rng_state=rng)


def worker(arm, pipe, directory):
    try:
        initialize(directory / f'worker_{arm}')
        import torch
        torch.set_num_threads(6)
        learner = learner_for(arm)
        from fast_learner import prepare_buckets, release_buckets
        prepare_buckets(learner.model)
        gradients, traces = {}, []
        pipe.send(('ready', arm))
        for i in range(8):
            trace, parts, key = pipe.recv()
            if trace['position'] != i:
                raise ValueError('Group order changed')
            info = consume(learner, arm, trace, parts, key, gradients, optimized=True)
            traces.append(trace)
            del parts
            pipe.send(('group', info))
        if pipe.recv() != 'update':
            raise ValueError('Update barrier')
        pipe.send(('step', step(learner, arm, gradients, traces)))
        gradients.clear()
        release_buckets(learner.model)
        dest = pipe.recv()
        pipe.send(('saved', save(learner, arm, dest, traces)))
    except BaseException:
        pipe.send(('error', traceback.format_exc()))
        raise
    finally:
        pipe.close()


def receive(pipe, expected):
    if not pipe.poll(900):
        raise TimeoutError(expected)
    name, info = pipe.recv()
    if name != expected:
        raise RuntimeError(f'Expected {expected}, got {name}: {info}')
    return info


def run(name, mode, folder, reference):
    from runtime11 import publish, read, digest, release_sampler
    from single_training import prefetched
    from train11 import _batch
    import torch
    torch.set_num_threads(6)
    store = paired_store(name)
    start = time.perf_counter()
    split = mode == 'process'
    processes, ports, learners = {}, {}, {}
    context = mp.get_context('spawn')
    try:
        if split:
            for arm in ARMS:
                local, peer = context.Pipe()
                job = context.Process(target=worker, args=(arm, peer, folder))
                job.start()
                peer.close()
                processes[arm], ports[arm] = job, local
        else:
            learners = {arm: learner_for(arm) for arm in ARMS}
        inputs = smoke()
        if split:
            for arm in ARMS:
                if receive(ports[arm], 'ready') != arm:
                    raise ValueError('Learner mapping')
        previous = read(ROOT/reference/'result.json') if reference else None
        # Warm up the real sampler graphs once and bind the first group to the original receipt.
        warm, warm_parts = sample_group(inputs)
        if pair_slot() == 0 and warm != read(ROOT/'baseline01'/'trace.json'):
            raise ValueError('Warmup trace differs')
        del warm_parts
        started = time.perf_counter()
        traces, metrics = [], []
        gradients = {arm: {} for arm in ARMS}
        print('READY', mode, started-start, flush=True)
        with ThreadPoolExecutor(1) as prepare, ThreadPoolExecutor(1) as second:
            with closing(prefetched(lambda n: checked_draw(inputs, n), 0, 8, prepare, depth=2)) as groups:
                for pos, (trace, parts, draw_s, key), wait_s in groups:
                    if pos == 0 and trace != dict(warm, position=0, step=1):
                        raise ValueError('Different draw after sampler warmup')
                    if previous and previous['keys'][pos] != key:
                        raise ValueError('Baseline and candidate samples differ')
                    before = time.perf_counter()
                    publish(folder/f'group_{pos}.json', trace)
                    traces.append(trace)
                    if split:
                        # One host allocation for q. Raw multinomial evidence stays with the sampler.
                        shared = [(ids.contiguous().share_memory_(), q.detach().share_memory_(), lengths)
                                  for ids, q, lengths in parts]
                        for arm in ARMS:
                            ports[arm].send((trace, shared, key))
                        results = {arm: receive(ports[arm], 'group') for arm in ARMS}
                        del shared
                    else:
                        pending = second.submit(consume, learners['B'], 'B', trace, parts, key,
                                                gradients['B'], optimized=False)
                        first = consume(learners['A'], 'A', trace, parts, key, gradients['A'], optimized=False)
                        results = dict(A=first, B=pending.result())
                    del parts
                    if any(row['trace_sha256'] != key or row['position'] != pos for row in results.values()):
                        raise ValueError('A/B trajectory mismatch')
                    row = dict(position=pos, seconds=time.perf_counter()-before, arms=results,
                               draw_s=draw_s, wait_s=wait_s, tokens=trace['valid_tokens'])
                    metrics.append(row)
                    publish(folder/f'timing_{pos}.json', row)
                    print('GROUP', mode, pos, row['tokens'], round(draw_s,2), round(wait_s,2),
                          round(row['seconds'],2), flush=True)
            backward_end = time.perf_counter()
            if split:
                for arm in ARMS:
                    ports[arm].send('update')
                updates = {arm: receive(ports[arm], 'step') for arm in ARMS}
            else:
                updates = {arm:step(learners[arm],arm,gradients.pop(arm),traces) for arm in ARMS}
            computed = time.perf_counter()
            for arm in ARMS:
                if previous and any(previous['updates'][arm][k] != updates[arm][k]
                                    for k in ('grad_sha256','update')):
                    publish(folder/'disagreement.json', updates)
                    raise ValueError(f'Different SGD or full gradient in arm {arm}')
            payload = dict(step=1, groups=traces, updates=updates)
            with store.stage(1, payload) as staging:
                if split:
                    for arm in ARMS:
                        ports[arm].send(staging)
                    counts = [receive(ports[arm], 'saved') for arm in ARMS]
                else:
                    counts = [save(learners[arm], arm, staging, traces) for arm in ARMS]
                if counts != [PARAMS, PARAMS]:
                    raise ValueError('Incomplete paired checkpoint')
            finished = time.perf_counter()
        release_sampler(inputs[3])
        result = dict(mode=mode, updates=updates, timing=metrics, stats=_batch(traces, 0),
                      startup_s=started-start, forward_backward_s=backward_end-started,
                      update_s=computed-backward_end, save_s=finished-computed, total_s=finished-started,
                      keys=[digest(t) for t in traces], checked_against=reference,
                      checkpoint=str(store.folder(1)))
        for p in processes.values():
            p.join(120)
            if p.exitcode != 0:
                raise RuntimeError('Worker exit error')
        publish(folder/'result.json', result)
        print('COMMITTED', mode, result['total_s'], result['stats'], flush=True)
    finally:
        for port in ports.values():
            port.close()
        for p in processes.values():
            if p.is_alive():
                p.terminate()
            p.join(30)


def restore(name, folder):
    from runtime11 import publish, read, digest, release_sampler
    from learner_state import load_rank
    from train11 import _model_receipt
    from policy import load
    from recovery_gate import TrialLearner
    from checkpoints import read as read_checkpoint
    import torch
    start = time.perf_counter()
    result = read(ROOT/name/'result.json')
    store = paired_store(name)
    path = store.recover()
    if path != store.folder(1):
        raise ValueError('Lost paired step')
    saved = read_checkpoint(path/'trace.json')
    for i, arm in enumerate(ARMS):
        learner = TrialLearner(load(NAME, i, learner=True))
        rng = load_rank(path, arm, 0, learner.master, learner.optimizer)
        learner.project()
        if _model_receipt(learner) != result['updates'][arm]['update']['state']:
            raise ValueError('Restored parameters differ')
        for j, group in enumerate(saved['groups']):
            for state, stream in zip(rng[str(j)], group['rng']['streams'], strict=True):
                if state.numpy().tobytes().hex() != stream['end']:
                    raise ValueError('Restored RNG mismatch')
        del learner
    loaded = time.perf_counter()
    inputs = smoke()
    for i, group in enumerate(saved['groups']):
        trace, parts = sample_group(inputs, i)
        trace.update(position=i, step=1)
        if trace != group or digest(trace) != result['keys'][i]:
            raise ValueError('Restored behavior differs')
        del parts
        print('REPLAY', i, trace['q_sha256'], flush=True)
    release_sampler(inputs[3])
    if len(saved['groups']) != 8 or saved['updates'] != result['updates']:
        raise ValueError('Unpaired step payload')
    receipt = dict(run=name, load_s=loaded-start, replay_s=time.perf_counter()-loaded, arms=2, groups=8,
                   seal=read_checkpoint(path/'seal.json'))
    publish(folder/'restored.json', receipt)
    print('RESTORED', receipt, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('mode', choices=['thread', 'process', 'restore'])
    parser.add_argument('--reference')
    opts = parser.parse_args()
    folder = ROOT/opts.name
    initialize(folder)
    if opts.mode == 'restore':
        restore(opts.reference, folder)
    else:
        run(opts.name, opts.mode, folder, opts.reference)
