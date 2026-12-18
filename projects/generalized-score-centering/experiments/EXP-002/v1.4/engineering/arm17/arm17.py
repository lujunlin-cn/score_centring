"""Three independent Qwen3-1.7B A learners. Engineering data only: author_smoke[0]."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime
import importlib.metadata
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import time
import traceback
import uuid

from checkpoints import digest, file_hash, publish, read, writer
from paired_step import checked_draw, consume, learner_for, save, step
from probe import DATASET, NAME, PARAMS, RELEASE, RELEASE_SHA, initialize, pair_slot, smoke
from resume17 import resume
from six17 import inventory, phase
from state17 import (PAIRS, SEEDS, SMOKE_ID, audit_step, recovery_evidence, store_for,
                     trace_digest, zero_gradient_digest)
from report17 import finish, report

HERE = Path(__file__).resolve().parent
STORAGE = Path('/root/work/filestorage/ckpt/exp002-v14-arm17')
CUTOFF = datetime.fromisoformat('2026-12-19T10:33:00+08:00').timestamp()
PROMPT = 'ac07accfa5d9a4817110dcf74aac09488506aef0b92f748f1b0df9089607bfe4'
STAGES = ('first', 'resume', 'continuous')


def stop_classification(error):
    """Classify child failures without turning recoverable device loss into a stop."""
    message = str(error).lower()
    if isinstance(error, (InterruptedError, TimeoutError)):
        return dict(category='transient_interrupt', retryable=True,
                    reason='controller interruption or wall-clock deadline')
    if isinstance(error, RuntimeError) and any(token in message for token in (
            'device lost', 'device failure', 'device reset', 'device hang',
            'heartbeat timeout', 'acl error', 'rtmodeldestroy', 'npu timeout')):
        return dict(category='transient_device', retryable=True,
                    reason='recoverable NPU/runtime failure')
    if isinstance(error, OSError) and not any(token in message for token in (
            'checkpoint', 'corrupt', 'hash', 'binding', 'insufficient', 'disk',
            'no space', 'quota', 'reserve')):
        return dict(category='transient_io', retryable=True,
                    reason='recoverable filesystem or transport failure')
    return dict(category='fatal_integrity', retryable=False,
                reason='protocol, data, checkpoint or numerical integrity failure')


def stopped_receipt(attempt, phase, error):
    classification = stop_classification(error)
    return dict(attempt=attempt, phase=phase, exception=type(error).__name__,
                error=str(error), traceback=traceback.format_exc(), **classification)


def deadline(value):
    instant = datetime.fromisoformat(value)
    if instant.tzinfo is None or instant.timestamp() > CUTOFF:
        raise ValueError('Specify a zoned deadline within the approved 24 h engineering window')
    return instant.timestamp()


def source_hash():
    scripts = [*sorted(HERE.glob('*.py')), HERE / 'previous.json']
    checksum = digest({path.name: path.read_text(encoding='utf-8') for path in scripts})
    if checksum != os.environ['GSC_ARM17_BUNDLE']:
        raise ValueError('Deployment differs from the source bundle')
    return checksum


def input_evidence():
    data = DATASET / 'data'
    manifests = read(RELEASE / 'code' / 'input_pins.json')['manifests']
    pins = {k: manifests[k] for k in ('weights.json', 'data_manifest.json', NAME + '.json')}
    for name, value in pins.items():
        if file_hash(data / name) != value:
            raise ValueError(f'Changed input manifest {name}')
    weights = read(data / 'weights.json')[NAME]
    model_pin, = [item for item in read(RELEASE / 'code' / 'model_pins.json')
                  if Path(item['path']).name == NAME]
    path = Path(model_pin['path'])
    if (weights['path'] != str(path) or weights['sha256'] != model_pin['hashes']
            or {f.name for f in path.glob('*.safetensors')} !=
               {f for f in model_pin['hashes'] if f.endswith('.safetensors')}):
        raise ValueError('Different model or shard set')
    # policy.load rehashes every model/tokenizer file on each actual model load.
    for manifest, source in [('data_manifest.json', 'smoke.jsonl'), (NAME + '.json', NAME + '_smoke.jsonl')]:
        split = read(data / manifest)['splits']['smoke']
        pins[source] = file_hash(data / source)
        if pins[source] != split['sha256']:
            raise ValueError(f'Changed engineering data {source}')
    if (read(data / 'smoke.jsonl')['semantic_id'] != SMOKE_ID
            or digest(read(data / (NAME + '_smoke.jsonl'))) != PROMPT):
        raise ValueError('Expected the original single author_smoke row and its D prompt')
    return dict(model=model_pin, data=pins)


def definition(root, stop, source, meta):
    if (meta['model'] != NAME or tuple(meta['seeds']) != SEEDS or tuple(meta['pairs']) != PAIRS
            or meta['source'] != 'author_smoke' or meta['release'] != RELEASE_SHA):
        raise ValueError('Wrong seed mapping or reference release')
    packages = {name: importlib.metadata.version(name)
                for name in ('torch', 'torch-npu', 'transformers', 'verl')}
    return dict(protocol='EXP-002/v1.4/engineering/arm17', run_id=root.name, deadline=stop,
                source_sha256=source, scripts=meta['scripts'], release=RELEASE_SHA,
                model=NAME, parameters=PARAMS, source='author_smoke', prompt_sha256=PROMPT,
                seeds=list(SEEDS), pairs=list(PAIRS), devices={'sampler': 0, 'A': 1},
                steps=2, groups_per_step=8, responses_per_group=8, width=2, prefetch=2,
                optimizer=dict(algorithm='SGD', lr=0.01, momentum=0, weight_decay=0, max_norm=1.),
                inputs=input_evidence(), python=platform.python_version(), packages=packages)


def complete_update(learner, gradients, traces, streak, stop_file, apply_step):
    from train11 import _batch, _model_receipt
    if streak == 3 and not any(any(t['advantages']) for t in traces):
        publish(stop_file, dict(category='scientific_stop', retryable=False,
                                reason='four_consecutive_zero_advantage_batches',
                                step=traces[0]['step']))
    stats = _batch(traces, streak)
    if not stats['mixed_groups']:
        before = _model_receipt(learner)
    branch = apply_step(learner, 'A', gradients, traces, streak)
    if not stats['mixed_groups']:
        # take_step materializes the zero tensor internally. An empty dict has a
        # different digest and would not attest the gradient actually consumed.
        if branch['update']['state'] != before:
            raise ValueError('Zero-advantage update changed the model or optimizer')
        branch.update(zero_before=before, grad_sha256=zero_gradient_digest(learner.master))
    gradients.clear()
    return stats, branch


def restore_step(learner, folder, draw, seed):
    from runtime11 import check_time
    saved = read(folder / 'trace.json')
    if saved['phase'] != 'first' or saved['recovery'] is not None:
        raise ValueError('Expected the first independently committed step')
    audit_step(saved, seed, 1, PROMPT, 0)
    started = time.monotonic()
    streak = resume(learner, 'A', folder)
    loaded = time.monotonic()
    for trace in saved['groups']:
        check_time()
        actual, parts, _, key = draw(trace['position'])
        del parts
        if actual != trace or key != trace_digest(trace):
            raise ValueError('Resumed token, probability, reward or generator state differs')
        print('REPLAY', seed, trace['position'], key, flush=True)
    proof = recovery_evidence(saved, read(folder / 'seal.json'))
    timing = dict(reload_s=loaded - started, replay_s=time.monotonic() - loaded)
    return streak, proof, timing


def advance(folder, store, learner, draw, pool, backward, apply_step, context, current, streak):
    import resource
    import torch
    from runtime11 import check_time
    from single_training import prefetched
    check_time()
    gradients, traces, timings = {}, [], []
    started = time.monotonic()
    jobs = prefetched(draw, (current - 1) * 8, current * 8, pool, depth=2)
    with closing(jobs) as groups:
        for position, (trace, parts, draw_s, key), wait_s in groups:
            check_time()
            if trace['position'] != position or trace['step'] != current:
                raise ValueError('Unexpected group order')
            publish(folder / f'group_{position}.json', trace)
            info = backward(learner, 'A', trace, parts, key, gradients, optimized=True)
            del parts
            traces.append(trace)
            timings.append(dict(info, draw_s=draw_s, wait_s=wait_s))
            print('GROUP', context['seed'], position, trace['valid_tokens'], draw_s,
                  info['backward_s'], flush=True)
    check_time()
    stop_file = store.case / 'stopped.json'
    stats, branch = complete_update(learner, gradients, traces, streak, stop_file, apply_step)
    record = dict(context, step=current, groups=traces, stats=stats, updates={'A': branch},
                  timing=timings, compute_s=time.monotonic() - started,
                  peak_hbm_bytes=[torch.npu.max_memory_allocated(i) for i in (0, 1)],
                  peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    signature = audit_step(record, context['seed'], current, PROMPT, streak)
    check_time()
    saving = time.monotonic()
    if context['phase'] == 'continuous':
        # The control needs receipts only. It must never inherit a saved optimizer.
        publish(folder / f'step_{current}.json', record)
    else:
        with store.stage(current, record) as staging:
            if save(learner, 'A', staging, traces) != PARAMS:
                raise ValueError('Incomplete A master checkpoint')
            check_time()
    receipt = dict(step=current, signature_sha256=digest(signature), compute_s=record['compute_s'],
                   save_s=time.monotonic() - saving, elapsed_s=time.monotonic() - started)
    publish(folder / f'timing_{current}.json', receipt)
    print('COMMITTED' if context['phase'] != 'continuous' else 'CONTROL',
          current, stats, receipt, flush=True)
    return stats['empty_streak']


def run_pair(folder, store, stage, slot):
    import torch
    from fast_learner import prepare_buckets, release_buckets
    from probe_paired_step import scoped
    from runtime11 import check_time, release_sampler
    torch.set_num_threads(6)
    seed = SEEDS[slot]
    target = 1 if stage == 'first' else 2
    continuous = stage == 'continuous'
    recovered = None if continuous else store.recover()
    committed = int(recovered.name) if recovered else 0
    if stage == 'resume' and not committed:
        raise ValueError('Resume requires a sealed first step for this seed')
    if stage == 'first' and committed > 1:
        raise ValueError('A later step already exists without its first-stage receipt')
    process = uuid.uuid4().hex
    context = dict(phase=stage, seed=seed, attempt=folder.parent.name, process=process,
                   pid=os.getpid(), recovery=None)
    publish(folder / 'start.json', dict(context, committed=committed, target=target))
    if committed < target:
        check_time()
        # Keep the tested operator exactly as written. Only its arm-to-device map
        # changes, privately, so A owns local card 1 and the fixed sampler owns 0.
        devices = ('sampler', 'A')
        backward = scoped(consume, ARMS=devices)
        apply_step = scoped(step, ARMS=devices)
        start = time.monotonic()
        learner = scoped(learner_for, ARMS=devices)('A')
        if (next(learner.model.parameters()).device.index != 1 or len(learner.master) != 310
                or sum(p.numel() for p in learner.master.values()) != PARAMS):
            raise ValueError('Wrong learner device or parameter layout')
        prepare_buckets(learner.model)
        try:
            inputs = smoke()
            try:
                if inputs[0]['semantic_id'] != SMOKE_ID or digest(inputs[1]) != PROMPT:
                    raise ValueError('Wrong engineering prompt')
                def draw(position):
                    return checked_draw(inputs, position)
                streak, recovery_times = 0, {}
                if recovered:
                    streak, context['recovery'], recovery_times = restore_step(learner, recovered, draw, seed)
                context['startup_s'] = time.monotonic() - start
                context['recovery_times'] = recovery_times
                publish(folder / 'ready.json', dict(context, inputs=inputs[2]))
                torch.npu.set_device(1)
                with ThreadPoolExecutor(1) as pool:
                    for current in range(committed + 1, target + 1):
                        streak = advance(folder, store, learner, draw, pool, backward, apply_step,
                                         context, current, streak)
            finally:
                release_sampler(inputs[3])
        finally:
            with torch.npu.device(1):
                release_buckets(learner.model)
    if continuous:
        paths = [folder / f'step_{i}.json' for i in (1, 2)]
        proof = [file_hash(path) for path in paths]
    else:
        history = store._history(repair=False)
        if len(history) != target:
            raise ValueError('Missing durable steps')
        proof = [digest(record) for record in history]
    publish(folder / 'result.json', dict(seed=seed, phase=stage, target=target, proof=proof))


def check_stops(root):
    files = [*root.glob('stopped_*.json'), *root.glob('restarted/seeds/*/stopped.json')]
    for path in files:
        receipt = read(path)
        if receipt.get('retryable') is not False or not receipt.get('category'):
            raise ValueError(f'Invalid persistent stop receipt: {path}')
    if files:
        raise ValueError('Recorded engineering integrity or training stop')


def child(root, stage, attempt, stop, source):
    slot = pair_slot()
    folder = root / 'logs' / attempt / f'pair_{slot}'
    lock = root / 'locks' / str(slot)
    lock.mkdir(exist_ok=True, parents=True)
    with writer(lock):
        check_stops(root)
        identity = read(root / 'identity.json')
        request = read(folder.parent / 'run_manifest.json')
        if (identity['source_sha256'] != source or identity['deadline'] != stop
                or identity['run_id'] != root.name or identity['seeds'][slot] != SEEDS[slot]
                or identity['pairs'][slot] != PAIRS[slot] or request['phase'] != stage
                or request['identity_sha256'] != digest(identity)):
            raise ValueError('Changed child command or immutable run identity')
        try:
            initialize(folder)
            run_pair(folder, store_for(root, identity, slot), stage, slot)
        except Exception as error:
            receipt = stopped_receipt(attempt, stage, error)
            if not receipt['retryable']:
                publish(root / f'stopped_{slot}.json', receipt)
            raise


def run_stage(root, stage, identity, meta, until):
    if (root / f'{stage}.json').exists():
        print('REUSE', stage, root.name, flush=True)
        return
    if stage == 'resume' and not (root / 'first.json').exists():
        raise ValueError('Run first before resume')
    attempt = root / 'logs' / uuid.uuid4().hex
    attempt.mkdir()
    request = dict(meta, phase=stage, steps=1 if stage == 'first' else 2, started=time.time(),
                   identity_sha256=digest(identity), free_bytes=shutil.disk_usage(root).free)
    publish(attempt / 'run_manifest.json', request)
    command = ('arm17.py', root.name, '--phase', stage, '--deadline', until, '--child', attempt.name)
    try:
        wall = phase(attempt, stage, PAIRS, [command] * len(PAIRS))
        rows = [read(attempt / f'pair_{i}' / 'result.json') for i in range(3)]
        if [row['seed'] for row in rows] != list(SEEDS) or any(row['phase'] != stage for row in rows):
            raise ValueError('Missing engineering pair receipt')
        result = dict(phase=stage, identity_sha256=digest(identity), attempt=attempt.name,
                      pairs=rows, wall_s=wall, finished=time.time())
        publish(attempt / 'result.json', result)
        publish(root / f'{stage}.json', result)
    except BaseException:
        publish(attempt / 'failure.json', dict(at=time.time(), traceback=traceback.format_exc()))
        raise


def controller(root, selected, until, stop, source):
    if not os.path.ismount('/root/work/filestorage'):
        raise OSError('Persistent checkpoint mount missing')
    if selected == 'verify' and not (root / 'identity.json').exists():
        raise FileNotFoundError('Missing engineering run')
    root.mkdir(exist_ok=True, parents=True)
    if root.resolve() != root:
        raise ValueError('Redirected run root')
    with writer(root):
        check_stops(root)
        existing = (root / 'identity.json').exists()
        if existing:
            identity = read(root / 'identity.json')
            if (identity['source_sha256'] != source or identity['deadline'] != stop
                    or identity['run_id'] != root.name):
                raise ValueError('Cannot change source or absolute deadline on retry')
        if selected == 'verify' or (root / 'complete.json').exists():
            finish(root, identity, HERE / 'previous.json')
            return
        if stop <= time.time():
            raise TimeoutError('Engineering time budget expired')
        signal.setitimer(signal.ITIMER_REAL, stop - time.time())
        try:
            meta = inventory()
            identity = definition(root, stop, source, meta)
            publish(root / 'identity.json', identity)
            (root / 'logs').mkdir(exist_ok=True)
            (root / 'figures').mkdir(exist_ok=True)
            report(root, identity, 'PARTIAL')
            for stage in STAGES if selected == 'all' else (selected,):
                check_stops(root)
                run_stage(root, stage, identity, meta, until)
                report(root, identity, 'PARTIAL')
        except BaseException as error:
            if (root / 'identity.json').exists():
                classification = stop_classification(error)
                if not classification['retryable']:
                    publish(root / 'stopped_controller.json', stopped_receipt('controller', selected, error))
                status = 'FAILED' if any(root.glob('stopped_*.json')) else 'PARTIAL'
                report(root, read(root / 'identity.json'), status, reason=str(error))
            raise
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        if selected == 'all':
            finish(root, identity, HERE / 'previous.json')


def interrupt(number, frame):
    if number == signal.SIGALRM:
        raise TimeoutError('Absolute device deadline reached')
    raise InterruptedError(f'Controller received signal {number}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    parser.add_argument('--phase', choices=(*STAGES, 'all', 'verify'), default='all')
    parser.add_argument('--deadline', required=True, help='ISO 8601 timestamp with explicit UTC offset')
    parser.add_argument('--child', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not re.fullmatch('[a-z][a-z0-9-]{1,39}', args.run_id):
        parser.error('Use a new lowercase engineering label')
    stop = deadline(args.deadline)
    os.environ['GSC_DEADLINE'] = str(stop)
    source = source_hash()
    root = STORAGE / args.run_id
    if args.child:
        if args.phase not in STAGES or not re.fullmatch('[a-f0-9]{32}', args.child):
            parser.error('Invalid engineering child')
        child(root, args.phase, args.child, stop, source)
        return
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGALRM, interrupt)
    controller(root, args.phase, args.deadline, stop, source)


if __name__ == '__main__':
    main()
